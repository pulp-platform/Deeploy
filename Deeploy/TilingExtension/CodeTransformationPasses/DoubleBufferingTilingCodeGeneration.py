# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

from Deeploy.AbstractDataTypes import VoidType
from Deeploy.DeeployTypes import CodeSnippet, ExecutionBlock, NetworkContext, NodeTemplate, OperatorRepresentation, \
    VariableBuffer, _ReferenceBuffer
from Deeploy.TilingExtension.AsyncDma import AnydimAsyncDmaTransferAdapter, AsyncDma, Future
from Deeploy.TilingExtension.CodeTransformationPasses.TilingCodeGeneration import TilingCodeGeneration
from Deeploy.TilingExtension.CodeTransformationPasses.TilingHoistingMixIn import dict_of_arrays
from Deeploy.TilingExtension.CodeTransformationPasses.TilingPrototypes import ProfilingPrototypeMixIn, \
    PrototypeTilingMixIn, TilingMetaInfo
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TilingCodegen import HyperRectangle, TilingSchedule, VariableReplacementScheme, \
    calculate_flat_offset, strides_from_shape


class DoubleBufferingTilingCodeGeneration(TilingCodeGeneration):

    _move_tile_in_check_open_statement = NodeTemplate("""
    // DOUBLE BUFFERING CHECK TILE LOAD
    if ((${tileIdxVar}) < ${numTiles}[*${tileIdxPtr}+1]) {
    """)

    _move_tile_in_check_close_statement = NodeTemplate("""
    }
    """)

    # LMACAN: The brackets around ${tileIdxVar} are important to ensure correct order
    #         of the modulo operation. Breaking case without the brackets is when we
    #         put "TILING_I + 1" for tileIdxVar.
    _switch_open = NodeTemplate("switch((${tileIdxVar}) % ${bufferCount}) {")
    _case_open = NodeTemplate("case ${case}:")
    _case_close = NodeTemplate("break;")

    _block_close = NodeTemplate("""
    }
    """)

    _reference_update = NodeTemplate("${reference} = (${type})${update};")

    def __init__(self, external_memory: str, local_memory: str, dma: AsyncDma):
        super().__init__(external_memory, local_memory, dma, 2)

    def _switch(self, case_blocks: list[list[CodeSnippet]], tile_idx_var: str) -> list[CodeSnippet]:
        assert len(case_blocks) == self.buffer_count, f"Expected {self.buffer_count} cases, got {len(case_blocks)}`"
        call_stack = [CodeSnippet(self._switch_open, {"tileIdxVar": tile_idx_var, "bufferCount": self.buffer_count})]
        for i, block in enumerate(case_blocks):
            call_stack.append(CodeSnippet(self._case_open, {"case": i}))
            call_stack.extend(block)
            call_stack.append(CodeSnippet(self._case_close, {}))
        call_stack.append(CodeSnippet(self._block_close, {}))
        return call_stack

    def _generate_buffer_choice(self, reference: VariableBuffer,
                                buffers: list[_ReferenceBuffer]) -> list[list[CodeSnippet]]:
        return [[
            CodeSnippet(self._reference_update, {
                "reference": reference.name,
                "type": reference._type.type_name,
                "update": buff.name
            })
        ] for buff in buffers]

    def _tiling_loop(self, ctxt: NetworkContext, execution_block: ExecutionBlock,
                     node_memory_constraint: NodeMemoryConstraint, tiling_schedule: TilingSchedule,
                     variable_replacement: VariableReplacementScheme,
                     op_repr: OperatorRepresentation) -> tuple[NetworkContext, ExecutionBlock, bool]:

        # Double Buffering Tiling Loop Strategy
        # ===================================
        # - 1) Initialize all futures
        # - 2) Start transfer for first input tile
        # - 3) Update input reference for second tile
        # - 4) for TILING_I in numTiles:
        #   - 4.1) Choose buffers for current tile (inputs and outputs)
        #   - 4.2) Input data transfer for next tile (see "4.2) Input Data Transfers")
        #   - 4.3) Process current tile
        #   - 4.4) Output data transfer for current tile (see "4.4) Output Data Transfers")
        # - 5) Wait for final output tile to be ready
        # - 6) Deinitialize all futures

        # 4.2) Input Data Transfers
        # -----------------------------------
        # - for each input tensor:
        #   - 4.2.1) Wait for current input tile
        #   - 4.2.2) if there is a next tile:
        #     - 4.2.3) Choose buffers for next tile
        #     - 4.2.4) Start transfer for next input tile
        #     - 4.2.5) Update input reference for next tile

        # 4.4) Output Data Transfers
        # -----------------------------------
        # - for each output tensor:
        #   - 4.4.1) Wait for previous output tile
        #   - 4.4.2) Start transfer for current output tile
        #   - 4.4.3) Update outut reference for next tile

        setup_statements: list[CodeSnippet] = []
        open_loop_statements: list[CodeSnippet] = [CodeSnippet(self._open_tile_loop_template, {**op_repr})]

        ingress_dma_statements: list[CodeSnippet] = []
        ingress_futures: dict[Future, None] = {}

        egress_dma_statements: list[CodeSnippet] = []
        egress_futures: dict[Future, None] = {}

        close_loop_statements: list[CodeSnippet] = [CodeSnippet(self._close_tile_loop_template, {**op_repr})]
        teardown_statements: list[CodeSnippet] = []

        # 4.2) Input Data Transfers
        # -----------------------------------

        buffer_choices: list[list[CodeSnippet]] = [[], []]
        transferred_inputs: dict[str, tuple[list[HyperRectangle], list[_ReferenceBuffer]]] = {}
        for tensor_name, rectangles in dict_of_arrays(tiling_schedule.input_load_schedule).items():
            local_buffer = ctxt.lookup(op_repr[tensor_name])
            assert local_buffer._memoryLevel == self.local_memory
            assert isinstance(local_buffer, _ReferenceBuffer)
            external_buffer = ctxt.lookup(local_buffer._reference_name)
            assert isinstance(external_buffer, VariableBuffer)

            # Several operands can reference the same external tensor (e.g. Mul(x, x)). They share the same
            # local buffers, so the tiles must be transferred, and the external reference advanced, only once.
            # The duplicate operand only has to follow the buffer switching of the first one.
            if external_buffer.name in transferred_inputs:
                first_rectangles, first_l1_buffers_references = transferred_inputs[external_buffer.name]
                assert first_rectangles == rectangles, \
                    f"Operands referencing '{external_buffer.name}' have different tiling schedules"
                _buffer_choice = self._generate_buffer_choice(local_buffer, first_l1_buffers_references)
                for i in range(len(buffer_choices)):
                    buffer_choices[i].extend(_buffer_choice[i])
                continue
            original_rectangles = rectangles

            tensor_memory_constraint = node_memory_constraint.input_tensor_memory_constraints[external_buffer.name]
            external_buffer_shape = tensor_memory_constraint.memory_constraints[self.external_memory].shape
            assert external_buffer_shape is not None

            rectangles, external_buffer_shape = self._legalize_transfers(
                rectangles, tuple(external_buffer_shape), local_buffer._type.referenced_type.type_width,
                self.is_final_memory_level(tensor_memory_constraint))

            external_buffer_ref = self._hoist_reference(ctxt,
                                                        external_buffer.name + "_ref",
                                                        external_buffer,
                                                        external_buffer_shape,
                                                        offset = calculate_flat_offset(
                                                            rectangles[0].offset,
                                                            strides_from_shape(external_buffer_shape)),
                                                        override_type = VoidType)

            tensor_memory_constraint = node_memory_constraint.input_tensor_memory_constraints[external_buffer.name]
            l1_buffers_references = self._hoist_multibuffer_references(ctxt, local_buffer, tensor_memory_constraint)
            transferred_inputs[external_buffer.name] = (original_rectangles, l1_buffers_references)

            next_local_buffer_reference = self._hoist_reference(ctxt, f"{tensor_name}_next", l1_buffers_references[1])

            future = self.dma.get_future(tensor_name, "ExternalToLocal")

            # 2) Load initial input tiles
            anydim_adapter = AnydimAsyncDmaTransferAdapter(self.dma)
            initial_dma_transfer_calls = anydim_adapter.transfer(ctxt, external_buffer_ref, local_buffer,
                                                                 rectangles[0].dims,
                                                                 strides_from_shape(external_buffer_shape),
                                                                 strides_from_shape(rectangles[0].dims),
                                                                 "ExternalToLocal", future,
                                                                 math.prod(external_buffer_shape))
            if future not in ingress_futures:
                setup_statements.append(future.alloc())
            setup_statements.extend(initial_dma_transfer_calls)

            # 4.1) Choose buffers for current tile (inputs and outputs)
            _buffer_choice = self._generate_buffer_choice(local_buffer, l1_buffers_references)
            for i in range(len(buffer_choices)):
                buffer_choices[i].extend(_buffer_choice[i])

            # 4.2.1) Wait for current input tile
            ingress_dma_statements.append(CodeSnippet(self._line_comment, {"comment": "Wait for current input tile"}))

            if future not in ingress_futures:
                ingress_dma_statements.append(future.wait())

            # 4.2.2) if there is a next tile:
            ingress_dma_statements.append(
                CodeSnippet(self._move_tile_in_check_open_statement, {
                    **op_repr, "tileIdxVar": "TILING_I+1"
                }))

            # 4.2.3) Choose buffers for next tile
            ingress_dma_statements += self._switch(
                self._generate_buffer_choice(next_local_buffer_reference, l1_buffers_references), "TILING_I+1")

            # 4.2.4) Start transfer for next input tile
            ingress_dma_statements.append(CodeSnippet(self._line_comment, {"comment": "Transfer next input tile"}))

            # Allocate the future for the next transfer
            if future not in ingress_futures:
                ingress_dma_statements.append(future.alloc())

            ingress_dma_statements.extend(
                self._generate_dma_transfer_calls(ctxt, tensor_name, rectangles, "TILING_I+1",
                                                  next_local_buffer_reference, external_buffer_ref, "ExternalToLocal",
                                                  future))
            # 4.2.5) Update external reference for next til
            reference_update = self._generate_external_reference_update(ctxt, tensor_name, rectangles, "TILING_I+1",
                                                                        external_buffer_ref)
            if reference_update is not None:
                ingress_dma_statements.append(reference_update)

                # 3) Update input reference for second tile
                initial_reference_update = CodeSnippet(reference_update.template,
                                                       op_repr = {
                                                           **reference_update.op_repr,
                                                           "tileIdxVar": 0,
                                                       })
                setup_statements.append(initial_reference_update)

            # Close the "if there is a next tile" block
            ingress_dma_statements.append(CodeSnippet(self._move_tile_in_check_close_statement, {}))

            # Add future to the set to prevent double wait/allocation
            ingress_futures[future] = None

        # 4.4) Output Data Transfers
        # -----------------------------------
        for tensor_name, rectangles in dict_of_arrays(tiling_schedule.output_load_schedule).items():
            local_buffer = ctxt.lookup(op_repr[tensor_name])
            assert local_buffer._memoryLevel == self.local_memory
            assert isinstance(local_buffer, _ReferenceBuffer)
            external_buffer = ctxt.lookup(local_buffer._reference_name)
            assert isinstance(external_buffer, VariableBuffer)
            tensor_memory_constraint = node_memory_constraint.output_tensor_memory_constraints[external_buffer.name]
            external_buffer_shape = tensor_memory_constraint.memory_constraints[self.external_memory].shape
            assert external_buffer_shape is not None

            rectangles, external_buffer_shape = self._legalize_transfers(
                rectangles, tuple(external_buffer_shape), local_buffer._type.referenced_type.type_width,
                self.is_final_memory_level(tensor_memory_constraint))

            external_buffer_ref = self._hoist_reference(ctxt,
                                                        external_buffer.name + "_ref",
                                                        external_buffer,
                                                        external_buffer_shape,
                                                        offset = calculate_flat_offset(
                                                            rectangles[0].offset,
                                                            strides_from_shape(external_buffer_shape)),
                                                        override_type = VoidType)

            tensor_memory_constraint = node_memory_constraint.output_tensor_memory_constraints[external_buffer.name]
            l1_buffers_references = self._hoist_multibuffer_references(ctxt, local_buffer, tensor_memory_constraint)

            # 4.1) Choose buffers for current tile (inputs and outputs)
            _buffer_choice = self._generate_buffer_choice(local_buffer, l1_buffers_references)
            for i in range(len(buffer_choices)):
                buffer_choices[i].extend(_buffer_choice[i])

            # 4.4.1) Wait for previous output tile
            future = self.dma.get_future(tensor_name, "LocalToExternal")

            egress_dma_statements.append(CodeSnippet(self._line_comment, {"comment": "Wait for previous output tile"}))

            if future not in egress_futures:
                egress_dma_statements.append(future.wait())

            # 4.4.2) Start transfer for current output tile
            dma_transfer_calls = self._generate_dma_transfer_calls(ctxt, tensor_name, rectangles, "TILING_I",
                                                                   local_buffer, external_buffer_ref, "LocalToExternal",
                                                                   future)

            egress_dma_statements.append(CodeSnippet(self._line_comment, {"comment": "Transfer current output tile"}))
            # Allocate the future for the next transfer
            if future not in egress_futures:
                egress_dma_statements.append(future.alloc())

            egress_dma_statements.extend(dma_transfer_calls)

            # 4.4.3) Update outut reference for next tile
            reference_update = self._generate_external_reference_update(ctxt, tensor_name, rectangles, "TILING_I",
                                                                        external_buffer_ref)
            if reference_update is not None:
                egress_dma_statements.append(reference_update)

            # Add future to the set to prevent double wait/allocation
            egress_futures[future] = None

        # 4.2.
        open_loop_statements += self._switch(buffer_choices, "TILING_I")

        # 1. Initialize all futures
        setup_statements = [f.init() for f in ingress_futures | egress_futures] + setup_statements
        setup_statements = [CodeSnippet(self._line_comment, {"comment": "Initialize DMA future"})] + setup_statements

        # 5. Wait for final output tile to be ready
        teardown_statements.append(CodeSnippet(self._line_comment, {"comment": "Wait for final output tile"}))
        teardown_statements.extend([f.wait() for f in egress_futures])

        # 6. Deinitialize all futures

        teardown_statements.append(CodeSnippet(self._line_comment, {"comment": "Deinitialize DMA future"}))
        teardown_statements.extend(f.deinit() for f in ingress_futures | egress_futures)

        meta_info = TilingMetaInfo(node_name = op_repr['nodeName'] + f"_{self.external_memory}",
                                   node_ops = op_repr['nodeOps'],
                                   num_tiles = op_repr['numTiles'],
                                   total_num_tiles = len(tiling_schedule.output_load_schedule),
                                   tile_idx_ptr = op_repr['tileIdxPtr'],
                                   tile_idx_var = "TILING_I",
                                   kernel_level_tiling = True)

        execution_block = self.generate_all_tiling_code(execution_block, meta_info, ingress_dma_statements,
                                                        egress_dma_statements, open_loop_statements,
                                                        close_loop_statements, setup_statements, teardown_statements)

        return ctxt, execution_block, True


class ProfilingDoubleBufferingTilingMixIn(PrototypeTilingMixIn, ProfilingPrototypeMixIn):

    @classmethod
    def generate_setup_and_teardown_code(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo,
                                         setup_statements: list[CodeSnippet],
                                         teardown_statements: list[CodeSnippet]) -> ExecutionBlock:

        node_name = meta_info.node_name
        total_num_tiles = meta_info.total_num_tiles

        execution_block.add_left(cls._measure_cycles, {
            "measurements": f"{node_name}_ingress_dma_wait_start_measurements",
            "tileIdxVar": 0
        })

        execution_block = cls.measurement_array_declaration(execution_block, meta_info, buffering_str = "DB")

        execution_block = super().generate_setup_and_teardown_code(execution_block, meta_info, setup_statements,
                                                                   teardown_statements)
        execution_block.add_right(cls._measure_cycles, {
            "measurements": f"{node_name}_egress_dma_wait_end_measurements",
            "tileIdxVar": total_num_tiles - 1
        })

        execution_block = cls.inject_print_cycle_diff(execution_block, meta_info)

        return execution_block

    @classmethod
    def generate_loop_code(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo,
                           open_loop_statements: list[CodeSnippet], ingress_dma_statements: list[CodeSnippet],
                           egress_dma_statements: list[CodeSnippet],
                           close_loop_statements: list[CodeSnippet]) -> ExecutionBlock:

        node_name = meta_info.node_name
        tile_idx_var = meta_info.tile_idx_var

        _open_loop_statements = [open_loop_statements[0]]
        _open_loop_statements.append(CodeSnippet(cls._measure_condition_setup, {"cond": f"{tile_idx_var} > 0"}))
        _open_loop_statements.append(
            CodeSnippet(cls._measure_cycles, {
                "measurements": f"{node_name}_ingress_dma_wait_start_measurements",
                "tileIdxVar": tile_idx_var
            }))
        _open_loop_statements.append(CodeSnippet(cls._measure_condition_end, {}))
        _open_loop_statements += open_loop_statements[1:]

        _ingress_dma_statements = []
        _ingress_dma_statements += ingress_dma_statements
        _ingress_dma_statements.append(
            CodeSnippet(cls._measure_cycles, {
                "measurements": f"{node_name}_ingress_dma_wait_end_measurements",
                "tileIdxVar": tile_idx_var
            }))

        execution_block = cls.kernel_profiling_wrap(execution_block, meta_info)

        _egress_dma_statements = []
        _egress_dma_statements.append(
            CodeSnippet(cls._measure_cycles, {
                "measurements": f"{node_name}_egress_dma_wait_start_measurements",
                "tileIdxVar": f"{tile_idx_var}"
            }))
        _egress_dma_statements += egress_dma_statements
        _egress_dma_statements.append(
            CodeSnippet(cls._measure_cycles, {
                "measurements": f"{node_name}_egress_dma_wait_end_measurements",
                "tileIdxVar": f"{tile_idx_var}"
            }))

        execution_block = super().generate_loop_code(execution_block, meta_info, _open_loop_statements,
                                                     _ingress_dma_statements, _egress_dma_statements,
                                                     close_loop_statements)
        return execution_block
