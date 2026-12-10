# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import VoidType
from Deeploy.DeeployTypes import CodeSnippet, ExecutionBlock, NetworkContext, OperatorRepresentation, VariableBuffer, \
    _ReferenceBuffer
from Deeploy.TilingExtension.AsyncDma import AsyncDma, DmaDirection, Future
from Deeploy.TilingExtension.CodeTransformationPasses.TilingCodeGeneration import TilingCodeGeneration
from Deeploy.TilingExtension.CodeTransformationPasses.TilingHoistingMixIn import dict_of_arrays
from Deeploy.TilingExtension.CodeTransformationPasses.TilingPrototypes import ProfilingPrototypeMixIn, \
    PrototypeTilingMixIn, TilingMetaInfo
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint, TensorMemoryConstraint
from Deeploy.TilingExtension.TilingCodegen import HyperRectangle, TilingSchedule, VariableReplacementScheme, \
    calculate_flat_offset, strides_from_shape


class SingleBufferingTilingCodeGeneration(TilingCodeGeneration):

    def __init__(self, external_memory: str, local_memory: str, dma: AsyncDma):
        super().__init__(external_memory, local_memory, dma, 1)

    def _generate_transfer_schedule_calls(
            self, ctxt: NetworkContext, op_repr: OperatorRepresentation, transfer_schedule: list[dict[str,
                                                                                                      HyperRectangle]],
            tensor_memory_constraint_dict: dict[str, TensorMemoryConstraint], tile_idx_var: str,
            direction: DmaDirection) -> tuple[NetworkContext, list[CodeSnippet], dict[Future, None]]:
        call_stack: list[CodeSnippet] = []
        futures: dict[Future, None] = {}
        transferred_rectangles: dict[str, list[HyperRectangle]] = {}

        for tensor_name, rectangles in dict_of_arrays(transfer_schedule).items():
            local_buffer = ctxt.lookup(op_repr[tensor_name])
            assert local_buffer._memoryLevel == self.local_memory
            assert isinstance(local_buffer, _ReferenceBuffer)
            external_buffer = ctxt.lookup(local_buffer._reference_name)
            assert isinstance(external_buffer, VariableBuffer)

            # Several operands can reference the same external tensor (e.g. Mul(x, x)). They share a single
            # local buffer, so the tile must be transferred, and the external reference advanced, only once.
            if external_buffer.name in transferred_rectangles:
                assert transferred_rectangles[external_buffer.name] == rectangles, \
                    f"Operands referencing '{external_buffer.name}' have different tiling schedules"
                continue
            transferred_rectangles[external_buffer.name] = rectangles

            tensor_memory_constraint = tensor_memory_constraint_dict[external_buffer.name]
            external_buffer_shape = tensor_memory_constraint.memory_constraints[self.external_memory].shape
            assert external_buffer_shape is not None

            rectangles, external_buffer_shape = self._legalize_transfers(
                rectangles, tuple(external_buffer_shape), local_buffer._type.referenced_type.type_width,
                self.is_final_memory_level(tensor_memory_constraint))

            external_buffer_ref = self._hoist_reference(ctxt,
                                                        external_buffer.name + "_ref",
                                                        external_buffer,
                                                        shape = external_buffer_shape,
                                                        offset = calculate_flat_offset(
                                                            rectangles[0].offset,
                                                            strides_from_shape(external_buffer_shape)),
                                                        override_type = VoidType)

            future = self.dma.get_future(tensor_name, direction)

            # Allocate a future for this transfer
            if future not in futures:
                call_stack.append(future.alloc())

            try:
                call_stack.extend(
                    self._generate_dma_transfer_calls(ctxt, tensor_name, rectangles, tile_idx_var, local_buffer,
                                                      external_buffer_ref, direction, future))
            except AssertionError as e:
                raise AssertionError(f"{e} while generating DMA transfer for tensor '{tensor_name}'") from e

            reference_update = self._generate_external_reference_update(ctxt, tensor_name, rectangles, tile_idx_var,
                                                                        external_buffer_ref)
            if reference_update is not None:
                call_stack.append(reference_update)

            futures[future] = None

        return ctxt, call_stack, futures

    def _tiling_loop(self, ctxt: NetworkContext, execution_block: ExecutionBlock,
                     node_memory_constraint: NodeMemoryConstraint, tiling_schedule: TilingSchedule,
                     variable_replacement: VariableReplacementScheme,
                     op_repr: OperatorRepresentation) -> tuple[NetworkContext, ExecutionBlock, bool]:

        # Single Buffering Tiling Loop Strategy
        # ===================================
        # - 1) Initialize all futures
        # - 2) for TILING_I in numTiles:
        #   - 2.1) Input data transfer for current tile (see "4.2) Input Data Transfers")
        #   - 2.2) Process current tile
        #   - 2.3) Output data transfer for current tile (see "4.4) Output Data Transfers")
        # - 3) Deinitialize all futures

        # 2) for TILING_I in numTiles:
        open_loop_statements = [CodeSnippet(self._open_tile_loop_template, {**op_repr})]

        # 2.2) Input data transfer for current tile
        ctxt, ingress_dma_statements, ingress_futures = self._generate_transfer_schedule_calls(
            ctxt, op_repr, tiling_schedule.input_load_schedule, node_memory_constraint.input_tensor_memory_constraints,
            "TILING_I", "ExternalToLocal")

        ingress_dma_statements = [CodeSnippet(self._line_comment, {"comment": "Transfer input tiles"})
                                 ] + ingress_dma_statements
        ingress_dma_statements += [CodeSnippet(self._line_comment, {"comment": "Wait for input tiles"})]
        ingress_dma_statements += [future.wait() for future in ingress_futures]

        # 2.4) Output data transfer for current tile
        ctxt, egress_dma_statements, egress_futures = self._generate_transfer_schedule_calls(
            ctxt, op_repr, tiling_schedule.output_load_schedule,
            node_memory_constraint.output_tensor_memory_constraints, "TILING_I", "LocalToExternal")
        egress_dma_statements = [CodeSnippet(self._line_comment, {"comment": "Transfer output tiles"})
                                ] + egress_dma_statements
        egress_dma_statements += [CodeSnippet(self._line_comment, {"comment": "Wait for output tiles"})]
        egress_dma_statements += [future.wait() for future in egress_futures]

        # 1) Initialize all futures
        setup_statements = [CodeSnippet(self._line_comment, {"comment": "Initialize DMA futures"})]
        setup_statements.extend([f.init() for f in ingress_futures | egress_futures])

        # 3) Deinitialize all futures
        teardown_statements = [CodeSnippet(self._line_comment, {"comment": "Deinitialize DMA futures"})]
        teardown_statements.extend([f.deinit() for f in ingress_futures | egress_futures])

        close_loop_statements = [CodeSnippet(self._close_tile_loop_template, {**op_repr})]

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


class ProfilingSingleBufferingTilingMixIn(PrototypeTilingMixIn, ProfilingPrototypeMixIn):

    @classmethod
    def generate_setup_and_teardown_code(cls, execution_block: ExecutionBlock, meta_info: TilingMetaInfo,
                                         setup_statements: list[CodeSnippet],
                                         teardown_statements: list[CodeSnippet]) -> ExecutionBlock:

        execution_block = super().generate_setup_and_teardown_code(execution_block, meta_info, setup_statements,
                                                                   teardown_statements)

        execution_block = cls.measurement_array_declaration(execution_block, meta_info, buffering_str = "SB")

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
        _open_loop_statements.append(
            CodeSnippet(cls._measure_cycles, {
                "measurements": f"{node_name}_ingress_dma_wait_start_measurements",
                "tileIdxVar": tile_idx_var
            }))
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
                "tileIdxVar": tile_idx_var
            }))
        _egress_dma_statements += egress_dma_statements
        _egress_dma_statements.append(
            CodeSnippet(cls._measure_cycles, {
                "measurements": f"{node_name}_egress_dma_wait_end_measurements",
                "tileIdxVar": tile_idx_var
            }))

        execution_block = super().generate_loop_code(execution_block, meta_info, _open_loop_statements,
                                                     _ingress_dma_statements, _egress_dma_statements,
                                                     close_loop_statements)
        return execution_block
