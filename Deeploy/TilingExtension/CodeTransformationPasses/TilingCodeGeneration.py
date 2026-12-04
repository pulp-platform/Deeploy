# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
import math
from abc import abstractmethod
from typing import TypeVar

import numpy as np

from Deeploy.CommonExtensions.CodeTransformationPasses.Closure import ClosureExecutionBlock
from Deeploy.CommonExtensions.CodeTransformationPasses.IntrospectiveCodeTransformation import \
    IntrospectiveCodeTransformationMixIn
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration
from Deeploy.DeeployTypes import CodeGenVerbosity, CodeSnippet, CodeTransformationPass, ExecutionBlock, \
    NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer, _no_verbosity
from Deeploy.TilingExtension.AsyncDma import AnydimAsyncDmaTransferAdapter, AsyncDma, DmaDirection, Future
from Deeploy.TilingExtension.CodeTransformationPasses.TilingHoistingMixIn import TilingHoistingMixIn
from Deeploy.TilingExtension.CodeTransformationPasses.TilingPrototypes import PrototypeTilingMixIn
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint, TensorMemoryConstraint
from Deeploy.TilingExtension.TilingCodegen import HyperRectangle, TilingSchedule, VariableReplacementScheme, \
    calculate_flat_offset, minimize_rectangle, minimize_variable_replacement, pad_offset, pad_shape, \
    strides_from_shape

T = TypeVar('T')


def transpose_list_of_lists(list_of_lists: list[list[T]]) -> list[list[T]]:
    transposed_list_of_lists = []
    for _list in list_of_lists:
        for i, element in enumerate(_list):
            if i >= len(transposed_list_of_lists):
                assert i == len(transposed_list_of_lists)
                transposed_list_of_lists.append([element])
            else:
                transposed_list_of_lists[i].append(element)
    return transposed_list_of_lists


class TilingCodeGeneration(CodeTransformationPass, IntrospectiveCodeTransformationMixIn, PrototypeTilingMixIn,
                           TilingHoistingMixIn):

    _line_comment = NodeTemplate("\n// ${comment}")

    _relative_offset_reference_update_template = NodeTemplate("""
    // UPDATE VARIABLE ${reference}
    ${reference} = (${typeName}*)((char*)(${reference}) + ${relativeOffset});
    """)

    _relative_offset_reference_update_tiled_template = NodeTemplate("""
    // UPDATE VARIABLE ${reference}
    ${reference} = (${typeName}*)((char*)(${reference}) + ${relativeOffset}[${tileIdxVar}]);
    """)

    _open_tile_loop_template = NodeTemplate("""
    // TILING LOOP
    for (int TILING_I=${numTiles}[*${tileIdxPtr}]; TILING_I<${numTiles}[(*${tileIdxPtr})+1]; TILING_I++){
    """)

    _close_tile_loop_template = NodeTemplate("""
    // CLOSE TILING LOOP
    }
    *${tileIdxPtr} += 1;
    """)

    @abstractmethod
    def _tiling_loop(self, ctxt: NetworkContext, execution_block: ExecutionBlock,
                     node_memory_constraint: NodeMemoryConstraint, tiling_schedule: TilingSchedule,
                     variable_replacement: VariableReplacementScheme,
                     op_repr: OperatorRepresentation) -> tuple[NetworkContext, ExecutionBlock, bool]:
        pass

    def generate_tiling_loop(self, ctxt: NetworkContext, execution_block: ExecutionBlock,
                             node_memory_constraint: NodeMemoryConstraint, tiling_schedules: list[TilingSchedule],
                             variable_replacement: VariableReplacementScheme,
                             op_repr: OperatorRepresentation) -> tuple[NetworkContext, ExecutionBlock, bool]:

        flat_tiling_schedule = copy.copy(tiling_schedules[0])
        for tiling_schedule in tiling_schedules[1:]:
            flat_tiling_schedule += tiling_schedule

        offset_lists = list({
            **flat_tiling_schedule.input_base_offsets,
            **flat_tiling_schedule.output_base_offsets
        }.values())

        if len(offset_lists) == 0:
            return ctxt, execution_block, False

        for offset_list in offset_lists:
            if not len(offset_list) == self.buffer_count:
                return ctxt, execution_block, False

        num_tiles, tile_idx_ptr = self._hoist_tile_num_and_idx_ptr(ctxt, tiling_schedules)
        op_repr["numTiles"] = num_tiles.name
        op_repr["tileIdxPtr"] = tile_idx_ptr.name

        return self._tiling_loop(ctxt, execution_block, node_memory_constraint, flat_tiling_schedule,
                                 variable_replacement, op_repr)

    def __init__(self, external_memory: str, local_memory: str, dma: AsyncDma, buffer_count: int):
        self.external_memory = external_memory
        self.local_memory = local_memory
        self.dma = dma
        self.buffer_count = buffer_count
        TilingHoistingMixIn.__init__(self, local_memory)
        self.arg_struct_generation = ArgumentStructGeneration()

    # SCHEREMO: internalPtr refers to the HIGHER memory level of a transfer,
    # e.g. in both an L2 -> L1 and L1 -> L2 transfer, the internalPtr is in L1.
    def is_final_memory_level(self, tensor_memory_constraint: TensorMemoryConstraint) -> bool:
        memory_order = list(tensor_memory_constraint.memory_constraints.keys())
        assert self.local_memory in memory_order, f"Memory {self.local_memory} does not exist in the tensor memory constraint {tensor_memory_constraint}"
        if len(memory_order) < 2:
            return True
        return self.local_memory in memory_order[:2]

    def _generate_dma_transfer_calls(self, ctxt: NetworkContext, tensor_name: str, transfers: list[HyperRectangle],
                                     tile_idx_var: str, local_buffer: VariableBuffer, external_buffer: VariableBuffer,
                                     direction: DmaDirection, future: Future) -> list[CodeSnippet]:
        assert all(len(transfers[0].dims) == len(rect.dims) for rect in transfers), \
            "Currently supporting only rectangles of same rank"

        assert len(transfers[0].dims) > 0, "Expecting transfers of rank greater than 0"

        assert len(transfers[0].dims) == len(external_buffer.shape), \
            "External buffer's rank should be equal to the internal buffer's"

        anydim_adapter = AnydimAsyncDmaTransferAdapter(self.dma)

        init_snippets = anydim_adapter.transfer(ctxt, external_buffer, local_buffer, transfers[0].dims,
                                                strides_from_shape(external_buffer.shape),
                                                strides_from_shape(transfers[0].dims), direction, future,
                                                math.prod(external_buffer.shape,))

        # Add allocation snippets
        templates = [snippet.template for snippet in init_snippets]
        op_repr_updates = [[] for _ in range(len(init_snippets))]

        for rect in transfers:
            snippets = anydim_adapter.transfer(ctxt, external_buffer, local_buffer, rect.dims,
                                               strides_from_shape(external_buffer.shape), strides_from_shape(rect.dims),
                                               direction, future, math.prod(external_buffer.shape))
            for i, snippet in enumerate(snippets):
                op_repr_updates[i].append(snippet.op_repr)

        tiled_snippets: list[CodeSnippet] = [
            CodeSnippet(*self._tile_template(ctxt, op_repr_update, template, tile_idx_var, f"{tensor_name}_"))
            for template, op_repr_update in zip(templates, op_repr_updates)
        ]

        return tiled_snippets

    def _generate_external_reference_update(self, ctxt: NetworkContext, tensor_name: str,
                                            transfers: list[HyperRectangle], tile_idx_var: str,
                                            external_buffer: VariableBuffer) -> CodeSnippet | None:
        external_buffer_strides = strides_from_shape(external_buffer.shape)
        offsets = [calculate_flat_offset(rect.offset, external_buffer_strides) for rect in transfers]
        relative_offsets = [_next - _prev for _prev, _next in zip(offsets[:-1], offsets[1:])]

        if len(relative_offsets) == 0 or all(offset == 0 for offset in relative_offsets):
            return None

        op_repr: OperatorRepresentation = {
            "reference": external_buffer.name,
            "tileIdxVar": tile_idx_var,
            "typeName": external_buffer._type.referenced_type.type_name,
        }

        if all(relative_offsets[0] == offset for offset in relative_offsets):
            op_repr["relativeOffset"] = relative_offsets[0]
            template = self._relative_offset_reference_update_template
        else:
            relative_offsets.append(0)  # To have the same length as the number of tiles
            buffer = self._hoist_values(ctxt, f'{tensor_name}_relativeOffset', relative_offsets)
            op_repr["relativeOffset"] = buffer.name
            op_repr["tileIdxVar"] = tile_idx_var
            template = self._relative_offset_reference_update_tiled_template

        return CodeSnippet(template, op_repr)

    # TODO: Not super sure this should go here. It could be shared, but it seems a little bit too specific
    # with the `isFinalMemory` thing.
    def _legalize_transfers(self, transfers: list[HyperRectangle], outer_shape: tuple[int, ...], type_width: int,
                            is_final_memory_level: bool) -> tuple[list[HyperRectangle], tuple[int, ...]]:
        # A scalar is one element, so DMA geometry must have at least one dimension.
        if not outer_shape and any(rect.offset or rect.dims for rect in transfers):
            raise ValueError(f"Inconsistent scalar DMA transfer: {transfers}")
        transfers_common_rank = max(len(rect.dims) for rect in transfers)
        common_rank = max(1, transfers_common_rank, len(outer_shape))
        outer_shape = pad_shape(outer_shape, common_rank)

        min_outer_shape = None

        if is_final_memory_level:
            minimized_transfers = []
            for rect in transfers:
                padded_rect = HyperRectangle(pad_offset(rect.offset, common_rank), pad_shape(rect.dims, common_rank))
                min_rect, new_min_outer_shape = minimize_rectangle(padded_rect, outer_shape)
                if min_outer_shape is None:
                    min_outer_shape = new_min_outer_shape
                else:
                    if min_outer_shape != new_min_outer_shape:
                        rect_str = "\n".join(str(trans) for trans in transfers[:transfers.index(rect)])
                        raise RuntimeError(f"""Currently support a single minimal outer shape.
Old minOuterShape: {min_outer_shape} vs. new minOuterShape {new_min_outer_shape}.
New minOuterShape produced by outerDims: {outer_shape} and rect: {rect}.
Old minOuterShape produced by outerDims: {outer_shape} and rects:
{rect_str}""")
                minimized_transfers.append(min_rect)
        else:
            minimized_transfers = [HyperRectangle((0,), (int(np.prod(rect.dims)),)) for rect in transfers]
            min_outer_shape = (int(np.prod(outer_shape)),)

        if min_outer_shape is not None:
            outer_shape = min_outer_shape
        transfers = minimized_transfers

        def size_in_bytes(length: int, type_width: int) -> int:
            return int(np.ceil((length * type_width) / 8))

        outer_shape = outer_shape[:-1] + (size_in_bytes(outer_shape[-1], type_width),)

        in_bytes_transfers = []
        for rect in transfers:
            new_offset = rect.offset[:-1] + (size_in_bytes(rect.offset[-1], type_width),)
            new_dims = rect.dims[:-1] + (size_in_bytes(rect.dims[-1], type_width),)
            in_bytes_transfers.append(HyperRectangle(new_offset, new_dims))
        transfers = in_bytes_transfers

        return transfers, outer_shape

    def _tile_template(self, ctxt: NetworkContext, per_tile_op_reprs: list[OperatorRepresentation],
                       template: NodeTemplate, tile_idx_var: str,
                       prefix: str) -> tuple[NodeTemplate, OperatorRepresentation]:
        op_repr, hoisted_names = self._hoist_op_repr_updates(ctxt, per_tile_op_reprs, prefix)
        if len(hoisted_names) > 0:
            template = copy.deepcopy(template)
            self.index_vars(template.template, hoisted_names, "tileIdxVar")
            op_repr["tileIdxVar"] = tile_idx_var
        return template, op_repr

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        if isinstance(execution_block, ClosureExecutionBlock):
            base_execution_block = execution_block.base_block
        else:
            base_execution_block = execution_block

        pattern_memory_constraint = base_execution_block.pattern_memory_constraint

        if pattern_memory_constraint is None:
            return ctxt, execution_block

        assert len(pattern_memory_constraint.node_constraints) == 1, "Only layerwise supported for now!"
        #assert len(baseExecutionBlock.codeSnippets) == 1, "Only layerwise supported for now!"

        node_memory_constraint = pattern_memory_constraint.node_constraints[0]

        possible_template_nodes = [
            node for node in base_execution_block.code_snippets if hasattr(node.template, 'tileConstraint')
        ]

        assert len(possible_template_nodes) == 1, "More than one template node with TCF found"

        template_node = possible_template_nodes[0]

        self._init_prefix(template_node.op_repr['nodeName'])

        op_repr = template_node.op_repr
        template = template_node.template

        unraveled_op_repr = op_repr.copy()
        for key, value in unraveled_op_repr.items():
            if ctxt.is_buffer(value):
                buffer = ctxt.lookup(value)
                assert isinstance(buffer, VariableBuffer)
                unraveled_op_repr[key] = ctxt.unravel_reference(buffer).name

        variable_replacement, tiling_schedules = template.tileConstraint.wrap_tiling_solution(
            node_memory_constraint, self.local_memory, ctxt, unraveled_op_repr)

        minimal_variable_replacement, new_op_repr = minimize_variable_replacement(variable_replacement, op_repr)

        op_repr.update(new_op_repr)

        ctxt, execution_block, applicable = self.generate_tiling_loop(ctxt, execution_block, node_memory_constraint,
                                                                      tiling_schedules, minimal_variable_replacement,
                                                                      op_repr)
        if applicable:
            ctxt, execution_block = self.arg_struct_generation.apply(ctxt, execution_block, name)

        self._deinit_prefix()

        return ctxt, execution_block
