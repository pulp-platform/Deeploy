# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
import itertools

from Deeploy.AbstractDataTypes import Struct
from Deeploy.CommonExtensions.CodeTransformationPasses.Closure import ClosureExecutionBlock
from Deeploy.CommonExtensions.CodeTransformationPasses.IntrospectiveCodeTransformation import \
    IntrospectiveCodeTransformationMixIn
from Deeploy.DeeployTypes import CodeGenVerbosity, CodeSnippet, CodeTransformationPass, ExecutionBlock, \
    NetworkContext, NodeTemplate, OperatorRepresentation, TransientBuffer, VariableBuffer, _no_verbosity, \
    _ReferenceBuffer
from Deeploy.TilingExtension.CodeTransformationPasses.TilingHoistingMixIn import TilingHoistingMixIn
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TilerExtension import Tiler
from Deeploy.TilingExtension.TilingCodegen import TilingSchedule, VariableReplacementScheme, \
    minimize_variable_replacement


class TilingVariableReplacement(CodeTransformationPass, IntrospectiveCodeTransformationMixIn, TilingHoistingMixIn):

    def __init__(self, target_mem_level: str):
        self.target_mem_level = target_mem_level
        TilingHoistingMixIn.__init__(self, target_mem_level)

    @property
    def arena_name(self):
        return f"{Tiler.arena_name}_{self.target_mem_level}"

    def _arena_allocate(self, ctxt: NetworkContext, buffer: VariableBuffer, offset: int) -> VariableBuffer:
        arena = ctxt.lookup(self.arena_name)
        buffer.alloc_template = NodeTemplate(" \
        ${type.type_name} ${name} = (${type.type_name}) " + f"((char*){str(arena._instance)} + {offset});")
        buffer.dealloc_template = NodeTemplate("")
        return buffer

    def _replace_transients(self, ctxt: NetworkContext, op_repr: OperatorRepresentation,
                            node_memory_constraint: NodeMemoryConstraint) -> NetworkContext:
        for value in op_repr.values():
            if not (isinstance(value, str) and ctxt.is_local(value)):
                continue

            buffer = ctxt.lookup(value)

            if not (isinstance(buffer, TransientBuffer) and buffer._memoryLevel == self.target_mem_level):
                continue

            memory_constraints = node_memory_constraint.tensor_memory_constraints[buffer.name].memory_constraints
            assert len(memory_constraints) == 1, f"Tiled transient buffer {buffer.name} has more than one memory level!"
            constraint = next(iter(memory_constraints.values()))
            assert constraint.addr_space is not None, f"Address space of {constraint} cannot be None!"
            offset = constraint.addr_space[0]
            self._arena_allocate(ctxt, buffer, offset)

        return ctxt

    def _replace_variable_replacements(self, ctxt: NetworkContext, snippet: CodeSnippet,
                                       variable_replacement: VariableReplacementScheme) -> NetworkContext:
        op_repr = snippet.op_repr
        template = snippet.template

        replaced_vars = []

        for name, values in variable_replacement.per_tile_replacements.items():
            # Case where we have already replaced the variable
            if isinstance(op_repr[name], str):
                continue
            _type = variable_replacement.replacement_types[name]
            # LMACAN: Hoist values expects integers (should be the only thing we deal with for now...)
            int_values = [int(v) for v in values]
            assert all(int_v == v for int_v, v in zip(int_values, values)), f"Received non-int values"
            buff = self._hoist_values(ctxt, name, int_values, _type.referenced_type)
            ref = self._hoist_reference(ctxt, name + "_ref", buff)
            op_repr[name] = ref.name
            replaced_vars.append(name)

        self.dereference_vars(template.template, replaced_vars)

        return ctxt

    def _replace_tiled_tensors(self, ctxt: NetworkContext, snippet: CodeSnippet,
                               tiling_schedule: TilingSchedule) -> NetworkContext:
        op_repr = snippet.op_repr

        for name, offsets in itertools.chain(tiling_schedule.input_base_offsets.items(),
                                             tiling_schedule.output_base_offsets.items()):
            buffer = ctxt.lookup(op_repr[name])
            assert isinstance(buffer, VariableBuffer)
            unraveled_buffer = ctxt.unravel_reference(buffer)

            ref = self._hoist_reference(ctxt, name + "_ref", unraveled_buffer)
            ref = self._arena_allocate(ctxt, ref, offsets[0])
            op_repr[name] = ref.name

        return ctxt

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        self._init_prefix(name)

        if isinstance(execution_block, ClosureExecutionBlock):
            base_execution_block = execution_block.base_block
        else:
            base_execution_block = execution_block

        pattern_memory_constraint = base_execution_block.pattern_memory_constraint

        if pattern_memory_constraint is None:
            return ctxt, execution_block

        assert len(pattern_memory_constraint.node_constraints) == 1, "Only layerwise supported for now!"
        #assert len(executionBlock.codeSnippets) == 1, "Only layerwise supported for now!"

        node_memory_constraint = pattern_memory_constraint.node_constraints[0]

        possible_snippets = [
            node for node in base_execution_block.code_snippets if hasattr(node.template, 'tileConstraint')
        ]

        assert len(possible_snippets) == 1, "More than one template node with TCF found"

        snippet = possible_snippets[0]
        op_repr = snippet.op_repr
        template = snippet.template

        unraveled_op_repr = {
            key: ctxt.unravel_reference(ctxt.lookup(value)).name if ctxt.is_buffer(value) else value
            for key, value in op_repr.items()
        }

        variable_replacement, tiling_schedules = template.tileConstraint.wrap_tiling_solution(
            node_memory_constraint, self.target_mem_level, ctxt, unraveled_op_repr)

        minimal_variable_replacement, new_op_repr = minimize_variable_replacement(variable_replacement, op_repr)
        op_repr.update(new_op_repr)

        flat_tiling_schedule = copy.copy(tiling_schedules[0])
        for tiling_schedule in tiling_schedules[1:]:
            flat_tiling_schedule += tiling_schedule

        ctxt = self._replace_variable_replacements(ctxt, snippet, minimal_variable_replacement)
        ctxt = self._replace_tiled_tensors(ctxt, snippet, flat_tiling_schedule)
        ctxt = self._replace_transients(ctxt, op_repr, node_memory_constraint)

        tiling_replaced_ref_map = {}
        for key in list(flat_tiling_schedule.input_base_offsets.keys()) + list(
                flat_tiling_schedule.output_base_offsets.keys()):
            tiling_replaced_ref_map[unraveled_op_repr[key]] = op_repr[key]

        # Swap any original tensor occurances with the tiled targetMemLevel-local tensor
        for code_snippet in execution_block.code_snippets:
            template, snippet_op_repr = code_snippet.template, code_snippet.op_repr

            for key, value in snippet_op_repr.items():
                if isinstance(value, str) and value in tiling_replaced_ref_map:
                    snippet_op_repr[key] = tiling_replaced_ref_map[value]

            if "closureStructArgs" in snippet_op_repr:
                closure_args_struct: Struct = snippet_op_repr['closureStructArgs']
                struct_dict = closure_args_struct.value

                for key, value in struct_dict.items():
                    if value.reference_name in tiling_replaced_ref_map:
                        struct_dict[key] = type(value)(tiling_replaced_ref_map[value.reference_name], ctxt)

        self._deinit_prefix()

        return ctxt, execution_block


class TilingVariableReplacementUpdate(CodeTransformationPass, IntrospectiveCodeTransformationMixIn,
                                      TilingHoistingMixIn):

    _update_reference_template = NodeTemplate("""
    // UPDATE VARIABLE ${reference}
    ${reference} = &${baseReference}[${tileIdxVar}];
    """)

    def __init__(self, target_mem_level: str, tile_idx_var: str = "TILING_I"):
        super().__init__()
        self.tile_idx_var = tile_idx_var
        self.target_mem_level = target_mem_level

    def _generate_variable_updates(self, variable_replacement: VariableReplacementScheme, ctxt: NetworkContext,
                                   op_repr: OperatorRepresentation) -> list[CodeSnippet]:
        updates = []
        for key in variable_replacement.per_tile_replacements.keys():
            ref = ctxt.lookup(op_repr[key])
            assert isinstance(ref, _ReferenceBuffer)
            updates.append(
                CodeSnippet(self._update_reference_template, {
                    "reference": ref.name,
                    "tileIdxVar": self.tile_idx_var,
                    "baseReference": ref._reference_name
                }))
        return updates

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

        node_memory_constraint = pattern_memory_constraint.node_constraints[0]

        possible_snippets = [
            node for node in base_execution_block.code_snippets if hasattr(node.template, 'tileConstraint')
        ]

        assert len(possible_snippets) == 1, "More than one template node with TCF found"

        snippet = possible_snippets[0]
        op_repr = snippet.op_repr
        template = snippet.template

        unraveled_op_repr = {
            key: ctxt.unravel_reference(ctxt.lookup(value)).name if ctxt.is_buffer(value) else value
            for key, value in op_repr.items()
        }

        variable_replacement, _ = template.tileConstraint.wrap_tiling_solution(node_memory_constraint,
                                                                               self.target_mem_level, ctxt,
                                                                               unraveled_op_repr)

        minimal_variable_replacement, new_op_repr = minimize_variable_replacement(variable_replacement, op_repr)
        op_repr.update(new_op_repr)

        updates = self._generate_variable_updates(minimal_variable_replacement, ctxt, op_repr)

        for snippet in updates:
            execution_block.add_left(snippet.template, snippet.op_repr)

        return super().apply(ctxt, execution_block, name, verbose)
