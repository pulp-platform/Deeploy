# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from collections import namedtuple
from collections.abc import Iterable

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import TargetMemoryLevelMapping
from Deeploy.TilingExtension.GenericFlow import GenericFlow, GenericFlowState
from Deeploy.TilingExtension.MemoryConstraints import MemoryConstraint, NodeMemoryConstraint, TensorMemoryConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel

TensorMemLevelTuple = namedtuple("TensorMemLevelTuple", "tensor_name target_memory_level")


class PatternMemoryConstraintFlow(GenericFlow[TensorMemLevelTuple, gs.Node]):

    def __init__(self, ctxt: NetworkContext, pattern: list[gs.Node],
                 target_memory_level_mapping: TargetMemoryLevelMapping):
        super().__init__()
        self.ctxt = ctxt
        self.pattern = pattern
        self.pattern_node_names: set[str] = {node.name for node in pattern}
        self.target_memory_level_mapping = target_memory_level_mapping

    def flow(self,
             iterator: Iterable[gs.Node],
             initial_live_set: set[TensorMemLevelTuple] | None = None) -> list[GenericFlowState[TensorMemLevelTuple]]:

        if initial_live_set is None:
            _initial_live_set: set[TensorMemLevelTuple] = self._get_io_constraints()[0]
        else:
            _initial_live_set = initial_live_set | self._get_io_constraints()[0]

        flow_states = super().flow(iterator, _initial_live_set)
        return flow_states

    def _get_input_tensor_tuples(self, input_tensor_names: list[str]) -> set[TensorMemLevelTuple]:

        input_tensor_tuples: set[TensorMemLevelTuple] = set()

        for tensor_name in input_tensor_names:
            tensor_user_set = set(copy.deepcopy(self.ctxt.lookup(tensor_name)._users))
            pattern_tensor_user_set = [node for node in self.pattern if node.name in tensor_user_set]

            for required_user in pattern_tensor_user_set:
                target_memory_level = self.target_memory_level_mapping.lookup(required_user.name, tensor_name)
                input_tensor_tuples |= {TensorMemLevelTuple(tensor_name, target_memory_level)}

        return input_tensor_tuples

    def _get_output_tensor_tuples(self, output_tensor_names: list[str]) -> set[TensorMemLevelTuple]:

        output_tensor_tuples: set[TensorMemLevelTuple] = set()

        for node in self.pattern:
            output_names = [tensor.name for tensor in node.outputs]

            for tensor_name in output_names:
                if tensor_name in copy.deepcopy(output_tensor_names):
                    target_memory_level = self.target_memory_level_mapping.lookup(node.name, tensor_name)
                    output_tensor_tuples |= {TensorMemLevelTuple(tensor_name, target_memory_level)}

        return output_tensor_tuples

    def _get_io_names(self) -> tuple[list[str], list[str]]:

        def _contains_all(list_a: list, list_b: list) -> bool:
            if not len(list_b) < len(list_a):
                return False

            return all([entry in list_a for entry in list_b])

        produced_tensors = []
        input_tensors = []
        output_tensors = []

        pattern_node_names = [node.name for node in self.pattern]

        for node in self.pattern:
            in_tensor_names = [node.name for node in node.inputs]
            out_tensor_names = [node.name for node in node.outputs]

            for tensor in in_tensor_names:
                if tensor not in produced_tensors:
                    input_tensors.append(tensor)

            for tensor in out_tensor_names:
                produced_tensors.append(tensor)
                if not _contains_all(pattern_node_names, self.ctxt.lookup(tensor)._users):
                    output_tensors.append(tensor)

        return input_tensors, output_tensors

    def _get_io_constraints(self) -> tuple[set[TensorMemLevelTuple], set[TensorMemLevelTuple]]:

        input_tensor_names, output_tensor_names = self._get_io_names()

        pattern_input_constraints = self._get_input_tensor_tuples(input_tensor_names)
        pattern_output_constraints = self._get_output_tensor_tuples(output_tensor_names)

        return pattern_input_constraints, pattern_output_constraints

    def compute_gen_set(self, step: gs.Node) -> set[TensorMemLevelTuple]:

        return_set: set[TensorMemLevelTuple] = set()
        for tensor in step.outputs:
            target_memory_level = self.target_memory_level_mapping.lookup(step.name, tensor.name)
            return_set.add(TensorMemLevelTuple(tensor.name, target_memory_level))

        return return_set

    def compute_kill_set(self, step: gs.Node) -> set[TensorMemLevelTuple]:

        return_set: set[TensorMemLevelTuple] = set()
        kill_tensor_names: list[str] = []

        _, output_tensor_names = self._get_io_names()

        intermediate_tensor_names = [tensor.name for tensor in step.inputs if tensor.name not in output_tensor_names]
        for tensor_name in intermediate_tensor_names:
            pattern_users = [node for node in self.ctxt.lookup(tensor_name)._users if node in self.pattern_node_names]
            assert pattern_users != [], f"Tensor {tensor_name} has no users in this pattern and is not an output!"
            if step.name == pattern_users[-1]:
                kill_tensor_names.append(tensor_name)

        for tensor_name in kill_tensor_names:
            target_memory_level = self.target_memory_level_mapping.lookup(step.name, tensor_name)
            return_set.add(TensorMemLevelTuple(tensor_name, target_memory_level))

        return return_set


class GraphMemoryConstraintFlow(GenericFlow[TensorMemLevelTuple, list[gs.Node]]):

    def __init__(self, ctxt: NetworkContext, target_memory_level_mapping: TargetMemoryLevelMapping):
        self.ctxt = ctxt
        self._pattern_flow_states: list[list[GenericFlowState[TensorMemLevelTuple]]] = []
        self.target_memory_level_mapping = target_memory_level_mapping

    @property
    def pattern_flow_state(self):
        if not len(self._pattern_flow_states) > 0:
            return None

        return self._pattern_flow_states[-1]

    def pre_compute_step(self, step: list[gs.Node]) -> None:

        constraint_flow = PatternMemoryConstraintFlow(self.ctxt, step, self.target_memory_level_mapping)
        if self.pattern_flow_state is not None:
            flow_states = constraint_flow.flow(step, self.pattern_flow_state[-1].live_set)
        else:
            flow_states = constraint_flow.flow(step, None)

        self._pattern_flow_states.append(flow_states)

    def compute_gen_set(self, step: list[gs.Node]) -> set[TensorMemLevelTuple]:

        gen_set = set()
        output_constraints = self.pattern_flow_state[-1].live_set - self.pattern_flow_state[0].live_set
        for constraint in output_constraints:
            gen_set.add(
                TensorMemLevelTuple(constraint.tensor_name,
                                    self.ctxt.lookup(constraint.tensor_name)._memoryLevel))

        return gen_set

    def compute_kill_set(self, step: list[gs.Node]) -> set[TensorMemLevelTuple]:

        kill_set = set()

        # SCHEREMO: pretty straightforward, just use the current patternFlow liveSet
        live_set = [
            tensor_tuple for tensor_tuple in self.pattern_flow_state[0].live_set
            if not isinstance(self.ctxt.lookup(tensor_tuple.tensor_name), ConstantBuffer)
        ]

        input_constraints = live_set

        pattern_node_names = [node.name for node in step]

        for constraint in input_constraints:
            ref_buffer = self.ctxt.lookup(constraint.tensor_name)

            user_list = ref_buffer._users

            if len(user_list) == 0:
                continue

            if user_list[-1] in pattern_node_names and not isinstance(ref_buffer, ConstantBuffer):

                kill_constraint = TensorMemLevelTuple(constraint.tensor_name,
                                                      self.ctxt.lookup(constraint.tensor_name)._memoryLevel)
                kill_set.add(kill_constraint)

        return kill_set


def convert_flow_state2_node_memory_constraint(tiler_model: TilerModel,
                                               ctxt: NetworkContext,
                                               flow_state: GenericFlowState[TensorMemLevelTuple],
                                               use_max: bool = False) -> NodeMemoryConstraint:

    node_memory_constraint = NodeMemoryConstraint()

    memory_occupying_set = flow_state.live_set | flow_state.gen_set
    _inputs = [item.tensor_name for item in flow_state.live_set]
    _outputs = [item.tensor_name for item in flow_state.gen_set]

    for tensor_name, memory_level in sorted(memory_occupying_set):

        if tiler_model.exists_copy_idx(tensor_name):
            tiler_model.add_tensor_num_of_elt_to_model(ctxt, tensor_name)
            memory_size = tiler_model.get_tensor_number_of_elt_var(tensor_name)

            if use_max:
                _memory_size = memory_size.Max()
            else:
                _memory_size = memory_size

        else:
            # SCHEREMO: This means the tensor is passed through, we don't tile it
            _memory_size = int(np.prod(ctxt.lookup(tensor_name).shape))

        element_memory_size = _memory_size
        mem_level_constraint = MemoryConstraint(memory_level, element_memory_size)
        tensor_constraint = TensorMemoryConstraint(tensor_name, {memory_level: mem_level_constraint}, ctxt)

        if tensor_name in _inputs:
            io_dir = "input"
        elif tensor_name in _outputs:
            io_dir = "output"
        else:
            io_dir = "intermediate"

        node_memory_constraint.add_tensor_constraint(tensor_constraint, io_dir)

    return node_memory_constraint
