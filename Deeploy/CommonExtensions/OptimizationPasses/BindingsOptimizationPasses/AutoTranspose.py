# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.BindingsOptimizationPasses.bindingUtils import bypass_node, \
    edit_attribute
from Deeploy.CommonExtensions.OptimizationPasses.BindingsOptimizationPasses.PassClasses import bindingaware
from Deeploy.CommonExtensions.OptimizationPasses.Matchers import BranchingMatcher, Match, NonBranchingMatcher
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, SequentialPass
from Deeploy.DeeployTypes import NetworkContext


def _merge_transpose_requant_inputs_fun(ctxt: NetworkContext, layer_binding, match: Match, name: str):

    nodes_map = match.nodes_map
    in1_node = nodes_map['any1']
    rq_node = nodes_map['rqsOut']

    merge_condition = lambda node: all([
        node.op == "Transpose", not "bypass" in node.attrs.keys(),
        len(node.outputs[0].outputs) == 1, rq_node.attrs["targetMemoryLevelMap"][rq_node.outputs[0].name] == "L1",
        ctxt.lookup(node.outputs[0].name)._memoryLevel != "L1"
    ])

    # if rqNode.op == "RequantizedAdd":
    #     return ctxt, layerBinding

    if not hasattr(ctxt.lookup(in1_node.outputs[0].name), "_memoryLevel"):
        return ctxt, layer_binding

    ordered_input_names = [inp.name for inp in rq_node.inputs]

    if merge_condition(in1_node):

        idx = ordered_input_names.index(in1_node.outputs[0].name)

        edit_attribute(layer_binding, rq_node, f"in{idx}_perm", in1_node.attrs["perm"])
        edit_attribute(layer_binding, in1_node, "bypass", 1)
        ctxt, layer_binding = bypass_node(ctxt, layer_binding, in1_node)

    if 'any2' not in nodes_map.keys():
        return ctxt, layer_binding

    in2_node = nodes_map['any2']

    if not hasattr(ctxt.lookup(in2_node.outputs[0].name), "_memoryLevel"):
        return ctxt, layer_binding

    if merge_condition(in2_node):
        idx = ordered_input_names.index(in2_node.outputs[0].name)

        edit_attribute(layer_binding, rq_node, f"in{idx}_perm", in2_node.attrs["perm"])
        edit_attribute(layer_binding, in2_node, "bypass", 1)
        ctxt, layer_binding = bypass_node(ctxt, layer_binding, in2_node)

    return ctxt, layer_binding


def _merge_transpose_requant_outputs_fun(ctxt: NetworkContext, layer_binding, match: Match, name: str):

    nodes_map = match.nodes_map

    out_node = nodes_map['anyOut']
    rq_node = nodes_map['rqs']

    if not hasattr(ctxt.lookup(rq_node.outputs[0].name), "_memoryLevel"):
        return ctxt, layer_binding

    merge_condition = lambda node: all([
        node.op == "Transpose", not "bypass" in node.attrs.keys(),
        len(rq_node.outputs[0].outputs) == 1, rq_node.attrs["targetMemoryLevelMap"][rq_node.outputs[0].name] == "L1",
        ctxt.lookup(rq_node.outputs[0].name)._memoryLevel != "L1"
    ])

    if merge_condition(out_node):
        edit_attribute(layer_binding, rq_node, "out_perm", out_node.attrs["perm"])
        edit_attribute(layer_binding, out_node, "bypass", 1)

    return ctxt, layer_binding


@bindingaware
class _CAPass(ReplaceSequentialPatternPass):
    pass


@bindingaware
class AutoTransposeMergeOutputsPass(SequentialPass):

    def _build_single_var_graph(self) -> gs.Graph:

        _input1 = gs.Variable(name = 'input_1')

        _rqs = gs.Variable(name = 'rqsVar')
        _rqs_out = gs.Variable(name = 'rqsOutput')

        output = gs.Node(inputs = [_input1], outputs = [_rqs], op = r'Requantized.*', name = 'rqs')
        rqs_out = gs.Node(inputs = [_rqs], outputs = [_rqs_out], op = r'.*', name = 'anyOut')

        graph = gs.Graph(nodes = [output, rqs_out], inputs = [_input1], outputs = [_rqs_out]).cleanup()

        return graph

    def _build_dual_var_graph(self) -> gs.Graph:

        _input1 = gs.Variable(name = 'input_1')
        _input2 = gs.Variable(name = 'input_2')

        _rqs = gs.Variable(name = 'rqsVar')
        _rqs_out = gs.Variable(name = 'rqsOutput')

        output = gs.Node(inputs = [_input1, _input2], outputs = [_rqs], op = r'Requantized.*', name = 'rqs')
        rqs_out = gs.Node(inputs = [_rqs], outputs = [_rqs_out], op = r'.*', name = 'anyOut')

        graph = gs.Graph(nodes = [output, rqs_out], inputs = [_input1, _input2], outputs = [_rqs_out]).cleanup()

        return graph

    def __init__(self):

        pass1 = _CAPass(self._build_single_var_graph(),
                        replacement_fn = _merge_transpose_requant_outputs_fun,
                        name = "_MERGE_TransposeRQ_PASS",
                        matcher = NonBranchingMatcher(regex_op = True))

        pass2 = _CAPass(self._build_dual_var_graph(),
                        replacement_fn = _merge_transpose_requant_outputs_fun,
                        name = "_MERGE_TransposeRQ_PASS",
                        matcher = BranchingMatcher(regex_op = True))

        super().__init__(pass1, pass2)


@bindingaware
class AutoTransposeMergeInputsPass(SequentialPass):

    def _build_single_var_graph(self) -> gs.Graph:

        _input1 = gs.Variable(name = 'input_1')
        _rq_in1 = gs.Variable(name = 'rqIn1')

        _rqs = gs.Variable(name = 'rqs')

        any_in1 = gs.Node(inputs = [_input1], outputs = [_rq_in1], op = r'.*', name = 'any1')
        output = gs.Node(inputs = [_rq_in1], outputs = [_rqs], op = r'Requantized.*', name = 'rqsOut')

        graph = gs.Graph(nodes = [any_in1, output], inputs = [_input1], outputs = [_rqs])

        return graph

    def _build_dual_var_graph(self) -> gs.Graph:

        _input1 = gs.Variable(name = 'input_1')
        _input2 = gs.Variable(name = 'input_2')

        _rq_in1 = gs.Variable(name = 'rqIn1')
        _rq_in2 = gs.Variable(name = 'rqIn2')

        _rqs = gs.Variable(name = 'rqs')
        _rqs_out = gs.Variable(name = 'rqs')

        any_in1 = gs.Node(inputs = [_input1], outputs = [_rq_in1], op = r'.*', name = 'any1')
        any_in2 = gs.Node(inputs = [_input2], outputs = [_rq_in2], op = r'.*', name = 'any2')

        output = gs.Node(inputs = [_rq_in1, _rq_in2], outputs = [_rqs], op = r'Requantized.*', name = 'rqsOut')

        graph = gs.Graph(nodes = [any_in1, any_in2, output], inputs = [_input1, _input2], outputs = [_rqs])

        return graph

    def __init__(self):

        pass1 = _CAPass(self._build_single_var_graph(),
                        replacement_fn = _merge_transpose_requant_inputs_fun,
                        name = "_MERGE_TransposeRQ_PASS",
                        matcher = NonBranchingMatcher(regex_op = True))

        pass2 = _CAPass(self._build_dual_var_graph(),
                        replacement_fn = _merge_transpose_requant_inputs_fun,
                        name = "_MERGE_TransposeRQ_PASS",
                        matcher = BranchingMatcher(regex_op = True))

        super().__init__(pass1, pass2)


@bindingaware
class AutoTransposeMergePass(SequentialPass):

    def __init__(self):

        pass1 = AutoTransposeMergeInputsPass()
        # SCHEREMO: Not sure if PULP supports DMA'ing outputs transposed
        #pass2 = AutoTransposeMergeOutputsPass()

        super().__init__(pass1)
