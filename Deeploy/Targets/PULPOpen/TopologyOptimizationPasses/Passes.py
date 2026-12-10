# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from collections import OrderedDict

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import BranchingMatcher, Match
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, contextagnostic


def _squash_transpose_add_fun(graph: gs.Graph, match: Match, name: str):

    nodes_map = match.nodes_map

    # SCHEREMO: Check that perms are equal
    if not nodes_map['transpose1'].attrs['perm'] == nodes_map['transpose2'].attrs['perm']:
        return graph

    # SCHEREMO: Make sure we are requantizing layerwise
    if not (isinstance(nodes_map['add'].attrs['rqs1_add'], int)
            and isinstance(nodes_map['add'].attrs['rqs1_mul'], int)):
        return graph

    add_node = nodes_map['add']

    transpose_attrs = copy.deepcopy(nodes_map['transpose1'].attrs)
    new_inputs = [nodes_map['transpose1'].inputs[0], nodes_map['transpose2'].inputs[0]]
    new_outputs = [add_node.outputs[0]]

    graph.delete_node(nodes_map['transpose1'])
    graph.delete_node(nodes_map['transpose2'])
    new_add_out = gs.Variable(name = add_node.outputs[0].name + "_tp")
    new_add_out.shape = new_inputs[0].shape
    new_add_out.dtype = new_outputs[0].dtype

    add_node.outputs = [new_add_out]
    graph.layer(inputs = [new_add_out],
                outputs = [new_outputs[0]],
                op = "Transpose",
                name = add_node.name + "_transpose",
                attrs = transpose_attrs)

    return graph


@contextagnostic
class RQAddTransposeSquashPass(ReplaceSequentialPatternPass):

    def __init__(self):
        _input1 = gs.Variable(name = 'input_1')
        _input2 = gs.Variable(name = 'input_2')
        _add_in1 = gs.Variable(name = 'addIn1')
        _add_in2 = gs.Variable(name = 'addIn2')
        _add_out = gs.Variable(name = 'addOut')
        _rqs = gs.Variable(name = 'rqs')

        any_in1 = gs.Node(inputs = [_input1], outputs = [_add_in1], op = r'Transpose', name = 'transpose1')
        any_in2 = gs.Node(inputs = [_input2], outputs = [_add_in2], op = r'Transpose', name = 'transpose2')

        add_out = gs.Node(inputs = [_add_in1, _add_in2], outputs = [_add_out], op = 'RequantizedAdd', name = 'add')

        graph = gs.Graph(nodes = [any_in1, any_in2, add_out], inputs = [_input1, _input2], outputs = [_rqs])

        super().__init__(graph,
                         replacement_fn = _squash_transpose_add_fun,
                         name = "_SQUASH_TRANSPOSE_RQADD_PASS",
                         matcher = BranchingMatcher(regex_op = True))


def _merge_add_rq_fun(graph: gs.Graph, match: Match, name: str):

    nodes_map = match.nodes_map
    add_node = nodes_map['add']

    rq_dict = OrderedDict([("rqs1", None), ("rqs2", None), ("rqsOut", None)])

    for key, node in nodes_map.items():

        if node.outputs[0].name == add_node.inputs[0].name:
            rq_dict['rqs1'] = node
        elif node.outputs[0].name == add_node.inputs[1].name:
            rq_dict['rqs2'] = node
        elif node.inputs[0].name == add_node.outputs[0].name:
            rq_dict['rqsOut'] = node

    new_attrs = copy.copy(add_node.attrs)
    new_inputs = []

    if rq_dict['rqsOut'] is not None:
        new_outputs = rq_dict['rqsOut'].outputs
    else:
        new_outputs = add_node.outputs

    default_attrs = {
        "mul": 1,
        "add": 0,
        "div": gs.Constant('div', np.array(1)),
        'shift': gs.Constant('div', np.array(0))
    }
    guess_attrs = {"n_levels_out": 256, "signed": np.array([True])}
    for idx, (rq_key, node) in enumerate(rq_dict.items()):
        if node.op == "RequantShift":
            for key, attr in node.attrs.items():
                new_attrs[f"{rq_key}_{key}"] = attr

            if np.prod(node.inputs[1].values.shape) != 1:
                return graph

            if np.prod(node.inputs[2].values.shape) != 1:
                return graph

            if rq_key != 'rqsOut':
                new_inputs.append(node.inputs[0])

            new_attrs[f"{rq_key}_mul"] = int(node.inputs[1].values.item())
            new_attrs[f"{rq_key}_add"] = int(node.inputs[2].values.item() +
                                             new_attrs[f"{rq_key}_div"].values.item() // 2)
            new_attrs[f"{rq_key}_shift"] = int(np.log2(new_attrs[f"{rq_key}_div"].values.item()))

        else:
            for key, attr in default_attrs.items():
                new_attrs[f"{rq_key}_{key}"] = attr

            for key, attr in guess_attrs.items():
                if not key in node.attrs:
                    new_attrs[f"{rq_key}_{key}"] = attr
                else:
                    new_attrs[f"{rq_key}_{key}"] = node.attrs[key]
            if rq_key != 'rqsOut':
                new_inputs.append(add_node.inputs[idx])

    rq_add = gs.Node(op = "RequantizedAdd", name = name, attrs = new_attrs)
    graph.replace_insert_node(new_inputs, new_outputs, rq_add)

    return graph


@contextagnostic
class PULPAddRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        _input1 = gs.Variable(name = 'input_1')
        _input2 = gs.Variable(name = 'input_2')
        _add_in1 = gs.Variable(name = 'addIn1')
        _add_in2 = gs.Variable(name = 'addIn2')
        _add_out = gs.Variable(name = 'addOut')
        _rqs = gs.Variable(name = 'rqs')

        any_in1 = gs.Node(inputs = [_input1], outputs = [_add_in1], op = r'.*', name = 'any1')
        any_in2 = gs.Node(inputs = [_input2], outputs = [_add_in2], op = r'.*', name = 'any2')

        add_out = gs.Node(inputs = [_add_in1, _add_in2], outputs = [_add_out], op = 'Add', name = 'add')
        output = gs.Node(inputs = [_add_out], outputs = [_rqs], op = r'RequantShift', name = 'rqsOut')

        graph = gs.Graph(nodes = [any_in1, any_in2, add_out, output], inputs = [_input1, _input2], outputs = [_rqs])

        super().__init__(graph,
                         replacement_fn = _merge_add_rq_fun,
                         name = "_MERGE_ADDRQ_PASS",
                         matcher = BranchingMatcher(regex_op = True))


def _merge_conv_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    conv = matched_nodes[0]
    rqs = matched_nodes[1]

    total_shift = int(np.log2(rqs.attrs['div'].values.item()))

    # Artifically add half the shift division value to implement rounding
    rounding = 2**(total_shift - 1) if total_shift > 0 else 0

    rqs.inputs[-1].values = copy.deepcopy(rqs.inputs[-1].values) + rounding

    _inputs = list(conv.inputs) + list(rqs.inputs[1:])

    _outputs = rqs.outputs

    # RequantizedConv must run on the same engine Conv (not RequantShift) was
    # colored with. Hence, engine must be inherited from Conv or removed.
    attrs = {**conv.attrs, **rqs.attrs, "shift": total_shift}
    if "engine" in conv.attrs:
        attrs["engine"] = conv.attrs["engine"]  # engine inherited from Conv
    else:
        attrs.pop("engine", None)  # engine removed from attrs
    rqs_conv = gs.Node(op = 'RequantizedConv', name = name, attrs = attrs)
    graph.replace_insert_node(_inputs, _outputs, rqs_conv)

    return graph


@contextagnostic
class PULPConvRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['conv_out'], op = 'Conv', name = 'conv1')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_CONVRQ_PASS"
        super().__init__(graph, _merge_conv_rq_fun, name)


def _merge_gemm_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    gemm = matched_nodes[0]
    rqs = matched_nodes[1]

    total_shift = int(np.log2(rqs.attrs['div'].values.item()))

    rqs.inputs[-1].values = copy.deepcopy(rqs.inputs[-1].values) + 2**(total_shift - 1)

    # GEMM has add
    if len(list(gemm.inputs)) == 3:

        gemm.inputs[2].values = np.round(gemm.inputs[2].values * (rqs.inputs[1].values)) + rqs.inputs[2].values

        #gemm.inputs[2].values = gemm.inputs[2].values + np.round(rqs.inputs[2].values / (rqs.inputs[1].values + 1e-3))
        # Keep input, weight from GEMM
        # Take mul from RQS
        _inputs = list(gemm.inputs) + list(rqs.inputs[1:2])
    else:
        _inputs = list(gemm.inputs) + list(rqs.inputs[2:]) + list(rqs.inputs[1:2])
    _outputs = rqs.outputs
    attrs = {**gemm.attrs, **rqs.attrs}
    attrs['shift'] = gs.Constant(name = 'shift', values = np.array(total_shift))
    #attrs['mul']=gs.Constant(name='mul',values = np.array(rqs.inputs[1].values))
    rqs_gemm = gs.Node(op = 'RequantizedGemm', name = name, attrs = attrs)
    graph.replace_insert_node(_inputs, _outputs, rqs_gemm)

    return graph


@contextagnostic
class PULPGEMMRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['gemm_out'], op = 'Gemm', name = 'gemm')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_GEMMRQ_PASS"
        super().__init__(graph, _merge_gemm_rq_fun, name)


@contextagnostic
class PULPMatMulRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['gemm_out'], op = 'MatMul', name = 'gemm')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_GEMM_MATMUL_RQ_PASS"
        super().__init__(graph, _merge_gemm_rq_fun, name)
