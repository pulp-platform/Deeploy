# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from collections import OrderedDict
from functools import partial

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import BranchingMatcher, Match, NonBranchingMatcher
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, contextagnostic


def _merge_trueintegerdiv_rq_fun(graph: gs.Graph, match: Match, name: str):

    matched_nodes = [m for k, m in match.nodes_map.items()]

    integer_div = matched_nodes[0]
    rqs2 = matched_nodes[1]

    rqs2_add = rqs2.inputs[2]
    rqs2_mul = rqs2.inputs[1]
    rqs2_div = rqs2.attrs["div"]

    if not isinstance(rqs2_add, gs.Constant) or np.prod(rqs2_add.shape) > 1:
        return graph

    if not rqs2_add.values.item() == 0:
        return graph

    if not isinstance(rqs2_mul, gs.Constant) or np.prod(rqs2_mul.shape) > 1:
        return graph

    delta = integer_div.attrs['Delta']
    eta = integer_div.attrs['eta']
    eps = integer_div.attrs['eps']
    y = integer_div.attrs['y']

    stretch = 2**8

    coeff = np.floor(((delta * eta) / (y * eta + eps))) * stretch

    rqs2_mul.values = np.round(rqs2_mul.values * coeff)
    rqs2.attrs['div'].values = rqs2.attrs['div'].values * stretch

    _inputs = [*integer_div.inputs[:1], *rqs2.inputs[1:]]
    _outputs = rqs2.outputs

    new_rqs = gs.Node(op = "RequantShift", name = rqs2.name + "_repl", attrs = {**rqs2.attrs})

    graph.replace_insert_node(_inputs, _outputs, new_rqs)

    return graph


@contextagnostic
class MergeTrueIntegerDivRequantShiftPass(ReplaceSequentialPatternPass):

    def __init__(self):
        passes = []
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input],
                             outputs = ['integerdiv_out'],
                             op = 'TrueIntegerDiv',
                             name = 'integerdiv')
        output = graph.layer(inputs = output, outputs = ['rqs_2'], op = 'RequantShift', name = 'rqs2')

        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_TRUEINTEGERDIV_PASS"
        super().__init__(graph, _merge_trueintegerdiv_rq_fun, name)


def _merge_integerdiv_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    integerdiv = matched_nodes[0]
    rqs = matched_nodes[1]
    total_shift = np.round(np.log2(rqs.attrs['div'].values))

    normalized_add = rqs.inputs[-1].values / rqs.inputs[-2].values
    if normalized_add.ndim == 0:
        normalized_add = normalized_add.astype(np.float64)
    rqs.inputs[-1].values = np.round(normalized_add + 1e-3)  # normalize add

    shift_node = gs.Constant(f'{integerdiv.name}_shift', np.array(total_shift))
    _inputs = list(integerdiv.inputs) + list(rqs.inputs[1:]) + [shift_node]
    _outputs = rqs.outputs

    rqs_integer_div = gs.Node(op = 'RQIntegerDiv', name = name, attrs = {**integerdiv.attrs, **rqs.attrs})
    graph.replace_insert_node(_inputs, _outputs, rqs_integer_div)

    return graph


@contextagnostic
class IntegerDivRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        passes = []
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['integerdiv_out'], op = 'IntegerDiv', name = 'integerdiv')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_INTEGERDIV_PASS"
        super().__init__(graph, _merge_integerdiv_rq_fun, name)


def _merge_ihardswish_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    ihardswish = matched_nodes[0]
    rqs = matched_nodes[1]
    total_shift = np.round(np.log2(rqs.attrs['div'].values))

    if not len(rqs.inputs) == 3:
        return

    if not (rqs.inputs[1].shape == [] or np.prod(rqs.inputs[1].shape) == 1):
        return

    if not (rqs.inputs[2].shape == [] or np.prod(rqs.inputs[2].shape) == 1):
        return

    if not isinstance(rqs.inputs[1], gs.Constant):
        return

    if not isinstance(rqs.inputs[2], gs.Constant):
        return

    normalized_add = rqs.inputs[-1].values / rqs.inputs[-2].values
    if normalized_add.ndim == 0:
        normalized_add = normalized_add.astype(np.float64)
    rqs.inputs[-1].values = np.round(normalized_add + 1e-3)  # normalize add

    requant_args = {"mul": rqs.inputs[1].values.item(), "add": rqs.inputs[2].values.item(), "shift": total_shift}

    _inputs = list(ihardswish.inputs)
    _outputs = rqs.outputs

    rqs_i_hardswish = gs.Node(op = 'RequantizediHardswish',
                              name = name,
                              attrs = {
                                  **ihardswish.attrs,
                                  **rqs.attrs,
                                  **requant_args
                              })
    graph.replace_insert_node(_inputs, _outputs, rqs_i_hardswish)

    return graph


@contextagnostic
class iHardswishRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['ihardswish_out'], op = 'iHardswish', name = 'ihardswish')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = f"_MERGE_iHARDSWISHRQ_PASS"
        super().__init__(graph, _merge_ihardswish_rq_fun, name)


def _merge_igelu_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    igelu = matched_nodes[0]
    rqs = matched_nodes[1]
    total_shift = np.round(np.log2(rqs.attrs['div'].values))

    normalized_add = rqs.inputs[-1].values / rqs.inputs[-2].values
    if normalized_add.ndim == 0:
        normalized_add = normalized_add.astype(np.float64)
    rqs.inputs[-1].values = np.round(normalized_add + 1e-3)  # normalize add

    shift_node = gs.Constant(f'{igelu.name}_shift', np.array(total_shift))
    _inputs = list(igelu.inputs) + list(rqs.inputs[1:]) + [shift_node]
    _outputs = rqs.outputs

    rqs_i_gelu = gs.Node(op = 'RequantizediGELU', name = name, attrs = {**igelu.attrs, **rqs.attrs})
    graph.replace_insert_node(_inputs, _outputs, rqs_i_gelu)

    return graph


@contextagnostic
class iGELURequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        passes = []
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['igelu_out'], op = 'iGELU', name = 'igelu')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = f"_MERGE_iGELURQ_PASS"
        super().__init__(graph, _merge_igelu_rq_fun, name)


def _merge_rqs_add_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    add = matched_nodes[0]
    rqs = matched_nodes[1]

    if (isinstance(add.inputs[0], gs.Constant) or isinstance(add.inputs[1], gs.Constant)) and isinstance(
            rqs.inputs[2], gs.Constant):
        if isinstance(add.inputs[0], gs.Constant):
            idx = 1  # Non-constant idx
            constant_tensor = add.inputs[0]
        else:
            idx = 0  # non-constant idx
            constant_tensor = add.inputs[1]
        if constant_tensor.values.shape != tuple(add.outputs[0].shape):
            rqs.inputs[2].values = (rqs.inputs[1].values * constant_tensor.values) + rqs.inputs[2].values
            add.inputs[(idx + 1) % 2].values = add.inputs[(idx + 1) % 2].values * 0
            rqs.inputs[0] = add.inputs[idx]
        return graph
    else:
        return graph


@contextagnostic
class MergeConstAddAndRequantPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['add_out'], op = 'Add', name = 'add1')
        output = graph.layer(inputs = output, outputs = ['rqs_out'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs = [_input]

        name = "_MERGE_RQS_ADD_PASS"
        super().__init__(graph, _merge_rqs_add_fun, name)


def _skip_rqs_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    node = matched_nodes[0]
    rqs = matched_nodes[1]

    # Check if it is a unity requant
    mul = rqs.inputs[1].values
    add = rqs.inputs[2].values
    if (rqs.attrs['div'].values == mul).all() and (add == 0).all():
        # Remove the requant node
        graph.replace_insert_node(node.inputs, rqs.outputs, node)

    return graph


@contextagnostic
class SkipUnityRequantPass(ReplaceSequentialPatternPass):

    def __init__(self, previous_op_regex: str, num_inputs: int = 1):
        if previous_op_regex == "":
            raise ValueError('Operator not set!')

        graph = gs.Graph()
        inputs = [gs.Variable(name = f'input_{i}') for i in range(num_inputs)]
        output = graph.layer(inputs = inputs, outputs = ['op_out'], op = previous_op_regex)
        output = graph.layer(inputs = output, outputs = ['rqs_out'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs = inputs

        name = "_SKIP_RQS_PASS"
        super().__init__(graph, _skip_rqs_fun, name, NonBranchingMatcher(regex_op = True))


def _skip_emptyconcat_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    concat = matched_nodes[0]

    remove = False
    empty_inputs = []
    for inp in concat.inputs:
        # Check if one of the shapes is zero
        if np.prod(inp.shape) == 0:
            empty_inputs.append(inp)
            remove = True
            break

    if remove:
        # Check if one of the inputs is empty
        for inp in concat.inputs:
            # Check if one of the shapes is non-zero
            if np.prod(inp.shape) != 0:
                for output_node in list(concat.outputs[0].outputs):
                    # Swap the outputTensor with inputTensor in the downstream nodes
                    output_node.inputs[output_node.inputs.index(concat.outputs[0])] = inp
                concat.inputs.clear()
                concat.outputs.clear()

                # Check if inputs are global inputs and remove them
                graph.inputs = [inp for inp in graph.inputs if inp not in empty_inputs]

                graph.cleanup().toposort()
                return graph

    return graph


@contextagnostic
class SkipEmptyConcatPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        _input2 = gs.Variable(name = 'input_2')
        output = graph.layer(inputs = [_input, _input2], outputs = ['concat_out'], op = 'Concat')
        graph.outputs.append(output)
        graph.inputs = [_input, _input2]

        name = "_SKIP_EMPTY_CONCAT_PASS"
        super().__init__(graph, _skip_emptyconcat_fun, name)


def _split_add_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    add = matched_nodes[0]

    inputs = add.inputs
    if len(inputs) > 2:
        result = [inputs[0]]
        for i in range(0, len(inputs) - 1):
            result = graph.layer(op = "Add",
                                 name = name + f'_Add{i}',
                                 inputs = [result[0], inputs[i + 1]],
                                 outputs = [name + f'_Add{i}_out'])

        add.outputs[0].outputs[0].inputs[0] = result[0]

        add.inputs.clear()
        add.outputs.clear()
        graph.cleanup().toposort()

    return graph


@contextagnostic
class SplitAddPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['add_out'], op = 'Add', name = 'add1')
        graph.outputs.append(output)
        graph.inputs = [_input]

        name = "_SPLIT_ADD_PASS"
        super().__init__(graph, _split_add_fun, name)


def _extract_padding_fun_conv(graph: gs.Graph, match: Match, name: str, value = 0):

    matched_nodes = [m for k, m in match.nodes_map.items()]
    conv = matched_nodes[0]
    if 'pads' in conv.attrs and np.sum(conv.attrs['pads']) > 1:
        pads = copy.deepcopy(conv.attrs['pads'])
        shape = copy.deepcopy(conv.inputs[0].shape)
        new_pads = np.zeros(2 * len(shape))
        assert len(shape) - 2 == len(pads) / 2, "Conv padding dims do not match!"
        new_shape = shape

        begin_pads = pads[0:len(pads) // 2]
        end_pads = pads[len(pads) // 2:]
        for idx, i in enumerate(begin_pads):
            new_shape[2 + idx] = new_shape[2 + idx] + i
            new_pads[2 + idx] = i

        for idx, i in enumerate(end_pads):
            new_shape[2 + idx] = new_shape[2 + idx] + i
            new_pads[len(new_pads) // 2 + 2 + idx] = i

        new_conv_input = gs.Variable(name + '_padded_input', dtype = np.float32, shape = new_shape)
        #valConst = gs.Constant('value', np.array(0))
        conv.attrs['pads'] = [0 for pad in conv.attrs['pads']]
        new_pad = gs.Node(op = 'Pad',
                          name = name + '_pad',
                          attrs = {
                              'pads': new_pads,
                              'mode': 'constant',
                              'value': value
                          },
                          inputs = [conv.inputs[0]],
                          outputs = [new_conv_input])

        conv.inputs[0] = new_conv_input
        graph.nodes.append(new_pad)
        graph.cleanup().toposort()

    return graph


def _extract_padding_fun_maxpool(graph: gs.Graph, match: Match, name: str, value = 0):

    matched_nodes = [m for k, m in match.nodes_map.items()]
    pool = matched_nodes[0]

    if 'pads' in pool.attrs and np.sum(pool.attrs['pads']) > 1:
        pads = copy.deepcopy(pool.attrs['pads'])
        shape = copy.deepcopy(pool.inputs[0].shape)
        new_pads = np.zeros(2 * len(shape))

        if len(shape) - 2 != len(pads) / 2:
            raise ValueError(f"MaxPool padding dims do not match! Shape: {shape}, Pads: {pads}")

        new_shape = shape
        begin_pads = pads[:len(pads) // 2]
        end_pads = pads[len(pads) // 2:]

        for idx, i in enumerate(begin_pads):
            new_shape[2 + idx] += i
            new_pads[2 + idx] = i

        for idx, i in enumerate(end_pads):
            new_shape[2 + idx] += i
            new_pads[len(new_pads) // 2 + 2 + idx] = i

        new_pool_input = gs.Variable(name + '_padded_input', dtype = np.float32, shape = new_shape)
        pool.attrs['pads'] = [0 for _ in pool.attrs['pads']]

        if pool.inputs[0].dtype == np.float32:
            value = -np.inf
        else:
            value = -128

        new_pad = gs.Node(op = 'Pad',
                          name = name + '_pad',
                          attrs = {
                              'pads': new_pads,
                              'mode': 'constant',
                              'value': value
                          },
                          inputs = [pool.inputs[0]],
                          outputs = [new_pool_input])

        pool.inputs[0] = new_pool_input
        graph.nodes.append(new_pad)
        graph.cleanup().toposort()

    return graph


@contextagnostic
class ExtractPaddingFromPoolPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['pool_out'], op = 'MaxPool', name = 'maxpool1')
        graph.outputs.append(output)
        graph.inputs = [_input]

        name = "_EXTRACT_POOL_PASS"

        super().__init__(graph, _extract_padding_fun_maxpool, name)


@contextagnostic
class ExtractPaddingFromConvPass(ReplaceSequentialPatternPass):

    def __init__(self):
        passes = []
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['conv_out'], op = 'Conv', name = 'conv1')
        graph.outputs.append(output)
        graph.inputs = [_input]

        name = "_EXTRACT_CONV_PASS"
        super().__init__(graph, _extract_padding_fun_conv, name)


def _merge_matmul_add_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    gemm = matched_nodes[0]
    add = matched_nodes[1]

    if len(gemm.inputs) != 2 or len(gemm.outputs) != 1 or len(add.inputs) != 2:
        return graph

    product = gemm.outputs[0]
    # Add is commutative; identify its other input by connectivity, not constness.
    bias_inputs = [tensor for tensor in add.inputs if tensor is not product]
    if len(bias_inputs) != 1 or not any(tensor is product for tensor in add.inputs):
        return graph
    _bias = bias_inputs[0]
    if any(tensor is product for tensor in graph.outputs) or len(product.outputs) != 1:
        return graph

    # Gemm only supports matrices and a bias broadcasting into the matrix result.
    # Batched/vector MatMul and Add broadcasts that expand the result must remain separate.
    a_shape, b_shape, bias_shape = gemm.inputs[0].shape, gemm.inputs[1].shape, _bias.shape
    if a_shape is None or b_shape is None or bias_shape is None:
        return graph
    if len(a_shape) != 2 or len(b_shape) != 2:
        return graph
    if not all(isinstance(dim, (int, np.integer)) for dim in (*a_shape, *b_shape, *bias_shape)):
        return graph
    output_shape = (a_shape[0], b_shape[1])
    if a_shape[1] != b_shape[0] or len(bias_shape) > 2:
        return graph
    try:
        if np.broadcast_shapes(output_shape, tuple(bias_shape)) != output_shape:
            return graph
    except ValueError:
        return graph

    _inputs = gemm.inputs + [_bias]
    _outputs = add.outputs

    rqs_gemm = gs.Node(op = 'Gemm', name = name, attrs = {'alpha': 1.0, 'beta': 1.0})
    graph.replace_insert_node(_inputs, _outputs, rqs_gemm)

    return graph


@contextagnostic
class MatMulAddMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['gemm_out'], op = 'MatMul', name = 'gemm')
        output = graph.layer(inputs = output, outputs = ['add_out'], op = 'Add', name = 'add')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_MATMUL_ADD_PASS"
        super().__init__(graph, _merge_matmul_add_fun, name)


def _propagate_requant_fun(graph: gs.Graph, match: Match, name: str):

    matched_nodes = [m for k, m in match.nodes_map.items()]
    add = matched_nodes[0]
    rqs = matched_nodes[1]

    input_node1 = add.inputs[0]
    input_node2 = add.inputs[1]

    new_add1 = gs.Constant(name = name + '_rqs1_add', values = rqs.inputs[2].values)
    new_add2 = gs.Constant(name = name + '_rqs2_add', values = rqs.inputs[2].values)
    new_mul1 = gs.Constant(name = name + '_rqs1_mul', values = rqs.inputs[1].values)
    new_mul2 = gs.Constant(name = name + '_rqs2_mul', values = rqs.inputs[1].values)

    new_add_input1 = gs.Variable(name + '_add_in_1', dtype = np.float32, shape = input_node1.shape)
    new_add_input2 = gs.Variable(name + '_add_in_2', dtype = np.float32, shape = input_node2.shape)

    new_rqs_1 = gs.Node(op = 'RequantShift',
                        name = name + '_rqs1',
                        attrs = rqs.attrs,
                        inputs = [input_node1, new_mul1, new_add1],
                        outputs = [new_add_input1])
    new_rqs_2 = gs.Node(op = 'RequantShift',
                        name = name + '_rqs2',
                        attrs = rqs.attrs,
                        inputs = [input_node2, new_mul2, new_add2],
                        outputs = [new_add_input2])

    graph.nodes.append(new_rqs_1)
    graph.nodes.append(new_rqs_2)

    add.inputs = [new_add_input1, new_add_input2]
    graph.delete_node(rqs)

    return graph


@contextagnostic
class PropagateRequantThroughAddPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        _input2 = gs.Variable(name = 'input_2')
        output = graph.layer(inputs = [_input, _input2], outputs = ['add_out'], op = 'Add', name = 'add1')
        output = graph.layer(inputs = output, outputs = ['r1_out'], op = 'RequantShift', name = 'r1')
        graph.outputs.append(output)
        graph.inputs = [_input, _input2]

        name = "_OPT_ADD_RQS_PASS"
        super().__init__(graph, _propagate_requant_fun, name)


def _merge_requant_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    attrs = {}
    rqs1 = matched_nodes[0]
    rqs2 = matched_nodes[1]

    div1 = rqs1.attrs['div'].values
    div2 = rqs2.attrs['div'].values
    new_div = max(div1, div2)
    min_div = min(div1, div2)
    n_levels = max(rqs1.attrs['n_levels_out'].values, rqs2.attrs['n_levels_out'].values)
    signed = max(rqs1.attrs['signed'].values, rqs2.attrs['signed'].values)

    attrs['div'] = gs.Constant(name = 'div', values = new_div)
    attrs['n_levels'] = gs.Constant(name = 'n_levels', values = n_levels)
    attrs['signed'] = gs.Constant(name = 'signed', values = signed)

    if isinstance(rqs1.inputs[1], gs.Constant) and isinstance(rqs1.inputs[2], gs.Constant) and \
       isinstance(rqs2.inputs[1], gs.Constant) and isinstance(rqs2.inputs[2], gs.Constant):
        mul1 = rqs1.inputs[1].values
        mul2 = rqs2.inputs[1].values
        add1 = rqs1.inputs[2].values
        add2 = rqs2.inputs[2].values

        new_mul = (mul1 * mul2)
        new_add = (add1 * mul2) + (div1 * add2)

        new_mul = gs.Constant(name = rqs1.name + name + '_mul', values = np.array(np.round(new_mul / min_div)))
        new_add = gs.Constant(name = rqs1.name + name + '_add', values = np.array(np.round(new_add / min_div)))

        _inputs = [rqs1.inputs[0], new_mul, new_add]
        _outputs = rqs2.outputs
        new_trans = gs.Node(op = 'RequantShift', name = name, attrs = attrs)
        graph.replace_insert_node(_inputs, _outputs, new_trans)
        return graph
    else:
        return graph


@contextagnostic
class MergeRequantPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['r1_out'], op = 'RequantShift', name = 'r1')
        output = graph.layer(inputs = output, outputs = ['r2_out'], op = 'RequantShift', name = 'r2')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_OPT_RQS_PASS"
        super().__init__(graph, _merge_requant_fun, name)


def _merge_transposes_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    t1 = matched_nodes[0]
    t2 = matched_nodes[1]

    #Transpose forth and back - delete both nodes

    if (t1.inputs[0].shape == t2.outputs[0].shape):
        # Find Nodes-to-be-replaced
        graph.delete_node(t2)
        graph.delete_node(t1)
        graph.cleanup().toposort()
        return graph
    # Net the transpose
    else:
        p1 = t1.attrs['perm']
        p2 = t2.attrs['perm']
        new_perm = [p1[idx] for idx in p2]

    _inputs = list(t1.inputs)
    _outputs = list(t2.outputs)

    # Check if one of the intermedate nodes is a output node
    for node in t1.outputs:
        if node in graph.outputs:
            return graph

    new_trans = gs.Node(op = 'Transpose', name = name, attrs = {"perm": new_perm})
    graph.replace_insert_node(_inputs, _outputs, new_trans)

    graph.cleanup().toposort()
    return graph


@contextagnostic
class TransposeMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['t1_out'], op = 'Transpose', name = 't1')
        output = graph.layer(inputs = output, outputs = ['t2_out'], op = 'Transpose', name = 't2')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_TRANSPOSES_PASS"
        super().__init__(graph, _merge_transposes_fun, name)


def _split_transposes_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    t1 = matched_nodes[0]

    if len(t1.outputs[0].outputs) <= 1:
        return graph

    perm = t1.attrs['perm']
    input_var = t1.inputs[0]
    input_node = t1.inputs[0].inputs[0]

    original_node = t1.outputs[0]

    post_split_output = gs.Variable(name = f"{t1.outputs[0].name}_split",
                                    dtype = np.float32,
                                    shape = t1.inputs[0].shape)
    input_node.outputs = [post_split_output]

    for node in original_node.outputs.copy():
        node_name = f"{t1.name}_{node.name}_transpose_in"
        var_name = f"{t1.name}_{node.name}_transpose_in_var"
        new_output = gs.Variable(name = var_name, dtype = np.float32, shape = t1.outputs[0].shape)

        transpose_node = gs.Node(name = node_name,
                                 op = "Transpose",
                                 inputs = [post_split_output],
                                 outputs = [new_output],
                                 attrs = {'perm': perm})

        graph.nodes.append(transpose_node)

        new_node_inputs = []
        for _input in node.inputs:
            if _input != original_node:
                new_node_inputs.append(_input)
            else:
                new_node_inputs.append(new_output)

        node.inputs = new_node_inputs

    t1.outputs = []
    t1.inputs = []

    graph.cleanup().toposort()
    return graph


@contextagnostic
class TransposeSplitPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['t1_out'], op = 'Transpose', name = 't1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_SPLIT_TRANSPOSES_PASS"
        super().__init__(graph, _split_transposes_fun, name)


def _const_perm_opt_transposes_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    t1 = matched_nodes[0]

    perm = t1.attrs['perm']
    if all([idx == val for idx, val in enumerate(perm)]):
        graph.delete_node(t1)

    return graph


@contextagnostic
class TransposeNoPermOptPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['t1_out'], op = 'Transpose', name = 't1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_CONST_PERM_OPT_TRANSPOSES_PASS"
        super().__init__(graph, _const_perm_opt_transposes_fun, name)


def _const_opt_transposes_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    t1 = matched_nodes[0]

    if isinstance(t1.inputs[0], gs.Constant):
        t1.inputs[0].values = np.transpose(t1.inputs[0].values, t1.attrs['perm'])
        graph.delete_node(t1)

    return graph


@contextagnostic
class TransposeConstOptPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['t1_out'], op = 'Transpose', name = 't1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_CONST_OPT_TRANSPOSES_PASS"
        super().__init__(graph, _const_opt_transposes_fun, name)


def _const_opt_reshape_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    reshape = matched_nodes[0]

    if isinstance(reshape.inputs[0], gs.Constant):
        reshape.inputs[0].values = reshape.inputs[0].values.reshape(reshape.inputs[1].values)
        graph.delete_node(reshape)

    return graph


@contextagnostic
class ReshapeConstOptPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['out'], op = 'Reshape', name = 'reshape')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_CONST_OPT_RESHAPE_PASS"
        super().__init__(graph, _const_opt_reshape_fun, name)


def _merge_reshape_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    reshape1 = matched_nodes[0]
    reshape2 = matched_nodes[1]

    graph.delete_node(reshape1)

    graph.cleanup()

    return graph


@contextagnostic
class ReshapeMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['out1'], op = 'Reshape', name = 'reshape1')
        output = graph.layer(inputs = output, outputs = ['out2'], op = 'Reshape', name = 'reshape2')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_RESHAPE_PASS"
        super().__init__(graph, _merge_reshape_fun, name)


def _split_rqs_fun(graph: gs.Graph, match: Match, name: str, split_set: list[str]):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    t1 = matched_nodes[0]

    if len(t1.outputs[0].outputs) <= 1:
        return graph

    output_op_names = [node.op for node in t1.outputs[0].outputs]

    if not any([name in split_set for name in output_op_names]):
        return graph

    input_vars = t1.inputs
    input_node = t1.inputs[0]

    original_node = t1.outputs[0]

    user_nodes = t1.outputs[0].outputs

    post_split_inputs = []
    for idx, var in enumerate(input_vars):
        if isinstance(var, gs.Variable):
            post_split_input = var
        else:
            post_split_input = gs.Constant(name = f"{t1.name}_split_{idx}", values = var.values.copy().reshape(-1,))
        post_split_inputs.append(post_split_input)

    for idx, node in enumerate(original_node.outputs.copy()):

        node_name = node.name + f"_rqs"
        var_name = node.name + f"_rqs_var"
        new_output = gs.Variable(name = var_name, dtype = np.float32, shape = t1.outputs[0].shape)

        rqs_node = gs.Node(name = node_name,
                           op = "RequantShift",
                           inputs = post_split_inputs,
                           outputs = [new_output],
                           attrs = t1.attrs)

        graph.nodes.append(rqs_node)

        new_node_inputs = []
        for _input in node.inputs:
            if _input != original_node:
                new_node_inputs.append(_input)
            else:
                new_node_inputs.append(new_output)

        node.inputs = new_node_inputs

    t1.outputs = []
    t1.inputs = []

    graph.cleanup().toposort()

    return graph


@contextagnostic
class RQSSplitPass(ReplaceSequentialPatternPass):

    split_set = ["Add", "Concat"]

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['t1_out'], op = 'RequantShift', name = 't1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_SPLIT_RequantShift_PASS"
        super().__init__(graph, partial(_split_rqs_fun, split_set = self.split_set), name)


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
class AddRequantMergePass(ReplaceSequentialPatternPass):
    pass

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


def merge_gemm_rq_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    gemm = matched_nodes[0]
    rqs = matched_nodes[1]

    # WIESEP: Per element quantization is not supported for RQGemm
    if len(rqs.inputs[2].shape) > 0 and rqs.inputs[2].shape[-1] != 1:
        return graph

    # WIESEP: Per column quantization is not supported for RQGemm
    if len(rqs.inputs[2].shape) > 2 and rqs.inputs[2].shape[-3] != 1:
        return graph

    _inputs = list(gemm.inputs) + list(rqs.inputs[2:]) + list(rqs.inputs[1:2])
    _outputs = rqs.outputs

    attrs = {**gemm.attrs, **rqs.attrs}
    rqs_gemm = gs.Node(op = 'RQGemm', name = name, attrs = attrs)
    graph.replace_insert_node(_inputs, _outputs, rqs_gemm)

    return graph


@contextagnostic
class GEMMRequantMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        passes = []
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['matmul_out'], op = 'Gemm', name = 'gemm')
        output = graph.layer(inputs = output, outputs = ['rqs'], op = 'RequantShift', name = 'rqs')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = f"_MERGE_GEMM_RQ_PASS"
        super().__init__(graph, merge_gemm_rq_fun, name)


def _quant_pattern_fun(graph: gs.Graph, match: Match, name: str):
    # Get all nodes in the match
    matched_nodes = [m for k, m in match.nodes_map.items()]

    # The pattern should be: Div -> Add -> Round -> Clip
    # Extract each operation from the matched nodes
    div_node = matched_nodes[0]  # Div operation for scaling
    add_node = matched_nodes[1]  # Add operation for zero_point
    round_node = matched_nodes[2]  # Round operation
    clip_node = matched_nodes[3]  # Clip operation for clamping

    # Get input and output tensors
    input_tensor = div_node.inputs[0]
    output_tensor = clip_node.outputs[0]

    # Extract scale (from the second input of Div node)
    scale_input = div_node.inputs[1]
    scale_value = 1.0 / float(scale_input.values.item()) if hasattr(scale_input, 'values') else 1.0

    # Extract zero_point (from the second input of Add node)
    zero_point_input = add_node.inputs[1]
    zero_point_value = float(zero_point_input.values.item()) if hasattr(zero_point_input, 'values') else 0.0

    # Extract min and max values from Clip node inputs (not attributes)
    # In ONNX opset 13, Clip takes min and max as inputs rather than attributes
    min_input = clip_node.inputs[1] if len(clip_node.inputs) > 1 else None
    max_input = clip_node.inputs[2] if len(clip_node.inputs) > 2 else None

    min_value = float(min_input.values.item()) if (min_input is not None and hasattr(min_input, 'values')) else None
    max_value = float(max_input.values.item()) if (max_input is not None and hasattr(max_input, 'values')) else None

    # Safely determine bit_width and signed from min/max with null checks
    if min_value is not None and max_value is not None:
        if min_value < 0:
            signed = True
            bit_width = int(np.log2(max_value - min_value + 1))
        else:
            signed = False
            bit_width = int(np.log2(max_value + 1))
    else:
        # Default values if min or max is None
        # You might want to extract these from the model parameters instead
        signed = True
        bit_width = 8

    # Create a new Quant node with all attributes
    quant_attrs = {
        'scale': np.array([scale_value], dtype = np.float32),
        'zero_point': np.array([zero_point_value], dtype = np.float32),
        'bit_width': np.array([bit_width], dtype = np.int32),
        'signed': np.array([1 if signed else 0], dtype = np.int32),
    }

    # Only add min/max if they're not None
    if min_value is not None:
        quant_attrs['min_val'] = np.array([min_value], dtype = np.int32)
    if max_value is not None:
        quant_attrs['max_val'] = np.array([max_value], dtype = np.int32)

    # Create the new Quant node
    quant_node = gs.Node(op = 'Quant',
                         name = name + '_Quant',
                         inputs = [input_tensor],
                         outputs = [output_tensor],
                         attrs = quant_attrs)

    # Add the new node to the graph
    graph.nodes.append(quant_node)

    # Remove the old nodes
    for node in matched_nodes:
        node.inputs.clear()
        node.outputs.clear()
        graph.nodes.remove(node)

    return graph


@contextagnostic
class QuantPatternPass(ReplaceSequentialPatternPass):

    def __init__(self):
        # Define the pattern to match: Div -> Add -> Round -> Clip
        graph = gs.Graph()
        input_var = gs.Variable(name = 'input_0')
        scale_var = gs.Variable(name = 'scale')
        zero_point_var = gs.Variable(name = 'zero_point')

        # Create the pattern
        div_out = graph.layer(inputs = [input_var], outputs = ['div_out'], op = 'Div', name = 'div')
        add_out = graph.layer(inputs = div_out, outputs = ['add_out'], op = 'Add', name = 'add')
        round_out = graph.layer(inputs = add_out, outputs = ['round_out'], op = 'Round', name = 'round')
        clip_out = graph.layer(inputs = round_out, outputs = ['clip_out'], op = 'Clip', name = 'clip')

        graph.outputs.append(clip_out)
        graph.inputs.append(input_var)

        name = "_QUANT_PATTERN_PASS"
        super().__init__(graph, _quant_pattern_fun, name)


def _recognize_dequant_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]

    sub_node = matched_nodes[0]
    mul_node = matched_nodes[1]

    zero_point = float(sub_node.inputs[1].values.item())

    mul_input_idx = 0 if mul_node.inputs[0] == sub_node.outputs[0] else 1

    const_input_idx = 1 - mul_input_idx

    scale = float(mul_node.inputs[const_input_idx].values.item())

    bit_width = 8
    if hasattr(sub_node.inputs[0], 'dtype'):
        input_dtype = sub_node.inputs[0].dtype
        if input_dtype == np.int8:
            bit_width = 8
        elif input_dtype == np.int16:
            bit_width = 16
        elif input_dtype == np.int32:
            bit_width = 32

    dequant_attrs = {'scale': scale, 'zero_point': zero_point, 'bit_width': bit_width, 'signed': True}

    _inputs = [sub_node.inputs[0]]
    _outputs = mul_node.outputs

    dequant_node = gs.Node(op = 'Dequant', name = name, attrs = dequant_attrs)
    graph.replace_insert_node(_inputs, _outputs, dequant_node)

    return graph


@contextagnostic
class DequantPatternPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')

        sub_output = graph.layer(inputs = [_input], outputs = ['sub_out'], op = 'Sub', name = 'sub')
        mul_output = graph.layer(inputs = sub_output, outputs = ['mul_out'], op = 'Mul', name = 'mul')

        graph.outputs.append(mul_output)
        graph.inputs.append(_input)

        name = "_RECOGNIZE_DEQUANT_PASS"
        super().__init__(graph, _recognize_dequant_fun, name)
