# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from collections.abc import Sequence

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.passes import Match, ReplaceSequentialPatternPass, contextagnostic
from deeploy.reference.passes.layout import append_transpose, create_reshape, single_node_pattern, \
    swap_last_two_dims_permutation


def _append_expand_dims(tensor: gs.Tensor, name: str, axis: int | Sequence[int]) -> tuple[gs.Node, gs.Tensor]:
    if isinstance(axis, int):
        axes = [axis]
    elif isinstance(axis, tuple):
        axes = list(axis)
    elif isinstance(axis, list):
        axes = axis
    else:
        assert False, f"axis should be of type int or tuple. Got {type(axis)}"

    axes = [(len(tensor.shape) + len(axes) + axis if axis < 0 else axis) for axis in axes]
    assert all(axis >= 0 for axis in axes)

    assert isinstance(tensor.shape, Sequence) and len(tensor.shape) > 0 and isinstance(tensor.shape[0], int)
    assert all(axis < len(tensor.shape) + len(axes) for axis in axes), f"axis out of bounds. axis: {axes}"

    new_shape = np.zeros(shape = (len(tensor.shape) + len(axes),), dtype = np.int_)
    for axis in axes:
        new_shape[axis] = 1
    new_shape[new_shape == 0] = tensor.shape

    return create_reshape(tensor, name, new_shape.tolist())


def _prepend_squeeze_dims(tensor: gs.Tensor, name: str, axis: int | Sequence[int]) -> tuple[gs.Node, gs.Tensor]:
    if isinstance(axis, int):
        axes = [axis]
    elif isinstance(axis, tuple):
        axes = list(axis)
    elif isinstance(axis, list):
        axes = axis
    else:
        assert False, f"axis should be of type int or tuple. Got {type(axis)}"

    axes = [(len(tensor.shape) + axis if axis < 0 else axis) for axis in axes]
    assert all(axis >= 0 for axis in axes)

    assert isinstance(tensor.shape, Sequence) and len(tensor.shape) > 0 and isinstance(tensor.shape[0], int)
    assert all(axis < len(tensor.shape) + len(axes) for axis in axes), f"axis out of bounds. axis: {axes}"

    old_shape = np.zeros(shape = (len(tensor.shape) + len(axes),), dtype = np.int_)
    for axis in axes:
        old_shape[axis] = 1
    old_shape[old_shape == 0] = tensor.shape

    input_tensor = gs.Variable(name = name + tensor.name + "_Expanded", dtype = np.float32, shape = old_shape.tolist())

    reshape_node, _ = create_reshape(input_tensor, name, tensor.shape, tensor)

    return reshape_node, input_tensor


def _requantized_gemm_to_pw_fun(graph: gs.Graph, match: Match, name: str):
    node = next(iter((match.nodes_map.values())))

    matrix_a: gs.Variable = node.inputs[0]
    matrix_b: gs.Constant = node.inputs[1]
    matrix_y: gs.Variable = node.outputs[0]

    # Check matrixB is a constant, otherwise don't transform
    if not isinstance(matrix_b, gs.Constant):
        return graph

    assert len(matrix_a.shape) in (2, 3), f"Unsupported GEMM's input matrix A with shape {matrix_a.shape}"
    assert len(matrix_y.shape) in (2, 3), f"Unsupported GEMM's output matrix with shape {matrix_y.shape}"

    # The pointwise conv this node is about to be lowered into only supports
    # per-tensor or per-output-channel requantization via its RQS unit. If
    # mul/add don't fit that (e.g. per-row requantization, where M becomes a
    # spatial dimension of the convolution rather than a channel), bail out
    # here and leave the RequantizedGemm for another lowering pass to handle.
    add, mul = node.inputs[2], node.inputs[3]
    out_channels = matrix_y.shape[-1]
    if int(np.prod(mul.shape)) not in (1, out_channels) or int(np.prod(add.shape)) not in (1, out_channels):
        return graph

    # Pointwise with HWC layout (channels_first == False)

    # Defaults
    node.attrs['transA'] = node.attrs.get('transA', 0)
    node.attrs['transB'] = node.attrs.get('transB', 0)
    node.attrs['alpha'] = node.attrs.get('alpha', 1.0)
    node.attrs['beta'] = node.attrs.get('beta', 1.0)

    # If transA is set then the matrix is of shape [B x K x M] and it needs to
    # be transposed, otherwise its shape is  [B x M x K]
    if node.attrs['transA'] == 1:
        perm = swap_last_two_dims_permutation(len(matrix_a.shape))
        graph.nodes.append(append_transpose(matrix_a, node, perm))
        matrix_a = node.inputs[0]

    # If transB is set then the matrix is of shape [N x K] and it doesn't need
    # to be transposed, otherwise its shape is [K x N] and it has to be transposed
    if node.attrs['transB'] == 0:
        perm = swap_last_two_dims_permutation(len(matrix_b.shape))
        matrix_b.values = matrix_b.values.transpose(perm)

    # Align dimensions for convolution
    expand_axis = []
    # Align the batch dimension
    if len(matrix_a.shape) == 2:
        expand_axis.append(0)
    # Expand the height dimension
    expand_axis.append(1)
    # pwIn, shape [B x 1 x M x K]
    matrix_a_expand_dims_node, pw_in = _append_expand_dims(matrix_a, name, axis = expand_axis)
    graph.nodes.append(matrix_a_expand_dims_node)

    # pwWeight, shape [N x 1 x 1 x K]
    matrix_b_expand_dims_node, pw_weight = _append_expand_dims(matrix_b, name, axis = (1, 2))
    graph.nodes.append(matrix_b_expand_dims_node)

    if len(matrix_y.shape) == 2:
        # matrixY, shape [M x N]
        squeeze_dims = (0, 1)
    else:
        # matrixY, shape [B x M x N]
        squeeze_dims = (1,)
    # pwOut, shape [B x 1 x M x N]
    matrix_y_squeeze_dims_node, pw_out = _prepend_squeeze_dims(matrix_y, name, squeeze_dims)
    graph.nodes.append(matrix_y_squeeze_dims_node)

    n_levels = node.attrs['n_levels_out'] if 'n_levels_out' in node.attrs else node.attrs['n_levels']
    pw_attrs = {
        'channels_first': False,
        'dilations': [1, 1],
        'group': 1,
        'kernel_shape': [1, 1],
        'pads': [0, 0, 0, 0],
        'strides': [1, 1],
        'div': node.attrs['div'],
        'n_levels_out': n_levels,
        'shift': node.attrs['shift'],
        'signed': node.attrs['signed'],
    }

    _inputs = [pw_in, pw_weight, mul, add]

    pw = gs.Node(op = 'RequantizedConv',
                 name = name + "_RequantizedPwConv",
                 inputs = _inputs,
                 outputs = [pw_out],
                 attrs = pw_attrs)
    graph.nodes.append(pw)

    node.inputs.clear()
    node.outputs.clear()
    graph.nodes.remove(node)

    return graph


@contextagnostic
class RequantizedGemmToPwPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = single_node_pattern("RequantizedGemm")
        super().__init__(graph, _requantized_gemm_to_pw_fun, "_REQUANTIZED_GEMM_TO_PW_PASS")


def _remove_empty_conv_bias_fun(graph: gs.Graph, match: Match, name: str):
    node = next(iter((match.nodes_map.values())))

    # Check if the node has an all-zero bias and remove it
    if len(node.inputs) == 3:
        bias = node.inputs[2]
        if isinstance(bias, gs.Constant) and np.all(bias.values == 0):
            del node.inputs[2]

    return graph


@contextagnostic
class RemoveEmptyConvBiasPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = single_node_pattern("Conv")
        name = "_REMOVE_EMPTY_CONV_BIAS_PASS"
        super().__init__(graph, _remove_empty_conv_bias_fun, name)


def _remove_only_singleton_reduce_mean(graph: gs.Graph, match: Match, name: str):
    node = next(iter((match.nodes_map.values())))

    # Keep node if only one in the graph
    if len(graph.nodes) == 1:
        return graph

    # Delete node if only reduction over singleton dimensions
    if 'axis' in node.attrs:
        axis = node.attrs['axis']
    else:
        axis = node.inputs[1].values

    # Check if shape information is available
    if node.inputs[0].shape is not None and all(node.inputs[0].shape[ax] == 1 for ax in axis):
        graph.delete_node(node)

    return graph


@contextagnostic
class RemoveOnlySingletonReduceMeanPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = single_node_pattern("ReduceMean")
        name = "_REMOVE_ONLY_SINGLETON_REDUCE_MEAN_PASS"
        super().__init__(graph, _remove_only_singleton_reduce_mean, name)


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
