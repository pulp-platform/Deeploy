# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from functools import partial
from typing import TypeVar

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.passes import Match, NonBranchingMatcher, ReplaceSequentialPatternPass, SequentialPass, contextagnostic


def single_node_pattern(op: str) -> gs.Graph:
    tensor_in = gs.Variable("input")
    tensor_out = gs.Variable("output")
    node = gs.Node(op = op, name = "node", inputs = [tensor_in], outputs = [tensor_out])
    graph = gs.Graph([node], inputs = [tensor_in], outputs = [tensor_out])
    return graph


def is_depthwise(node: gs.Node) -> bool:
    if node.op not in ["Conv", "RequantizedConv"]:
        return False

    channels_first = node.attrs.get("channels_first", True)
    spatial_dims = len(node.inputs[1].shape) - 2
    shape_in = node.inputs[0].shape
    ch_in = shape_in[-spatial_dims - 1] if channels_first else shape_in[-1]
    return ch_in != 1 and node.attrs.get("group", 1) == ch_in


def create_reshape(tensor_in: gs.Tensor,
                   name: str,
                   new_shape: Sequence[int | str],
                   tensor_out: gs.Tensor | None = None) -> tuple[gs.Node, gs.Tensor]:
    new_shape_const = gs.Constant(name = name + tensor_in.name + "_NewShape", values = np.array(new_shape))

    if tensor_out is None:
        tensor_out = gs.Variable(name = name + tensor_in.name + "_Reshaped", dtype = np.float32, shape = new_shape)
    else:
        assert new_shape == tensor_out.shape

    reshape_node = gs.Node(name = name + tensor_in.name + "_Reshape",
                           op = "Reshape",
                           inputs = [tensor_in, new_shape_const],
                           outputs = [tensor_out])

    return reshape_node, tensor_out


# Permute (0,1,2,3,...,N-2,N-1) -> (0,1,2,3,...,N-1,N-2)
def swap_last_two_dims_permutation(n: int) -> list[int]:
    assert n >= 2, "N needs to be larger than 2"
    return [*range(n - 2), n - 1, n - 2]


# Permute channels first <-> channels last:
#   (*<batch dims>, ch, *<spatial dims>) <-> (*<batch dims>, *<spatial dims>, ch)
def transform_layout_permutation(dims: int, spatial_dims: int, target_channels_first: bool) -> list[int]:
    batch_dims = dims - spatial_dims - 1
    if target_channels_first:
        ch = dims - 1
        non_batch_perm = [ch, *range(batch_dims, ch)]
    else:
        ch = batch_dims
        non_batch_perm = [*range(ch + 1, dims), ch]
    return list(range(batch_dims)) + non_batch_perm


# Calculate permutation q = p^(-1) s.t. q(p(i)) = i
def invert_permutation(permutation: Sequence[int]) -> list[int]:
    return [permutation.index(i) for i in range(len(permutation))]


T = TypeVar('T')


def permute(_list: Sequence[T], permutation: Sequence[int]) -> list[T]:
    assert len(_list) == len(permutation), "Permuted list and permutation must have equal length!"
    return [_list[i] for i in permutation]


def prepend_transpose(tensor: gs.Variable, prev_node: gs.Node, perm: list[int]) -> gs.Node:
    prev_node_tensor_idx = prev_node.outputs.index(tensor)
    pre_transpose_tensor = gs.Variable(f"{prev_node.name}_{tensor.name}_pre_transposed", tensor.dtype,
                                       permute(tensor.shape, invert_permutation(perm)))
    transpose_node = gs.Node(op = "Transpose",
                             name = f"{prev_node.name}_{tensor.name}_pre_transpose",
                             attrs = {"perm": perm},
                             inputs = [pre_transpose_tensor],
                             outputs = [tensor])
    prev_node.outputs[prev_node_tensor_idx] = pre_transpose_tensor
    return transpose_node


def append_transpose(tensor: gs.Variable, next_node: gs.Node, perm: list[int]) -> gs.Node:
    next_node_tensor_idx = next_node.inputs.index(tensor)
    transposed_tensor = gs.Variable(f"{next_node.name}_{tensor.name}_transposed", tensor.dtype,
                                    permute(tensor.shape, perm))
    transpose_node = gs.Node(op = "Transpose",
                             name = f"{next_node.name}_{tensor.name}_transpose",
                             attrs = {"perm": perm},
                             inputs = [tensor],
                             outputs = [transposed_tensor])
    next_node.inputs[next_node_tensor_idx] = transposed_tensor
    return transpose_node


def transform_layout_const(const: gs.Constant, spatial_dims: int, target_channels_first: bool) -> None:
    assert isinstance(const, gs.Constant)
    if len(const.shape) < 2:
        return
    perm = transform_layout_permutation(len(const.shape), spatial_dims, target_channels_first)
    const.values = const.values.transpose(perm)


def _transform_layout_dw_weight_const(const: gs.Constant, target_channels_first: bool) -> None:
    assert not target_channels_first, "Target layout should be channels_last!"
    assert isinstance(const, gs.Constant)
    dims = len(const.shape)
    perm = [*range(1, dims), 0]
    const.values = const.values.transpose(perm)


def _transpose_mat_mul_inputs_fun(graph: gs.Graph, match: Match, name: str):
    node = next(iter((match.nodes_map.values())))

    node.attrs['transA'] = node.attrs.get('transA', 0)
    node.attrs['transB'] = node.attrs.get('transB', 0)
    node.attrs['alpha'] = node.attrs.get('alpha', 1.0)
    node.attrs['beta'] = node.attrs.get('beta', 1.0)

    # Prepend transpose on A if it's transposed
    if node.attrs['transA'] == 1:
        tensor_a = node.inputs[0]
        perm = swap_last_two_dims_permutation(len(tensor_a.shape))
        graph.nodes.append(append_transpose(tensor_a, node, perm))
        node.attrs['transA'] = False

    # Prepend transpose on B if it's not transposed
    if node.attrs['transB'] == 0:
        tensor_b = node.inputs[1]
        perm = swap_last_two_dims_permutation(len(tensor_b.shape))
        graph.nodes.append(append_transpose(tensor_b, node, perm))
        node.attrs['transB'] = True

    return graph


# SCHEREMO:
# Implements generation of tranpose nodes such that each GEMM/MatMul node implements attributes transA = 0 transB = 1
@contextagnostic
class TransposeMatmulInputsPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = single_node_pattern("RequantizedGemm")
        name = "_TRANSPOSE_MATMUL_INPUTS_PASS"
        super().__init__(graph, _transpose_mat_mul_inputs_fun, name)


def nchw_to_nhwc_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool = True):
    node = next(iter((match.nodes_map.values())))

    channels_first = node.attrs.get("channels_first", True)
    if (channels_first != default_channels_first):
        tensor_in = node.inputs[0]
        tensor_out = node.outputs[0]

        if node.op in ["RequantizedConv", "Conv"]:
            spatial_dims = len(node.inputs[1].shape) - 2
        elif node.op == "MaxPool":
            spatial_dims = len(node.attrs["kernel_shape"])
        elif node.op == "Pad":
            spatial_dims = 2  # Hack based on current status
        else:
            raise ValueError(f"Cannot determine spatialDims for node {node.name} with operator {node.op}")

        permute_in = transform_layout_permutation(len(tensor_in.shape), spatial_dims, default_channels_first)
        graph.nodes.append(append_transpose(tensor_in, node, permute_in))

        permute_out = transform_layout_permutation(len(tensor_out.shape), spatial_dims, channels_first)
        graph.nodes.append(prepend_transpose(tensor_out, node, permute_out))

        if node.op in ["Conv", "RequantizedConv"]:
            # In the case of Conv: [weights, opt. bias], RequantizedConv: [weights, mul, add, opt. shift]
            for tensor in node.inputs[1:]:
                transform_layout_const(tensor, spatial_dims, default_channels_first)

        node.attrs["channels_first"] = default_channels_first

    return graph


@contextagnostic
class NCHWtoNHWCMaxPoolPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = single_node_pattern(op = "MaxPool")
        name = "_NCHW_TO_NHWC_MAXPOOL_PASS"
        super().__init__(graph, partial(nchw_to_nhwc_fun, default_channels_first = default_channels_first), name)


@contextagnostic
class NCHWtoNHWCConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = single_node_pattern(op = "Conv|RequantizedConv")
        name = "_NCHW_TO_NHWC_CONV_PASS"
        super().__init__(graph, partial(nchw_to_nhwc_fun, default_channels_first = default_channels_first), name,
                         NonBranchingMatcher(regex_op = True))


@contextagnostic
class NCHWtoNHWCPadPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = single_node_pattern(op = "Pad")
        name = "_NCHW_TO_NHWC_PAD_PASS"
        super().__init__(graph, partial(nchw_to_nhwc_fun, default_channels_first = default_channels_first), name)


def nchw_to_nhwc_dw_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool) -> gs.Graph:
    node = next(iter((match.nodes_map.values())))

    if not is_depthwise(node):
        return graph

    channels_first = node.attrs.get("channels_first", True)
    if (channels_first != default_channels_first):
        tensor_in = node.inputs[0]
        tensor_out = node.outputs[0]

        spatial_dims = len(node.inputs[1].shape) - 2

        permute_in = transform_layout_permutation(len(tensor_in.shape), spatial_dims, default_channels_first)
        permute_out = transform_layout_permutation(len(tensor_out.shape), spatial_dims, channels_first)

        graph.nodes.append(append_transpose(tensor_in, node, permute_in))
        graph.nodes.append(prepend_transpose(tensor_out, node, permute_out))

        _transform_layout_dw_weight_const(node.inputs[1], default_channels_first)  # weights

        if len(node.inputs) > 2:
            # In the case of Conv: [opt. bias], RequantizedConv: [mul, add, opt. shift]
            for tensor in node.inputs[2:]:
                transform_layout_const(tensor, spatial_dims, default_channels_first)  # bias

        node.attrs["channels_first"] = default_channels_first

    return graph


@contextagnostic
class NCHWtoNHWCDwConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = single_node_pattern(op = "Conv|RequantizedConv")
        name = "_NCHW_TO_NHWC_DW_CONV_PASS"
        super().__init__(graph, partial(nchw_to_nhwc_dw_fun, default_channels_first = default_channels_first), name,
                         NonBranchingMatcher(regex_op = True))


@contextagnostic
class NCHWtoNHWCPass(SequentialPass):

    def __init__(self, default_channels_first: bool = True):
        passes = [
            NCHWtoNHWCPadPass(default_channels_first),
            NCHWtoNHWCMaxPoolPass(default_channels_first),
            NCHWtoNHWCDwConvPass(default_channels_first),
            NCHWtoNHWCConvPass(default_channels_first),
        ]
        super().__init__(*passes)


def _remove_global_output_reshape_fun(graph: gs.Graph, match: Match, name: str):
    node = next(iter((match.nodes_map.values())))

    is_global_output = len(node.outputs[0].outputs) == 0
    if is_global_output:
        graph.delete_node(node)

    return graph


@contextagnostic
class RemoveGlobalOutputReshapePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = single_node_pattern("Reshape")
        super().__init__(graph, _remove_global_output_reshape_fun, "_REMOVE_GLOBAL_OUTPUT_RESHAPE_PASS")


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
