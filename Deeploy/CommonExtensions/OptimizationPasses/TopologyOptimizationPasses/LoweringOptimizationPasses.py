# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from functools import partial
from typing import TypeVar

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import Match, NonBranchingMatcher
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, SequentialPass, \
    contextagnostic
from Deeploy.TilingExtension.TilingCodegen import HyperRectangle


def _single_node_pattern(op: str) -> gs.Graph:
    tensor_in = gs.Variable("input")
    tensor_out = gs.Variable("output")
    node = gs.Node(op = op, name = "node", inputs = [tensor_in], outputs = [tensor_out])
    graph = gs.Graph([node], inputs = [tensor_in], outputs = [tensor_out])
    return graph


def _is_depthwise(node: gs.Node) -> bool:
    if node.op not in ["Conv", "RequantizedConv"]:
        return False

    channels_first = node.attrs.get("channels_first", True)
    spatial_dims = len(node.inputs[1].shape) - 2
    shape_in = node.inputs[0].shape
    ch_in = shape_in[-spatial_dims - 1] if channels_first else shape_in[-1]
    return ch_in != 1 and node.attrs.get("group", 1) == ch_in


def _create_reshape(tensor_in: gs.Tensor,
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

    return _create_reshape(tensor, name, new_shape.tolist())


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

    reshape_node, _ = _create_reshape(input_tensor, name, tensor.shape, tensor)

    return reshape_node, input_tensor


# Permute (0,1,2,3,...,N-2,N-1) -> (0,1,2,3,...,N-1,N-2)
def _swap_last_two_dims_permutation(n: int) -> list[int]:
    assert n >= 2, "N needs to be larger than 2"
    return [*range(n - 2), n - 1, n - 2]


# Permute channels first <-> channels last:
#   (*<batch dims>, ch, *<spatial dims>) <-> (*<batch dims>, *<spatial dims>, ch)
def _transform_layout_permutation(dims: int, spatial_dims: int, target_channels_first: bool) -> list[int]:
    batch_dims = dims - spatial_dims - 1
    if target_channels_first:
        ch = dims - 1
        non_batch_perm = [ch, *range(batch_dims, ch)]
    else:
        ch = batch_dims
        non_batch_perm = [*range(ch + 1, dims), ch]
    return list(range(batch_dims)) + non_batch_perm


# Calculate permutation q = p^(-1) s.t. q(p(i)) = i
def _invert_permutation(permutation: Sequence[int]) -> list[int]:
    return [permutation.index(i) for i in range(len(permutation))]


T = TypeVar('T')


def _permute(_list: Sequence[T], permutation: Sequence[int]) -> list[T]:
    assert len(_list) == len(permutation), "Permuted list and permutation must have equal length!"
    return [_list[i] for i in permutation]


def _permute_hyper_rectangle(rect: HyperRectangle, permutation: list[int]) -> HyperRectangle:
    assert len(rect.dims) == len(permutation), "Permutation list and HyperRectangle must have equal dimensionality!"
    return HyperRectangle(tuple(_permute(rect.offset, permutation)), tuple(_permute(rect.dims, permutation)))


def _prepend_transpose(tensor: gs.Variable, prev_node: gs.Node, perm: list[int]) -> gs.Node:
    prev_node_tensor_idx = prev_node.outputs.index(tensor)
    pre_transpose_tensor = gs.Variable(f"{prev_node.name}_{tensor.name}_pre_transposed", tensor.dtype,
                                       _permute(tensor.shape, _invert_permutation(perm)))
    transpose_node = gs.Node(op = "Transpose",
                             name = f"{prev_node.name}_{tensor.name}_pre_transpose",
                             attrs = {"perm": perm},
                             inputs = [pre_transpose_tensor],
                             outputs = [tensor])
    prev_node.outputs[prev_node_tensor_idx] = pre_transpose_tensor
    return transpose_node


def _append_transpose(tensor: gs.Variable, next_node: gs.Node, perm: list[int]) -> gs.Node:
    next_node_tensor_idx = next_node.inputs.index(tensor)
    transposed_tensor = gs.Variable(f"{next_node.name}_{tensor.name}_transposed", tensor.dtype,
                                    _permute(tensor.shape, perm))
    transpose_node = gs.Node(op = "Transpose",
                             name = f"{next_node.name}_{tensor.name}_transpose",
                             attrs = {"perm": perm},
                             inputs = [tensor],
                             outputs = [transposed_tensor])
    next_node.inputs[next_node_tensor_idx] = transposed_tensor
    return transpose_node


def _transform_layout_const(const: gs.Constant, spatial_dims: int, target_channels_first: bool) -> None:
    assert isinstance(const, gs.Constant)
    if len(const.shape) < 2:
        return
    perm = _transform_layout_permutation(len(const.shape), spatial_dims, target_channels_first)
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
        perm = _swap_last_two_dims_permutation(len(tensor_a.shape))
        graph.nodes.append(_append_transpose(tensor_a, node, perm))
        node.attrs['transA'] = False

    # Prepend transpose on B if it's not transposed
    if node.attrs['transB'] == 0:
        tensor_b = node.inputs[1]
        perm = _swap_last_two_dims_permutation(len(tensor_b.shape))
        graph.nodes.append(_append_transpose(tensor_b, node, perm))
        node.attrs['transB'] = True

    return graph


# SCHEREMO:
# Implements generation of tranpose nodes such that each GEMM/MatMul node implements attributes transA = 0 transB = 1
@contextagnostic
class TransposeMatmulInputsPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = _single_node_pattern("RequantizedGemm")
        name = "_TRANSPOSE_MATMUL_INPUTS_PASS"
        super().__init__(graph, _transpose_mat_mul_inputs_fun, name)


def _nchw_to_nhwc_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool = True):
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

        permute_in = _transform_layout_permutation(len(tensor_in.shape), spatial_dims, default_channels_first)
        graph.nodes.append(_append_transpose(tensor_in, node, permute_in))

        permute_out = _transform_layout_permutation(len(tensor_out.shape), spatial_dims, channels_first)
        graph.nodes.append(_prepend_transpose(tensor_out, node, permute_out))

        if node.op in ["Conv", "RequantizedConv"]:
            # In the case of Conv: [weights, opt. bias], RequantizedConv: [weights, mul, add, opt. shift]
            for tensor in node.inputs[1:]:
                _transform_layout_const(tensor, spatial_dims, default_channels_first)

        node.attrs["channels_first"] = default_channels_first

    return graph


@contextagnostic
class NCHWtoNHWCMaxPoolPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = _single_node_pattern(op = "MaxPool")
        name = "_NCHW_TO_NHWC_MAXPOOL_PASS"
        super().__init__(graph, partial(_nchw_to_nhwc_fun, default_channels_first = default_channels_first), name)


@contextagnostic
class NCHWtoNHWCConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = _single_node_pattern(op = "Conv|RequantizedConv")
        name = "_NCHW_TO_NHWC_CONV_PASS"
        super().__init__(graph, partial(_nchw_to_nhwc_fun, default_channels_first = default_channels_first), name,
                         NonBranchingMatcher(regex_op = True))


@contextagnostic
class NCHWtoNHWCPadPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = _single_node_pattern(op = "Pad")
        name = "_NCHW_TO_NHWC_PAD_PASS"
        super().__init__(graph, partial(_nchw_to_nhwc_fun, default_channels_first = default_channels_first), name)


def _ncwh_to_nhwc_dw_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool) -> gs.Graph:
    node = next(iter((match.nodes_map.values())))

    if not _is_depthwise(node):
        return graph

    channels_first = node.attrs.get("channels_first", True)
    if (channels_first != default_channels_first):
        tensor_in = node.inputs[0]
        tensor_out = node.outputs[0]

        spatial_dims = len(node.inputs[1].shape) - 2

        permute_in = _transform_layout_permutation(len(tensor_in.shape), spatial_dims, default_channels_first)
        permute_out = _transform_layout_permutation(len(tensor_out.shape), spatial_dims, channels_first)

        graph.nodes.append(_append_transpose(tensor_in, node, permute_in))
        graph.nodes.append(_prepend_transpose(tensor_out, node, permute_out))

        _transform_layout_dw_weight_const(node.inputs[1], default_channels_first)  # weights

        if len(node.inputs) > 2:
            # In the case of Conv: [opt. bias], RequantizedConv: [mul, add, opt. shift]
            for tensor in node.inputs[2:]:
                _transform_layout_const(tensor, spatial_dims, default_channels_first)  # bias

        node.attrs["channels_first"] = default_channels_first

    return graph


@contextagnostic
class NCHWtoNHWCDwConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = _single_node_pattern(op = "Conv|RequantizedConv")
        name = "_NCHW_TO_NHWC_DW_CONV_PASS"
        super().__init__(graph, partial(_ncwh_to_nhwc_dw_fun, default_channels_first = default_channels_first), name,
                         NonBranchingMatcher(regex_op = True))


def _pulp_nchw_to_nhwc_dw_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool = True):
    node = next(iter((match.nodes_map.values())))

    if not _is_depthwise(node):
        return graph

    channels_first = node.attrs.get("channels_first", True)
    if (channels_first != default_channels_first):
        tensor_out = node.outputs[0]

        spatial_dims = len(node.inputs[1].shape) - 2

        # LMACAN: PULP DW doesn't transpose the input

        permute_out = _transform_layout_permutation(len(tensor_out.shape), spatial_dims, channels_first)
        graph.nodes.append(_prepend_transpose(tensor_out, node, permute_out))

        # RequantizedConv: [weights, mul, add, opt. shift]
        for tensor in node.inputs[1:]:
            _transform_layout_const(tensor, spatial_dims, default_channels_first)

        node.attrs["channels_first"] = default_channels_first

    return graph


def _has_unsigned_input(node: gs.Node) -> bool:
    # The kernel this gate selects takes u8 activations. Types are not resolved
    # yet here, so the producer's `signed` attribute is the only evidence, and an
    # input with no producer -- a graph input, a constant -- has to count as no:
    # committing the layout for a node whose binding then does not exist leaves a
    # graph the parser cannot map at all, since the output transpose is gone.
    # Walk back through the transposes the earlier layout passes inserted: the
    # producer that carries `signed` is the compute node behind them.
    tensor = node.inputs[0]
    for _ in range(4):
        producers = tensor.inputs
        if len(producers) != 1:
            return False
        if producers[0].op != "Transpose":
            break
        tensor = producers[0].inputs[0]
    else:
        return False
    signed = producers[0].attrs.get("signed")
    values = getattr(signed, "values", signed)
    return values is not None and not np.any(values)


def _has_depthwise_consumer(node: gs.Node, channels: int) -> bool:
    # stated without reading a layout: this pass may already have relabelled the
    # consumer while leaving its input channels-first
    consumers = node.outputs[0].outputs
    if len(consumers) != 1 or consumers[0].op not in ["Conv", "RequantizedConv"]:
        return False
    return consumers[0].attrs.get("group", 1) == channels


def _has_unsigned_output(node: gs.Node) -> bool:
    # The two predicates below decide a layout before the types are resolved, and their
    # kernels exist for an unsigned output only. A node left channels-first with no
    # kernel to read it is a parse failure, so an absent attribute has to mean no.
    signed = node.attrs.get("signed")
    values = getattr(signed, "values", signed)
    return values is not None and not np.any(values)


def is_pulp_pointwise(node: gs.Node) -> bool:
    """1x1 / stride 1 / no-pad convolutions the PULP kernel can write channels-first.

    The lowering pass, the parser and the template must agree on this exactly, or
    a node ends up producing one layout and being read as the other.
    """
    if node.op != "RequantizedConv" or node.attrs.get("group", 1) != 1:
        return False
    if not _has_unsigned_output(node):
        return False
    if len(node.inputs) < 2 or not isinstance(node.inputs[1], gs.Constant):
        return False
    if list(node.attrs.get("kernel_shape", [])) != [1, 1]:
        return False
    if list(node.attrs.get("strides", [1, 1])) != [1, 1]:
        return False
    if any(pad != 0 for pad in node.attrs.get("pads", [0, 0, 0, 0])):
        return False
    weight_shape = node.inputs[1].shape
    if len(weight_shape) != 4:
        return False
    # this runs both before and after the layout pass, which rewrites the weight
    # from [Cout, Cin, 1, 1] to [Cout, 1, 1, Cin]
    ch_in = weight_shape[1] if node.attrs.get("channels_first", True) else weight_shape[3]
    if not _has_unsigned_input(node):
        return False
    # the kernel blocks two output channels and four input bytes at a time
    # No condition on the consumer, unlike isPULPStemConv: only this node's output
    # side moves, so a consumer that wants channels-last just gets one transpose
    # back. That is the cheaper half of the trade -- restricting this to depthwise
    # consumers sends MobileNetV1's last pointwise to pulp_nn_pointwise, whose row
    # split degenerates on its 3x3 output, and costs 37k cycles to save 2k.
    return weight_shape[0] % 2 == 0 and ch_in % 4 == 0


def _pulp_nchw_to_nhwc_pw_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool = True):
    node = next(iter((match.nodes_map.values())))

    if not is_pulp_pointwise(node):
        return graph

    channels_first = node.attrs.get("channels_first", True)
    if (channels_first != default_channels_first):
        tensor_in = node.inputs[0]
        spatial_dims = len(node.inputs[1].shape) - 2

        permute_in = _transform_layout_permutation(len(tensor_in.shape), spatial_dims, default_channels_first)
        graph.nodes.append(_append_transpose(tensor_in, node, permute_in))

        # the PULP pointwise kernel writes channels-first, so unlike the dense
        # case the output needs no transpose back

        # RequantizedConv: [weights, mul, add, opt. shift]
        for tensor in node.inputs[1:]:
            _transform_layout_const(tensor, spatial_dims, default_channels_first)

        node.attrs["channels_first"] = default_channels_first

    return graph


@contextagnostic
class PULPNCHWtoNHWCPwConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = _single_node_pattern(op = "RequantizedConv")
        name = "_PULP_NCHW_TO_NHWC_PW_CONV_PASS"
        super().__init__(graph, partial(_pulp_nchw_to_nhwc_pw_fun, default_channels_first = default_channels_first),
                         name)


@contextagnostic
class PULPNCHWtoNHWCDwConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = _single_node_pattern(op = "RequantizedConv")
        name = "_PULP_NCHW_TO_NHWC_DW_CONV_PASS"
        super().__init__(graph, partial(_pulp_nchw_to_nhwc_dw_fun, default_channels_first = default_channels_first),
                         name)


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


def is_pulp_stem_conv(node: gs.Node) -> bool:
    """First-layer convolution that can stay channels-first on both sides.

    Both ends have to want that layout: the input must be a graph input, which
    arrives channels-first, and the consumer must be a depthwise convolution,
    which reads channels-first. Feeding a dense convolution instead would only
    move the transpose rather than remove it. The shape is the one
    PULPStemConv3x3.c has a fast path for; anything else would land in its
    reference loop, which is far slower than the im2col kernel it replaced.
    """
    if node.op != "RequantizedConv" or node.attrs.get("group", 1) != 1:
        return False
    if not _has_unsigned_output(node):
        return False
    if len(node.inputs) < 2 or not isinstance(node.inputs[1], gs.Constant):
        return False
    if len(node.inputs[0].inputs) != 0:
        return False
    # spelled out rather than tested for a property: an absent attribute means no
    # padding and unit strides, which the fast path in PULPStemConv3x3.c is not
    # written for -- its rows advance by two and carry only the window's bottom
    # row over, which is the stride-2 overlap
    if list(node.attrs.get("kernel_shape", [])) != [3, 3]:
        return False
    if list(node.attrs.get("pads", [])) != [1, 1, 1, 1]:
        return False
    if list(node.attrs.get("strides", [])) != [2, 2]:
        return False
    weight_shape = node.inputs[1].shape
    if len(weight_shape) != 4:
        return False
    ch_in = weight_shape[1] if node.attrs.get("channels_first", True) else weight_shape[3]
    if ch_in != 3:
        return False
    return _has_depthwise_consumer(node, weight_shape[0])


def _pulp_nchw_to_nhwc_conv_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool = True):
    node = next(iter((match.nodes_map.values())))

    if is_pulp_stem_conv(node):
        return graph

    return _nchw_to_nhwc_fun(graph, match, name, default_channels_first)


@contextagnostic
class PULPNCHWtoNHWCConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = _single_node_pattern(op = "Conv|RequantizedConv")
        name = "_PULP_NCHW_TO_NHWC_CONV_PASS"
        super().__init__(graph, partial(_pulp_nchw_to_nhwc_conv_fun, default_channels_first = default_channels_first),
                         name, NonBranchingMatcher(regex_op = True))


@contextagnostic
class PULPNCHWtoNHWCPass(SequentialPass):

    def __init__(self, default_channels_first: bool = True):
        passes = [
            NCHWtoNHWCPadPass(default_channels_first),
            NCHWtoNHWCMaxPoolPass(default_channels_first),
            PULPNCHWtoNHWCDwConvPass(default_channels_first),
            PULPNCHWtoNHWCPwConvPass(default_channels_first),
            PULPNCHWtoNHWCConvPass(default_channels_first),
        ]
        super().__init__(*passes)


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
        perm = _swap_last_two_dims_permutation(len(matrix_a.shape))
        graph.nodes.append(_append_transpose(matrix_a, node, perm))
        matrix_a = node.inputs[0]

    # If transB is set then the matrix is of shape [N x K] and it doesn't need
    # to be transposed, otherwise its shape is [K x N] and it has to be transposed
    if node.attrs['transB'] == 0:
        perm = _swap_last_two_dims_permutation(len(matrix_b.shape))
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
        graph = _single_node_pattern("RequantizedGemm")
        super().__init__(graph, _requantized_gemm_to_pw_fun, "_REQUANTIZED_GEMM_TO_PW_PASS")


def _remove_global_output_reshape_fun(graph: gs.Graph, match: Match, name: str):
    node = next(iter((match.nodes_map.values())))

    is_global_output = len(node.outputs[0].outputs) == 0
    if is_global_output:
        graph.delete_node(node)

    return graph


@contextagnostic
class RemoveGlobalOutputReshapePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = _single_node_pattern("Reshape")
        super().__init__(graph, _remove_global_output_reshape_fun, "_REMOVE_GLOBAL_OUTPUT_RESHAPE_PASS")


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
        graph = _single_node_pattern("Conv")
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
        graph = _single_node_pattern("ReduceMean")
        name = "_REMOVE_ONLY_SINGLETON_REDUCE_MEAN_PASS"
        super().__init__(graph, _remove_only_singleton_reduce_mean, name)
