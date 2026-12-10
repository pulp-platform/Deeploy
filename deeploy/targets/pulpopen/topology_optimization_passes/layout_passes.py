# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.passes import Match, NonBranchingMatcher, ReplaceSequentialPatternPass, SequentialPass, contextagnostic
from deeploy.reference.passes import NCHWtoNHWCMaxPoolPass, NCHWtoNHWCPadPass, append_transpose, is_depthwise, \
    nchw_to_nhwc_fun, prepend_transpose, single_node_pattern, transform_layout_const, transform_layout_permutation


def _pulp_nchw_to_nhwc_dw_fun(graph: gs.Graph, match: Match, name: str, default_channels_first: bool = True):
    node = next(iter((match.nodes_map.values())))

    if not is_depthwise(node):
        return graph

    channels_first = node.attrs.get("channels_first", True)
    if (channels_first != default_channels_first):
        tensor_out = node.outputs[0]

        spatial_dims = len(node.inputs[1].shape) - 2

        # LMACAN: PULP DW doesn't transpose the input

        permute_out = transform_layout_permutation(len(tensor_out.shape), spatial_dims, channels_first)
        graph.nodes.append(prepend_transpose(tensor_out, node, permute_out))

        # RequantizedConv: [weights, mul, add, opt. shift]
        for tensor in node.inputs[1:]:
            transform_layout_const(tensor, spatial_dims, default_channels_first)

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

        permute_in = transform_layout_permutation(len(tensor_in.shape), spatial_dims, default_channels_first)
        graph.nodes.append(append_transpose(tensor_in, node, permute_in))

        # the PULP pointwise kernel writes channels-first, so unlike the dense
        # case the output needs no transpose back

        # RequantizedConv: [weights, mul, add, opt. shift]
        for tensor in node.inputs[1:]:
            transform_layout_const(tensor, spatial_dims, default_channels_first)

        node.attrs["channels_first"] = default_channels_first

    return graph


@contextagnostic
class PULPNCHWtoNHWCPwConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = single_node_pattern(op = "RequantizedConv")
        name = "_PULP_NCHW_TO_NHWC_PW_CONV_PASS"
        super().__init__(graph, partial(_pulp_nchw_to_nhwc_pw_fun, default_channels_first = default_channels_first),
                         name)


@contextagnostic
class PULPNCHWtoNHWCDwConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = single_node_pattern(op = "RequantizedConv")
        name = "_PULP_NCHW_TO_NHWC_DW_CONV_PASS"
        super().__init__(graph, partial(_pulp_nchw_to_nhwc_dw_fun, default_channels_first = default_channels_first),
                         name)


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

    return nchw_to_nhwc_fun(graph, match, name, default_channels_first)


@contextagnostic
class PULPNCHWtoNHWCConvPass(ReplaceSequentialPatternPass):

    def __init__(self, default_channels_first: bool = True):
        graph = single_node_pattern(op = "Conv|RequantizedConv")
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
