# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Sequence

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser
from deeploy.logging import DEFAULT_LOGGER as log


def resolve_channels_first(node: gs.Node | None, data_shape: Sequence[int], channel_count: int | None,
                           default_channels_first: bool) -> bool:
    """Decide whether per-channel parameters of `node` index axis 1 (channels-first) or the last axis of its data input.

    Meant for operators that the layout lowering passes do not rewrite (BatchNormalization, RequantShift): their
    layout is a property of the node, not of the platform default.

    1. No per-channel parameters (`channel_count` is None) or axis 1 is the last axis: both layouts compute the same
       result. Keep the node's `channels_first` attribute, else `default_channels_first`.
    2. `channel_count` matches exactly one of `data_shape[1]` and `data_shape[-1]`: use that layout. An explicit
       `channels_first` attribute that contradicts it is an error, since under the attribute's layout the parameter
       length does not match the channel dimension.
    3. Otherwise (both or neither match): use the node's `channels_first` attribute, else channels-first, which is
       the ONNX BatchNormalization convention and the layout upstream RequantShift assumed.
    """
    attrs = node.attrs if node is not None else {}
    explicit = bool(np.asarray(attrs['channels_first']).item()) if 'channels_first' in attrs else None
    node_name = node.name if node is not None else "<unknown>"

    if channel_count is None or len(data_shape) < 3:
        return explicit if explicit is not None else bool(default_channels_first)

    channels_first_match = data_shape[1] == channel_count
    channels_last_match = data_shape[-1] == channel_count

    if channels_first_match != channels_last_match:
        if explicit is not None and explicit != channels_first_match:
            raise ValueError(f"Node {node_name}: channels_first = {int(explicit)} contradicts its {channel_count} "
                             f"per-channel parameters, which only match axis {1 if channels_first_match else -1} "
                             f"of input shape {list(data_shape)}")
        return channels_first_match

    resolved = explicit if explicit is not None else True
    if not channels_first_match:
        log.warning(f"Node {node_name}: {channel_count} per-channel parameters match neither axis 1 nor the last axis "
                    f"of input shape {list(data_shape)}; assuming channels_first = {int(resolved)}")

    return resolved


class iRMSNormParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['D' in node.attrs, 'n_levels' in node.attrs, len(node.inputs) == 2, len(node.outputs) == 1]):
            return False

        self.op_repr['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
        self.op_repr['log2D'] = int(math.log2(node.attrs['D']))

        stash_type = node.attrs.get('stash_type', 1)
        if stash_type != 1:
            raise ValueError(f"iRMSNorm: only stash_type=1 (FP32) is supported, got {stash_type}")

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        input_shape = list(ctxt.lookup(node.inputs[0].name).shape)

        axis = node.attrs.get('axis', -1)
        if axis < 0:
            axis = len(input_shape) + axis

        self.op_repr['inputSize'] = int(np.prod(input_shape))
        self.op_repr['NormalizedAxesSize'] = int(np.prod(input_shape[axis:]))
        self.op_repr['scale'] = node.inputs[1].values

        return ctxt, True


class iNoNormParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['D' in node.attrs, 'mul' in node.attrs, 'n_levels' in node.attrs]):
            return False

        self.op_repr['D'] = node.attrs['D']
        self.op_repr['log2D'] = int(np.log2(node.attrs['D'].values).tolist()[0])
        self.op_repr['mul'] = int(node.attrs['mul'].values.tolist()[0])
        self.op_repr['n_levels'] = node.attrs['n_levels']

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        weights = ctxt.lookup(node.inputs[1].name)
        bias = ctxt.lookup(node.inputs[2].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['weights'] = weights.name
        self.op_repr['bias'] = bias.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)

        return ctxt, True


class iLayerNormParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['D' in node.attrs, 'n_levels' in node.attrs, len(node.inputs) == 3, len(node.outputs) == 1]):
            return False

        self.op_repr['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
        self.op_repr['log2D'] = int(math.log2(self._unpack_const(node.attrs['D'])))

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight', 'bias']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['lastDimLength'] = ctxt.lookup(node.inputs[0].name).shape[-1]

        return ctxt, True


class LayerNormParser(iLayerNormParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['epsilon' in node.attrs, len(node.inputs) == 3, len(node.outputs) >= 1]):
            return False

        self.op_repr['epsilon'] = node.attrs['epsilon']

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight', 'bias']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['lastDimLength'] = ctxt.lookup(node.inputs[0].name).shape[-1]

        return ctxt, True


class LayerNormGradParser(iLayerNormParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['epsilon' in node.attrs, len(node.inputs) == 4, len(node.outputs) == 1]):
            return False

        self.op_repr['epsilon'] = node.attrs['epsilon']

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['grad_in', 'data_in', 'weight', 'bias']
        outputs = ['grad_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['lastDimLength'] = ctxt.lookup(node.inputs[0].name).shape[-1]

        return ctxt, True


class BatchNormParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        # Common Inputs: 5 (X, scale, B, mean, var)
        if len(node.inputs) < 5:
            return False

        # Save attributes (ONNX defaults when attributes are omitted)
        self.op_repr['epsilon'] = node.attrs.get('epsilon', 1e-5)
        self.op_repr['momentum'] = node.attrs.get('momentum', 0.9)
        self.op_repr['training_mode'] = node.attrs.get('training_mode', 0)

        return True

    def parse_node_ctxt(self, ctxt, node: gs.Node, channels_first: bool = True):
        inputs = ['data_in', 'scale', 'bias', 'mean', 'variance']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs[:5]):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

        # Output (Y)
        self.op_repr[outputs[0]] = ctxt.lookup(node.outputs[0].name).name

        input_shape = ctxt.lookup(node.inputs[0].name).shape
        param_shape = ctxt.lookup(node.inputs[1].name).shape

        # The parameter length identifies the channel axis for mixed-layout graphs; ambiguous shapes use the
        # node's layout (ONNX: channels-first), not the platform default.
        channel_count = int(np.prod(param_shape)) if len(input_shape) >= 2 else None
        channels_first = resolve_channels_first(node, input_shape, channel_count, channels_first)

        # BatchNorm runs on flattened [N, C, L] for channels-first and [N, L, C]
        # for channels-last, where L covers all spatial positions.
        self.op_repr['batch_size'] = input_shape[0]
        self.op_repr['channel_size'] = input_shape[1] if channels_first else input_shape[-1]
        if channels_first:
            self.op_repr['window_size'] = int(np.prod(input_shape[2:]))
        else:
            self.op_repr['window_size'] = int(np.prod(input_shape[1:-1]))
        self.op_repr['channels_first'] = int(channels_first)

        return ctxt, True


class NormalizationParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not all([
                len(node.inputs) == 3,
                len(node.outputs) == 1,
        ]):
            return False

        self.op_repr['epsilon'] = node.attrs.get('epsilon', 1e-5)

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        data_in = ctxt.lookup(node.inputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['scale'] = ctxt.lookup(node.inputs[1].name).name
        self.op_repr['bias'] = ctxt.lookup(node.inputs[2].name).name
        self.op_repr['data_out'] = ctxt.lookup(node.outputs[0].name).name
        self.op_repr['batch_size'] = data_in.shape[0]
        self.op_repr['num_channels'] = data_in.shape[1]
        self.op_repr['spatial'] = np.prod(data_in.shape[2:])
        return ctxt, True


class InstanceNormParser(NormalizationParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'InstanceNormalization'


class GroupNormParser(NormalizationParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not all([
                super().parse_node(node),
                node.op == 'GroupNormalization',
                'num_groups' in node.attrs,
        ]):
            return False
        self.op_repr['num_groups'] = node.attrs['num_groups']
        self.op_repr['stash_type'] = node.attrs.get('stash_type', 1)
        return True
