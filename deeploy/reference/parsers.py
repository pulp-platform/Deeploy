# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Sequence

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import ConstantBuffer, NetworkContext, NodeParser, VariableBuffer
from deeploy.logging import DEFAULT_LOGGER as log

__all__ = [
    "AddParser",
    "AveragePool1DParser",
    "AveragePool2DParser",
    "BatchNormParser",
    "CLCAParser",
    "CeilParser",
    "ClipParser",
    "Col2ImParser",
    "ConcatParser",
    "Conv1DParser",
    "Conv2DParser",
    "ConvParser",
    "ConvTranspose1DParser",
    "ConvTranspose2DParser",
    "DebugParser",
    "DequantParser",
    "DivParser",
    "DummyParser",
    "EluParser",
    "ExpParser",
    "FlattenParser",
    "FloorParser",
    "GELUGradParser",
    "GELUParser",
    "GEMMParser",
    "GatherParser",
    "GenericConv1DParser",
    "GenericConv2DParser",
    "GenericDWConv1DParser",
    "GenericDWConv2DParser",
    "GenericGEMMParser",
    "GenericMaxPool2DParser",
    "GlobalAveragePoolParser",
    "GlobalMaxPoolParser",
    "GroupNormParser",
    "HardSigmoidParser",
    "HardSwishParser",
    "ITAMaxParser",
    "ITAPartialMaxParser",
    "InstanceNormParser",
    "IntegerDivParser",
    "LayerNormGradParser",
    "LayerNormParser",
    "LeakyReluParser",
    "LinearAttentionParser",
    "MHSAParser",
    "MatMulParser",
    "MaxPool1DParser",
    "MaxPool2DParser",
    "MulParser",
    "Pad1DParser",
    "Pad2DParser",
    "PowParser",
    "QuantParser",
    "RQAddParser",
    "RQGEMMParser",
    "RQIntegerDivParser",
    "RQMatMulParser",
    "RQSConv1DParser",
    "RQSConv2DParser",
    "RQSParserInterface",
    "RQSiGELUParser",
    "RQSiHardswishParser",
    "ReduceLogSumExpParser",
    "ReduceMeanParser",
    "ReduceSumParser",
    "ReluParser",
    "RequantShiftParser",
    "ReshapeParser",
    "ResizeParser",
    "SGDParser",
    "ScatterParser",
    "SeluParser",
    "SigmoidParser",
    "SliceParser",
    "SoftmaxCrossEntropyLossGradParser",
    "SoftmaxCrossEntropyLossParser",
    "SoftmaxGradParser",
    "SoftmaxParser",
    "SplitParser",
    "SqrtParser",
    "SubParser",
    "SwishParser",
    "TanhParser",
    "TransposeParser",
    "UniformRequantShiftParser",
    "UnsqueezeParser",
    "iHardswishParser",
    "iLayerNormParser",
    "iNoNormParser",
    "iRMSNormParser",
    "iSoftmaxParser",
]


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


class UnaryElementWiseParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        return len(node.inputs) == 1 and len(node.outputs) == 1

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = int(np.prod(data_in.shape))
        return ctxt, True


class ConcatParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all(['axis' in node.attrs, len(node.inputs) >= 2, len(node.outputs) == 1])

        if ret:
            self.op_repr['axis'] = node.attrs['axis']
            return True

        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_out'] = data_out.name

        for idx, _inp in enumerate(node.inputs):
            data_in = ctxt.lookup(_inp.name)
            self.op_repr[f'data_in_{idx+1}'] = _inp.name

        return ctxt, True


class SplitParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([len(node.inputs) in [1, 2], len(node.outputs) >= 1]):
            return False

        if len(node.inputs) == 2 and not isinstance(node.inputs[1], gs.Constant):
            return False

        if 'num_outputs' in node.attrs:  # opset 18 only
            if len(node.outputs) != node.attrs['num_outputs']:
                return False

        self.op_repr['axis'] = int(node.attrs.get('axis', 0))
        self.op_repr['num_outputs'] = len(node.outputs)

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        self.op_repr['data_in'] = data_in.name

        if len(node.inputs) == 2:
            self.op_repr['split'] = ctxt.lookup(node.inputs[1].name).name

        for idx, output_node in enumerate(node.outputs):
            self.op_repr[f'data_out_{idx}'] = ctxt.lookup(output_node.name).name

        input_shape: tuple[int, ...] = tuple(data_in.shape)
        axis: int = self.op_repr['axis']
        if axis < 0:
            axis += len(input_shape)
        if not 0 <= axis < len(input_shape):
            return ctxt, False
        self.op_repr['axis'] = axis

        ### check output shapes
        # for every output:
        # 1. number of dimensions matches input's
        # 2. every dimension matches the input except along the split axis
        # 3. chunks have to cover that axis exactly.

        # extract output shape
        output_shapes = [
            ctxt.lookup(self.op_repr[f'data_out_{idx}']).shape for idx in range(self.op_repr['num_outputs'])
        ]

        for output_shape in output_shapes:
            # 1. every output matches the number of dimensions
            if len(output_shape) != len(input_shape):
                return ctxt, False

            # 2. every output matches the input except along the split axis
            for i, (out_dim, in_dim) in enumerate(zip(output_shape, input_shape)):
                if i != axis and out_dim != in_dim:
                    return ctxt, False

        # 3. chunks have to cover that axis exactly.
        chunks_length = sum(output_shape[axis] for output_shape in output_shapes)
        if chunks_length != input_shape[axis]:
            return ctxt, False

        return ctxt, True


class iRMSNormParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all(['D' in node.attrs, 'n_levels' in node.attrs, len(node.inputs) == 2, len(node.outputs) == 1])

        if ret:

            self.op_repr['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
            self.op_repr['log2D'] = int(math.log2(node.attrs['D']))

            stash_type = node.attrs.get('stash_type', 1)
            if stash_type != 1:
                raise ValueError(f"iRMSNorm: only stash_type=1 (FP32) is supported, got {stash_type}")

        return ret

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


class RQSParserInterface():

    def parse_node(self, node: gs.Node) -> bool:
        if not all([
                'div' in node.attrs,
                'n_levels' in node.attrs or 'n_levels_out' in node.attrs,
                'signed' in node.attrs,
        ]):
            return False

        n_levels = node.attrs['n_levels'] if 'n_levels' in node.attrs else node.attrs['n_levels_out']
        self.op_repr['n_levels'] = int(NodeParser._unpack_const(n_levels))
        self.op_repr['signed'] = int(NodeParser._unpack_const(node.attrs['signed']))
        self.op_repr['log2D'] = int(math.log2(NodeParser._unpack_const(node.attrs['div'])))

        return True


class SliceParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        # Scheremo ONNX >= 10
        ret_new = all([len(node.inputs) >= 3, len(node.inputs) <= 5, len(node.outputs) == 1])

        # Scheremo ONNX < 10
        ret_old = all([len(node.inputs) == 1, 'ends' in node.attrs, 'starts' in node.attrs, len(node.outputs) == 1])

        if not (ret_new or ret_old):
            return False

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.op_repr['data_in_shape'] = data_in.shape
        self.op_repr['data_out_shape'] = data_out.shape
        self.op_repr['dims'] = len(data_in.shape)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name

        if len(node.inputs) <= 1:
            values = node.attrs['starts']
            starts_tensor = gs.Constant(f'{node.name}_Starts_Tensor', values = values)
            ctxt.hoist_constant(starts_tensor)
            node.inputs.append(starts_tensor)
        if len(node.inputs) <= 2:
            values = node.attrs['ends']
            ends_tensor = gs.Constant(f'{node.name}_Ends_Tensor', values = values)
            ctxt.hoist_constant(ends_tensor)
            node.inputs.append(ends_tensor)
        if len(node.inputs) <= 3:
            values = np.array(list(range(self.op_repr['dims'])))
            axes_tensor = gs.Constant(f'{node.name}_Axes_Tensor', values = values)
            ctxt.hoist_constant(axes_tensor)
            node.inputs.append(axes_tensor)
        if len(node.inputs) <= 4:
            values = np.ones((self.op_repr['dims']))
            steps_tensor = gs.Constant(f'{node.name}_Steps_Tensor', values = values)
            ctxt.hoist_constant(steps_tensor)
            node.inputs.append(steps_tensor)

        self.op_repr['starts'] = node.inputs[1].name
        self.op_repr['ends'] = node.inputs[2].name

        self.op_repr['axes'] = node.inputs[3].name
        self.op_repr['steps'] = node.inputs[4].name

        return ctxt, True


class TransposeParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all(['perm' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])

        if ret:
            self.op_repr['perm'] = node.attrs['perm']
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in_shape'] = data_in.shape
        self.op_repr['data_out_shape'] = data_out.shape
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['data_in_size'] = np.prod(data_in.shape)
        self.op_repr['data_out_size'] = np.prod(data_out.shape)

        # Transpose layout adaptation, derived purely from perm and the shapes.
        # Kept here (in the parser) rather than in the per-platform templates:
        # the multi-dim index strings and the outer-dim parallelization choice.
        # The tiled Snitch/PULPOpen templates consume these; simple templates
        # (CortexM/Generic/MemPool) just ignore the extra keys.
        perm = self.op_repr['perm']
        in_shape = list(data_in.shape)
        out_shape = list(data_out.shape)

        self.op_repr['shapeStr'] = "".join(f"[dimLen_{idx + 1}]" for idx in range(len(perm) - 1))
        self.op_repr['outShapeStr'] = "".join(f"[dimLen_{perm[idx + 1]}]" for idx in range(len(perm) - 1))
        self.op_repr['dimStr'] = "".join(f"[{dim}]" for dim in in_shape)
        self.op_repr['accessStr'] = "".join(f"[i_{idx}]" for idx in range(len(perm)))
        self.op_repr['outAccessStr'] = "".join(f"[i_{i}]" for i in perm)

        # Parallelize over the outermost dim with at least one element per core
        # (>= 8): each core then owns a contiguous slab, minimizing per-core
        # loop-control overhead. Fall back to the largest dim so few cores idle.
        parallel_dims = [idx for idx, dim in enumerate(out_shape) if dim >= 8]
        self.op_repr['parallelDim'] = parallel_dims[0] if parallel_dims else out_shape.index(max(out_shape))

        for idx in range(len(perm)):
            self.op_repr[f"dimLen_{idx}"] = in_shape[idx]

        return ctxt, True


class MaxPoolParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([
            'ceil_mode' in node.attrs,
            'kernel_shape' in node.attrs,
            'pads' in node.attrs,
            'strides' in node.attrs,
            len(node.inputs) == 1,
            len(node.outputs) >= 1,
            all([stride > 0 for stride in node.attrs['strides']]),
        ])

        if ret:
            self.op_repr['ceil_mode'] = node.attrs['ceil_mode']
            self.op_repr['pads'] = node.attrs['pads']
            self.op_repr['kernel_shape'] = node.attrs['kernel_shape']
            self.op_repr['strides'] = node.attrs['strides']

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['data_in_size'] = np.prod(data_in.shape)
        self.op_repr['data_out_size'] = np.prod(data_out.shape)

        return ctxt, True


class MaxPool1DParser(MaxPoolParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        ret = super().parse_node(node)
        well_formed = False
        if ret:
            pads = self.op_repr['pads']
            kernel_shape = self.op_repr['kernel_shape']
            strides = self.op_repr['strides']
            # 1D: pads should be length 2, kernel_shape length 1, strides length 1
            if len(pads) == 2 and len(kernel_shape) == 1 and len(strides) == 1:
                well_formed = True
                self.op_repr['padding_y'] = int(pads[0])
                self.op_repr['padding_y_right'] = int(pads[1])
                self.op_repr['stride_y'] = int(strides[0])
                self.op_repr['dim_kernel_y'] = int(kernel_shape[0])
        return well_formed

    def parse_node_ctxt(self, ctxt, node, channels_first = True):
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if ret:
            data_in = new_ctxt.lookup(self.op_repr['data_in'])
            data_out = new_ctxt.lookup(self.op_repr['data_out'])
            self.op_repr['batch'] = data_in.shape[0]
            if channels_first:
                self.op_repr['ch_im_in'] = data_in.shape[1]
                self.op_repr['dim_im_in_y'] = data_in.shape[2]
                self.op_repr['ch_im_out'] = data_out.shape[1]
                self.op_repr['dim_im_out_y'] = data_out.shape[2]
            else:
                self.op_repr['ch_im_in'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[1]
                self.op_repr['ch_im_out'] = data_out.shape[2]
                self.op_repr['dim_im_out_y'] = data_out.shape[1]
            if len(data_in.shape) == 3 and len(data_out.shape) == 3:
                return new_ctxt, True
        return ctxt, False


class MaxPool2DParser(MaxPoolParser):
    """Use x/y for height/width, matching the spatial order in ONNX and the tiler."""

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = super().parse_node(node)
        well_formed = False
        if ret:
            pads = self.op_repr['pads']
            kernel_shape = self.op_repr['kernel_shape']
            strides = self.op_repr['strides']
            if len(pads) == 4 and len(kernel_shape) == 2 and len(strides) == 2:
                well_formed = True

            self.op_repr['padding_x'] = int(self.op_repr['pads'][0])
            self.op_repr['padding_y'] = int(self.op_repr['pads'][1])
            # Directional padding names follow top/left/bottom/right in ONNX pads.
            self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
            self.op_repr['padding_x_left'] = int(self.op_repr['pads'][1])
            self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][2])
            self.op_repr['padding_x_right'] = int(self.op_repr['pads'][3])
            self.op_repr['stride_x'] = int(self.op_repr['strides'][0])
            self.op_repr['stride_y'] = int(self.op_repr['strides'][1])
            self.op_repr['dim_kernel_x'] = int(self.op_repr['kernel_shape'][0])
            self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][1])

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        well_formed = False
        if ret:
            data_in = new_ctxt.lookup(self.op_repr['data_in'])
            data_out = new_ctxt.lookup(self.op_repr['data_out'])

            self.op_repr['batch'] = data_in.shape[0]
            if channels_first:
                self.op_repr['ch_im_in'] = data_in.shape[1]
                self.op_repr['dim_im_in_x'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[3]
                self.op_repr['ch_im_out'] = data_out.shape[1]
                self.op_repr['dim_im_out_x'] = data_out.shape[2]
                self.op_repr['dim_im_out_y'] = data_out.shape[3]
            else:
                self.op_repr['ch_im_in'] = data_in.shape[3]
                self.op_repr['dim_im_in_x'] = data_in.shape[1]
                self.op_repr['dim_im_in_y'] = data_in.shape[2]
                self.op_repr['ch_im_out'] = data_out.shape[3]
                self.op_repr['dim_im_out_x'] = data_out.shape[1]
                self.op_repr['dim_im_out_y'] = data_out.shape[2]

            if len(data_in.shape) == 4 and len(data_out.shape) == 4:
                well_formed = True

        return new_ctxt, well_formed


class PadParser(NodeParser):

    def __init__(self):
        super().__init__()

    @staticmethod
    def _is_omitted_input(tensor) -> bool:
        # onnx-graphsurgeon represents an omitted optional input (empty name in ONNX) as a nameless Variable.
        return isinstance(tensor, gs.Variable) and tensor.name == ""

    def parse_node(self, node: gs.Node) -> bool:
        if len(node.outputs) != 1:
            return False

        # ONNX: 'mode' is optional and defaults to "constant". onnx-graphsurgeon decodes string attributes to str,
        # other front ends may hand over bytes.
        mode = node.attrs.get('mode', 'constant')
        if isinstance(mode, bytes):
            mode = mode.decode('utf-8')
        mode = str(mode)
        self.op_repr['mode'] = mode

        # The Pad kernels fill the output with a constant and copy the input into it; reflect / edge / wrap are not
        # implemented.
        if mode != 'constant':
            log.warning(f"Pad node '{node.name}': mode '{mode}' is not supported, only 'constant' padding is")
            return False

        if not self._parse_pads_and_value(node):
            return False

        # Negative pads crop the input; the kernels can only add padding.
        if any(p < 0 for p in self.op_repr['pads']):
            log.warning(f"Pad node '{node.name}': negative pads {self.op_repr['pads']} (cropping) "
                        "are not supported")
            return False

        return True

    def _parse_pads_and_value(self, node: gs.Node) -> bool:
        # Legacy Pad encodes pads and the optional value as attributes.
        if len(node.inputs) == 1:
            if 'pads' not in node.attrs:
                return False
            self.op_repr['pads'] = [int(p) for p in node.attrs['pads']]
            self.op_repr['value'] = node.attrs.get('value', 0)
            return True

        # Modern ONNX Pad carries pads and the optional value as constant inputs.
        # Constant folding runs before parsing, so evaluating arbitrary producer
        # subgraphs here would duplicate frontend functionality.
        if len(node.inputs) > 3:
            log.warning(f"Pad node '{node.name}': the optional 'axes' input is not supported")
            return False

        if not isinstance(node.inputs[1], gs.Constant):
            return False

        self.op_repr['pads'] = [int(p) for p in np.asarray(node.inputs[1].values).reshape(-1)]

        # constant_value is optional; when it is absent, ONNX pads with 0.
        if len(node.inputs) == 2:
            self.op_repr['value'] = 0
            return True

        # An omitted constant_value (empty input name) also means 0, but the framework resolves every node input by
        # name (NodeParser.parseInputs, type checking), which fails for the nameless tensor. Reject it explicitly.
        if self._is_omitted_input(node.inputs[2]):
            log.warning(f"Pad node '{node.name}': an omitted (empty-name) constant_value input is not supported; "
                        "drop the empty input to pad with 0")
            return False

        if not isinstance(node.inputs[2], gs.Constant):
            return False
        self.op_repr['value'] = np.asarray(node.inputs[2].values).reshape(-1)[0].item()
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['data_in_size'] = np.prod(data_in.shape)
        self.op_repr['data_out_size'] = np.prod(data_out.shape)

        # The opset-11+ constant inputs (pads, constant_value) were decoded into 'pads' / 'value' by parseNode and
        # the templates only use those. Exclude the tensors from allocation, tiling and code generation, as for the
        # ReduceMean / ReduceSum axes, and do not reference them in the operatorRepresentation. The Pad bindings
        # still declare their types, because binding reads the type of every global node input.
        for const_input in node.inputs[1:]:
            const_buffer = ctxt.lookup(const_input.name)
            const_buffer._live = False
            const_buffer._deploy = False

        return ctxt, True


class Pad2DParser(PadParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = super().parse_node(node)
        well_formed = False
        if ret:
            # pads is in ONNX order [N, C, H, W begin, N, C, H, W end]. NCHWtoNHWCPadPass transposes the data but not
            # pads, so this order holds for both layouts.
            pads = self.op_repr['pads']
            if len(pads) == 8 and pads[0] == 0 and pads[4] == 0 \
            and pads[1] == 0 and pads[5] == 0:
                # The kernels only receive the begin pads. Asymmetric W padding is handled through the output width,
                # but the Generic NCHW kernel and the untiled PULPOpen kernel assume end == begin for H.
                if pads[2] != pads[6]:
                    log.warning(f"Pad node '{node.name}': asymmetric H padding (begin {pads[2]}, end {pads[6]}) is "
                                "not supported by the Pad2D kernels")
                    return False
                well_formed = True
                self.op_repr['pad_x'] = int(pads[3])
                self.op_repr['pad_y'] = int(pads[2])

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        well_formed = False
        if ret:
            data_in = new_ctxt.lookup(node.inputs[0].name)
            data_out = new_ctxt.lookup(node.outputs[0].name)
            if len(data_in.shape) == 4:
                well_formed = True
                self.op_repr['batch'] = data_in.shape[0]
                if channels_first:
                    self.op_repr['dim_im_in_x'] = data_in.shape[2]
                    self.op_repr['dim_im_in_y'] = data_in.shape[3]
                    self.op_repr['dim_im_in_ch'] = data_in.shape[1]
                    self.op_repr['dim_im_out_x'] = data_out.shape[2]
                    self.op_repr['dim_im_out_y'] = data_out.shape[3]
                    self.op_repr['dim_im_out_ch'] = data_out.shape[1]
                else:
                    self.op_repr['dim_im_in_x'] = data_in.shape[1]
                    self.op_repr['dim_im_in_y'] = data_in.shape[2]
                    self.op_repr['dim_im_in_ch'] = data_in.shape[3]
                    self.op_repr['dim_im_out_x'] = data_out.shape[1]
                    self.op_repr['dim_im_out_y'] = data_out.shape[2]
                    self.op_repr['dim_im_out_ch'] = data_out.shape[3]
        return new_ctxt, well_formed


class Pad1DParser(PadParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = super().parse_node(node)
        well_formed = False
        if ret:
            # pads is in ONNX order [N, C, L begin, N, C, L end] for both layouts (see Pad2DParser). The kernels read
            # the begin pad and the output length, so asymmetric L padding is supported.
            pads = self.op_repr['pads']
            if len(pads) == 6 and pads[0] == 0 and pads[3] == 0 \
            and pads[1] == 0 and pads[4] == 0:
                well_formed = True
                self.op_repr['pad_y'] = int(pads[2])
                self.op_repr['pad_x'] = 0

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        well_formed = False
        if ret:
            data_in = new_ctxt.lookup(node.inputs[0].name)
            data_out = new_ctxt.lookup(node.outputs[0].name)
            if len(data_in.shape) == 3:
                well_formed = True
                self.op_repr['batch'] = data_in.shape[0]
                self.op_repr['dim_im_in_x'] = 1
                self.op_repr['dim_im_out_x'] = 1
                if channels_first:
                    self.op_repr['dim_im_in_y'] = data_in.shape[2]
                    self.op_repr['dim_im_in_ch'] = data_in.shape[1]
                    self.op_repr['dim_im_out_y'] = data_out.shape[2]
                    self.op_repr['dim_im_out_ch'] = data_out.shape[1]
                else:
                    self.op_repr['dim_im_in_y'] = data_in.shape[1]
                    self.op_repr['dim_im_in_ch'] = data_in.shape[2]
                    self.op_repr['dim_im_out_y'] = data_out.shape[1]
                    self.op_repr['dim_im_out_ch'] = data_out.shape[2]
        return new_ctxt, well_formed


class AddParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        data_in_1 = ctxt.lookup(node.inputs[0].name)
        data_in_2 = ctxt.lookup(node.inputs[1].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.op_repr['data_in_1'] = data_in_1.name
        self.op_repr['data_in_2'] = data_in_2.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_out.shape)

        return ctxt, True


SubParser = AddParser


class ReduceParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all(['axes' in node.attrs, 'keepdims' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])

        if ret:
            if isinstance(node.attrs['axes'], int):
                self.op_repr['axes'] = [node.attrs['axes']]
            else:
                self.op_repr['axes'] = node.attrs['axes']
            self.op_repr['keepdims'] = int(self._unpack_const(node.attrs['keepdims']))

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['data_in_shape'] = data_in.shape
        self.op_repr['data_out_shape'] = data_out.shape
        self.op_repr['size'] = np.prod(data_in.shape)
        self.op_repr['axisLength'] = data_in.shape[self.op_repr['axes'][0]]

        return ctxt, True


class ReduceMeanParser(ReduceParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        if 1 <= len(node.inputs) and ("axes" not in node.attrs):
            # Float node, requiring 1 or 2 inputs (ONNX opset version >= 18).
            # "axes" input is optional.
            # If axes is not provided, then reduction will happen over all dimensions.
            #
            # WARNING: noop_with_empty_axes attribute not handled

            well_formed = all(['keepdims' in node.attrs, 1 <= len(node.inputs) <= 2, len(node.outputs) == 1])

            if well_formed:
                self.op_repr['keepdims'] = int(self._unpack_const(node.attrs['keepdims']))
        else:
            # Integer node, requiring 1 input (ONNX opset version < 18)
            well_formed = super().parse_node(node)

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        if 1 <= len(node.inputs) and ("axes" not in node.attrs):
            # Extract context information for Float ReduceMean node (ONNX opset version >= 18)
            data_in = ctxt.lookup(node.inputs[0].name)
            data_out = ctxt.lookup(node.outputs[0].name)

            # Extract axes as numpy sorted array
            # If not provided, according to ONNX specification, reduction will happen over all dimensions
            if len(node.inputs) == 2:
                axes = ctxt.lookup(node.inputs[1].name)

                # Mark the axes variable to be excluded from the context, since only used in the template, as part of the operator representation
                axes._live = False
                axes._deploy = False

                # Sort axes
                axes = axes.values
                axes.sort()
            else:
                axes = np.array(list(range(len(data_in.shape))))

            # Remove axes reduced over singleton dimensions
            # Keep first axis if only singleton dimensions are reduced
            non_singleton_axes = []
            for axis in axes:
                if data_in.shape[axis] != 1:
                    non_singleton_axes.append(axis)
            if len(non_singleton_axes) == 0:
                non_singleton_axes.append(axes[0])
            axes = np.array(non_singleton_axes)

            # Update operator representation
            self.op_repr['data_in'] = data_in.name
            self.op_repr['data_out'] = data_out.name

            self.op_repr['data_in_shape'] = data_in.shape
            self.op_repr['data_out_shape'] = data_out.shape

            self.op_repr['size'] = np.prod(data_in.shape)

            self.op_repr['axes'] = axes
            self.op_repr['axisLength'] = data_in.shape[axes[0]]

            return ctxt, True
        else:
            new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
            return new_ctxt, ret


class ReduceSumParser(ReduceParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        well_formed = super().parse_node(node)

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        return new_ctxt, ret


class ReduceLogSumExpParser(NodeParser):

    def __init__(self):
        super().__init__()

    @staticmethod
    def _normalize_axes(axes, rank: int):
        """Convert negative axes to their non-negative ONNX representation."""
        normalized_axes = []
        for axis in np.asarray(axes, dtype = np.int64).reshape(-1):
            normalized_axis = int(axis)
            if normalized_axis < 0:
                normalized_axis += rank
            if normalized_axis < 0 or normalized_axis >= rank or normalized_axis in normalized_axes:
                return None
            normalized_axes.append(normalized_axis)

        return sorted(normalized_axes)

    @staticmethod
    def _reduction_shape_and_sizes(input_shape, axes, keepdims):
        """Return the output shape and flattened regions around consecutive reduction axes."""
        first_axis = axes[0]
        last_axis = axes[-1]

        # The kernel flattens the dimensions before, within, and after the reduced block into
        # outerSize, axisLength, and innerSize respectively. Non-consecutive axes cannot be
        # represented by this layout without first transposing the input.
        if axes != list(range(first_axis, last_axis + 1)):
            return None

        outer_size = int(np.prod(input_shape[:first_axis])) if first_axis > 0 else 1
        axis_length = int(np.prod(input_shape[first_axis:last_axis + 1]))
        inner_size = int(np.prod(input_shape[last_axis + 1:])) if last_axis + 1 < len(input_shape) else 1

        if keepdims:
            output_shape = list(input_shape)
            for axis in axes:
                output_shape[axis] = 1
        else:
            output_shape = [dim for idx, dim in enumerate(input_shape) if idx not in axes]
            if len(output_shape) == 0:
                output_shape = [1]

        return output_shape, outer_size, axis_length, inner_size

    def parse_node(self, node: gs.Node) -> bool:
        if len(node.outputs) != 1:
            return False

        if len(node.inputs) == 1:
            axes = node.attrs.get('axes', [])
        elif len(node.inputs) == 2:
            if not isinstance(node.inputs[1], gs.Constant):
                return False
            axes = node.inputs[1].values
        else:
            return False

        if len(node.inputs[0].shape) == 0:
            return False

        rank = len(node.inputs[0].shape)
        axes = np.asarray(axes, dtype = np.int64).reshape(-1)
        if len(axes) == 0:
            if int(node.attrs.get('noop_with_empty_axes', 0)):
                return False
            axes = np.arange(rank, dtype = np.int64)

        normalized_axes = self._normalize_axes(axes, rank)
        keepdims = int(node.attrs.get('keepdims', 1))
        reduction = None if normalized_axes is None else self._reduction_shape_and_sizes(
            node.inputs[0].shape, normalized_axes, keepdims)
        if reduction is None:
            return False

        self.op_repr['keepdims'] = keepdims
        self.op_repr['axes'] = np.asarray(normalized_axes, dtype = np.int64)
        node.outputs[0].shape = reduction[0]
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        if len(node.inputs) == 2:
            axes_buffer = ctxt.lookup(node.inputs[1].name)
            axes_buffer._live = False
            axes_buffer._deploy = False

        axes = list(self.op_repr['axes'])
        reduction = self._reduction_shape_and_sizes(data_in.shape, axes, self.op_repr['keepdims'])
        if reduction is None:
            return ctxt, False
        output_shape, outer_size, axis_length, inner_size = reduction

        data_out.shape = output_shape
        node.outputs[0].shape = output_shape

        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['data_in_shape'] = data_in.shape
        self.op_repr['data_out_shape'] = output_shape
        self.op_repr['size'] = int(np.prod(data_in.shape))
        self.op_repr['axisLength'] = axis_length
        self.op_repr['outerSize'] = outer_size
        self.op_repr['innerSize'] = inner_size

        return ctxt, True


class SoftmaxParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 1, len(node.outputs) == 1])
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)
        if 'axis' in node.attrs:
            self.op_repr['axis'] = int(self._unpack_const(node.attrs['axis']))
            axis = self.op_repr['axis']
            self.op_repr['lastDimLength'] = data_in.shape[axis]
        else:
            self.op_repr['lastDimLength'] = data_in.shape[-1]

        return ctxt, True


class SoftmaxGradParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        upstream_grad = ctxt.lookup(node.inputs[0].name)
        softmax_output = ctxt.lookup(node.inputs[1].name)
        softmax_grad = ctxt.lookup(node.outputs[0].name)

        self.op_repr['upstream_grad'] = upstream_grad.name
        self.op_repr['softmax_output'] = softmax_output.name
        self.op_repr['softmax_grad'] = softmax_grad.name
        self.op_repr['size'] = np.prod(upstream_grad.shape)
        if 'axis' in node.attrs:
            self.op_repr['axis'] = int(self._unpack_const(node.attrs['axis']))
            axis = self.op_repr['axis']
            self.op_repr['lastDimLength'] = upstream_grad.shape[axis]
        else:
            self.op_repr['lastDimLength'] = upstream_grad.shape[-1]
        return ctxt, True


class iSoftmaxParser(SoftmaxParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        well_formed = super().parse_node(node)

        if well_formed:
            well_formed = all([
                'coeffA' in node.attrs,
                'coeffB' in node.attrs,
                'coeffC' in node.attrs,
                'log2' in node.attrs,
            ])

        if well_formed:
            self.op_repr['coeffA'] = int(node.attrs['coeffA'].values.item())
            self.op_repr['coeffB'] = int(node.attrs['coeffB'].values.item())
            self.op_repr['coeffC'] = int(node.attrs['coeffC'].values.item())
            self.op_repr['log2'] = int(node.attrs['log2'].values.item())
            self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        return new_ctxt, ret


class ITAMaxParser(SoftmaxParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        well_formed = super().parse_node(node)

        ret = all(['n_levels' in node.attrs])

        if ret and well_formed:
            self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
            return True

        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        return new_ctxt, ret


class ITAPartialMaxParser(SoftmaxParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        well_formed = super().parse_node(node)

        ret = all(['group_width' in node.attrs, 'n_levels' in node.attrs])

        if ret and well_formed:
            self.op_repr['group_width'] = int(self._unpack_const(node.attrs['group_width']))
            self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
            return True

        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        return new_ctxt, ret


class GELUParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) >= 1, len(node.outputs) == 1])

        if 'b' in node.attrs and 'one' in node.attrs:
            self.op_repr['b'] = node.attrs['b']
            self.op_repr['one'] = node.attrs['one']

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)

        return ctxt, True


class GELUGradParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        upstream_grad = ctxt.lookup(node.inputs[0].name)
        gelu_input = ctxt.lookup(node.inputs[1].name)
        gelu_grad = ctxt.lookup(node.outputs[0].name)

        self.op_repr['grad_in'] = upstream_grad.name
        self.op_repr['data_in'] = gelu_input.name
        self.op_repr['grad_out'] = gelu_grad.name
        self.op_repr['size'] = np.prod(upstream_grad.shape)

        return ctxt, True


class RQSiGELUParser(GELUParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        well_formed = all([
            len(node.inputs) == 4,
        ])

        ret = super().parse_node(node)
        ret_rq = all(['b' in node.attrs, 'one' in node.attrs])

        return (ret and ret_rq and well_formed)

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:

            inputs = ['data_in', 'mul', 'add', 'shift']
            outputs = ['data_out']

            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
            for idx, output_node in enumerate(node.outputs):
                self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

            return new_ctxt, True
        return ctxt, False


class iHardswishParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all(['one_over_six' in node.attrs, 'six' in node.attrs, 'three' in node.attrs])

        if ret:
            self.op_repr['one_over_six'] = node.attrs['one_over_six']
            self.op_repr['six'] = node.attrs['six']
            self.op_repr['three'] = node.attrs['three']

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)

        return ctxt, True


class iNoNormParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all(['D' in node.attrs, 'mul' in node.attrs, 'n_levels' in node.attrs])

        if ret:
            self.op_repr['D'] = node.attrs['D']
            self.op_repr['log2D'] = int(np.log2(node.attrs['D'].values).tolist()[0])
            self.op_repr['mul'] = int(node.attrs['mul'].values.tolist()[0])
            self.op_repr['n_levels'] = node.attrs['n_levels']

        return ret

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


class RQSiHardswishParser(iHardswishParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node):

        well_formed = all([len(node.inputs) == 1, 'mul' in node.attrs, 'add' in node.attrs, 'shift' in node.attrs])
        ret = super().parse_node(node)

        if ret and well_formed:
            self.op_repr['mul'] = node.attrs['mul']
            self.op_repr['add'] = node.attrs['add']
            self.op_repr['shift'] = node.attrs['shift']

            return True

        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:

            inputs = ['data_in']
            outputs = ['data_out']

            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
            for idx, output_node in enumerate(node.outputs):
                self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

            return new_ctxt, True
        return ctxt, False


class GatherParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        if not (len(node.inputs) == 2 and len(node.outputs) == 1):
            return False

        indices_shape = node.inputs[1].shape
        assert np.prod(indices_shape) == 1, f"Only indices of size 1 supported. Got indices of shape {indices_shape}"

        self.op_repr['axis'] = node.attrs['axis'] if 'axis' in node.attrs else 0
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['data_in', 'indices']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        axis = self.op_repr['axis']
        shape = ctxt.lookup(node.inputs[0].name).shape
        self.op_repr['batch'] = np.prod(shape[:axis])
        self.op_repr['batch_length'] = np.prod(shape[axis:])
        self.op_repr['axis_length'] = np.prod(shape[axis + 1:])
        self.op_repr['index'] = int(node.inputs[1].values.item())

        return ctxt, True


class FlattenParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all(['axis' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])

        if ret:
            self.op_repr['axis'] = node.attrs['axis']

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['data_in']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        return ctxt, True


class UnsqueezeParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        # ONNX v11: 'axes' is a node attribute
        if 'axes' in node.attrs:
            ret = all(['axes' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])
        # ONNX v13+: 'axes' becomes an input with the data
        # Source: https://onnx.ai/onnx/operators/onnx__Unsqueeze.html
        else:
            ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        if ret and 'axes' in node.attrs:
            axes_attr = node.attrs['axes']
            self.op_repr['axes'] = [int(axes_attr)] if isinstance(axes_attr, int) \
                else [int(a) for a in axes_attr]
        # For opset 13+, axes will be extracted from the second input in parseNodeCtxt

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        outputs = ['data_out']
        if len(node.inputs) == 1:
            inputs = ['data_in']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
            for idx, output_node in enumerate(node.outputs):
                self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name
        else:
            data_in = ctxt.lookup(node.inputs[0].name)
            data_out = ctxt.lookup(node.outputs[0].name)
            self.op_repr['data_in'] = data_in.name
            self.op_repr['data_out'] = data_out.name
            # axes must be a constant; extract values
            axes_buf = ctxt.lookup(node.inputs[1].name)
            assert hasattr(axes_buf, 'values'), "Unsqueeze: expected constant 'axes' input for opset 13+"
            axes_vals = np.array(axes_buf.values).astype(int).flatten().tolist()
            self.op_repr['axes'] = axes_vals
            # Do not deploy the axes tensor
            axes_buf._live = False
            axes_buf._deploy = False

        return ctxt, True


class ReluParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Relu'


class ReshapeParser(NodeParser):

    def parse_node(self, node: gs.Node) -> (bool):
        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        for tensor, sym_name in zip(node.inputs, ['data_in', 'shape']):
            self.op_repr[sym_name] = ctxt.lookup(tensor.name).name
        for tensor, sym_name in zip(node.outputs, ['data_out']):
            self.op_repr[sym_name] = ctxt.lookup(tensor.name).name
        return ctxt, True


class RequantShiftParser(NodeParser, RQSParserInterface):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        if not RQSParserInterface.parse_node(self, node):
            return False
        return len(node.inputs) == 3 and len(node.outputs) == 1

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        inputs = ['data_in', 'mul', 'add']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        data_in = ctxt.lookup(node.inputs[0].name)
        assert isinstance(data_in, VariableBuffer)
        shape = data_in.shape

        assert len(shape) >= 2, f"Unsupported shape length ({len(shape)}). Supported shape lengths greater then 2"

        # The layout was resolved by RequantShiftLayer.computeShapes, which runs before this method and has the
        # parameter shapes before broadcasting (mul / add are broadcast to it here, so their sizes no longer
        # identify the channel axis).
        channels_first = self.op_repr['channels_first']

        self.op_repr['batch'] = shape[0]
        if channels_first:
            self.op_repr['channels'] = shape[1]
            self.op_repr['channel_width'] = np.prod(shape[2:]) if len(shape) > 2 else 1
        else:
            self.op_repr['channels'] = shape[-1]
            self.op_repr['channel_width'] = np.prod(shape[1:-1]) if len(shape) > 2 else 1
        self.op_repr['size'] = np.prod(shape)

        return ctxt, True


class UniformRequantShiftParser(RequantShiftParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        ret1 = super().parse_node(node)

        ret2 = all([
            np.prod(node.inputs[1].values.shape) == 1,
            np.prod(node.inputs[2].values.shape) == 1,
        ])

        return (ret1 and ret2)


class MulParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = all([
            len(node.inputs) == 2,
            len(node.outputs) == 1,
        ])

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        # The Mul kernels compute C[i] = A[i] * B[i] or, when sizeB == 1, C[i] = A[i] * B[0], for i < size. They must
        # never index an operand beyond the elements it stores, so only these patterns are accepted:
        #   - both inputs have as many elements as the output (element-wise);
        #   - one input has a single element. Mul is commutative, so a single-element A is swapped into B.
        # MulLayer.computeShapes keeps the real shape of any other non-constant operand, which is rejected here.
        a = ctxt.lookup(node.inputs[0].name)
        b = ctxt.lookup(node.inputs[1].name)
        c = ctxt.lookup(node.outputs[0].name)

        size = int(np.prod(c.shape))
        size_a = int(np.prod(a.shape))
        size_b = int(np.prod(b.shape))

        if size == 0:
            log.warning(f"Mul node '{node.name}': zero-size output {tuple(c.shape)} is not supported")
            return ctxt, False

        if size_a == 1 and size_b == size and size > 1:
            a, b = b, a
            size_a, size_b = size_b, size_a

        if size_a != size or size_b not in (size, 1):
            log.warning(f"Mul node '{node.name}': cannot broadcast input shapes {tuple(a.shape)} and {tuple(b.shape)} "
                        f"to output shape {tuple(c.shape)}. Only equal-size inputs or a single-element input are "
                        f"supported, other non-constant broadcasts are not")
            return ctxt, False

        self.op_repr['A'] = a.name
        self.op_repr['B'] = b.name
        self.op_repr['C'] = c.name
        self.op_repr['size'] = size
        self.op_repr['sizeB'] = size_b

        return ctxt, True


class ConvParser(NodeParser):

    def __init__(self, no_bias_hoisting):
        super().__init__()
        self.no_bias_hoisting = no_bias_hoisting

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = all([
            'dilations' in node.attrs,
            'group' in node.attrs,
            'pads' in node.attrs,
            'strides' in node.attrs,
            len(node.outputs) == 1,
        ])

        if well_formed:
            self.op_repr['group'] = node.attrs['group']
            self.op_repr['pads'] = node.attrs['pads']
            self.op_repr['strides'] = node.attrs['strides']
            self.op_repr['dilations'] = node.attrs['dilations']

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        if len(node.inputs) == 3:
            self.op_repr['bias'] = ctxt.lookup(node.inputs[2].name).name
        else:
            if not self.no_bias_hoisting:
                values = np.zeros((1))
                zero_tensor = gs.Constant(f'{node.name}_Bias_Tensor', values = values)
                ctxt.hoist_constant(zero_tensor)
                node.inputs.append(zero_tensor)
                self.op_repr['bias'] = f'{node.name}_Bias_Tensor'

        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)

        return ctxt, True


class Conv2DParser(ConvParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        ret = False

        if well_formed:
            ret = all([
                # Make sure strides are 2D
                len(node.attrs['strides']) == 2,
                len(node.attrs['pads']) == 4,
                len(node.attrs['dilations']) == 2,
            ])

        if ret:
            if 'kernel_shape' not in node.attrs:
                node.attrs['kernel_shape'] = node.inputs[1].shape[-2:]
            self.op_repr['kernel_shape'] = node.attrs['kernel_shape']
            self.op_repr['dim_kernel_x'] = int(self.op_repr['kernel_shape'][0])
            self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][1])
            self.op_repr['dilation_x'] = int(self.op_repr['dilations'][0])
            self.op_repr['dilation_y'] = int(self.op_repr['dilations'][1])
            self.op_repr['padding_x'] = int(self.op_repr['pads'][0])
            self.op_repr['padding_y'] = int(self.op_repr['pads'][1])
            self.op_repr['stride_x'] = int(self.op_repr['strides'][0])
            self.op_repr['stride_y'] = int(self.op_repr['strides'][1])
            self.op_repr['bias_shift'] = int(0)
            self.op_repr['out_shift'] = int(0)

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            data_in = new_ctxt.lookup(self.op_repr['data_in'])
            data_out = new_ctxt.lookup(self.op_repr['data_out'])
            weight = new_ctxt.lookup(self.op_repr['weight'])

            self.op_repr['batch'] = data_in.shape[0]
            if channels_first:
                self.op_repr['ch_im_in'] = data_in.shape[1]
                self.op_repr['dim_im_in_x'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[3]
                self.op_repr['ch_im_out'] = data_out.shape[1]
                self.op_repr['dim_im_out_x'] = data_out.shape[2]
                self.op_repr['dim_im_out_y'] = data_out.shape[3]
            else:
                self.op_repr['ch_im_in'] = data_in.shape[3]
                self.op_repr['dim_im_in_x'] = data_in.shape[1]
                self.op_repr['dim_im_in_y'] = data_in.shape[2]
                self.op_repr['ch_im_out'] = data_out.shape[3]
                self.op_repr['dim_im_out_x'] = data_out.shape[1]
                self.op_repr['dim_im_out_y'] = data_out.shape[2]

            if len(data_in.shape) == 4 and len(weight.shape) == 4:
                return new_ctxt, True

        return ctxt, False


class RQSConv2DParser(Conv2DParser, RQSParserInterface):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parse_node(self, node)
        ret_conv = Conv2DParser.parse_node(self, node)

        ret = all([
            ret_rqs == True,
            ret_conv == True,
        ])

        return ret


class Conv1DParser(ConvParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        ret = False

        if well_formed:
            ret = all([
                # Make sure strides are 2D
                len(node.attrs['strides']) == 1,
                len(node.attrs['pads']) == 2,
                len(node.attrs['dilations']) == 1,
            ])

        if ret:
            if 'kernel_shape' not in node.attrs:
                node.attrs['kernel_shape'] = node.inputs[1].shape[-1:]
            self.op_repr['kernel_shape'] = node.attrs['kernel_shape']
            self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][0])
            self.op_repr['dilation_y'] = int(self.op_repr['dilations'][0])
            self.op_repr['padding_y'] = int(self.op_repr['pads'][0])
            self.op_repr['stride_y'] = int(self.op_repr['strides'][0])
            self.op_repr['bias_shift'] = int(0)
            self.op_repr['out_shift'] = int(0)

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            data_in = new_ctxt.lookup(self.op_repr['data_in'])
            data_out = new_ctxt.lookup(self.op_repr['data_out'])
            weight = new_ctxt.lookup(self.op_repr['weight'])

            self.op_repr['batch'] = data_in.shape[0]
            self.op_repr['dim_im_in_x'] = 1

            # Necessary, since we use the same Convlayer for all convolutions
            self.op_repr['dim_im_out_x'] = 1

            if channels_first:
                self.op_repr['ch_im_in'] = data_in.shape[1]
                self.op_repr['dim_im_in_y'] = data_in.shape[2]
                self.op_repr['ch_im_out'] = data_out.shape[1]
                self.op_repr['dim_im_out_y'] = data_out.shape[2]
            else:
                self.op_repr['ch_im_in'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[1]
                self.op_repr['ch_im_out'] = data_out.shape[2]
                self.op_repr['dim_im_out_y'] = data_out.shape[1]

            self.op_repr['batchOffsetIn'] = self.op_repr['ch_im_in'] * self.op_repr['dim_im_in_y']
            self.op_repr['batchOffsetOut'] = self.op_repr['ch_im_out'] * self.op_repr['dim_im_out_y']

            if len(data_in.shape) == 3 and len(weight.shape) == 3:
                return new_ctxt, True

        return ctxt, False


class RQSConv1DParser(Conv1DParser, RQSParserInterface):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parse_node(self, node)
        ret_conv = Conv1DParser.parse_node(self, node)

        ret = all([
            ret_rqs == True,
            ret_conv == True,
        ])

        return ret


class MHSAParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all([
            'preattn_requant_mul' in node.attrs, 'preattn_requant_div' in node.attrs, 'postattn_requant_mul'
            in node.attrs, 'postattn_requant_div' in node.attrs, 'wo_requant_mul' in node.attrs, 'wo_requant_div'
            in node.attrs, 'wq_requant_mul' in node.attrs, 'wq_requant_div' in node.attrs, 'wk_requant_mul'
            in node.attrs, 'wk_requant_div' in node.attrs, 'wv_requant_mul' in node.attrs, 'wv_requant_div'
            in node.attrs, 'n_levels' in node.attrs, 'dim' in node.attrs, 'dim_head' in node.attrs, 'heads'
            in node.attrs, 'signed' in node.attrs,
            len(node.inputs) == 11,
            len(node.outputs) == 1
        ])

        if ret:
            self.op_repr['preattn_requant_mul'] = node.attrs['preattn_requant_mul']
            self.op_repr['preattn_requant_div'] = node.attrs['preattn_requant_div']
            self.op_repr['postattn_requant_mul'] = node.attrs['postattn_requant_mul']
            self.op_repr['postattn_requant_div'] = node.attrs['postattn_requant_div']
            self.op_repr['wo_requant_mul'] = node.attrs['wo_requant_mul']
            self.op_repr['wo_requant_div'] = node.attrs['wo_requant_div']
            self.op_repr['wq_requant_mul'] = node.attrs['wq_requant_mul']
            self.op_repr['wq_requant_div'] = node.attrs['wq_requant_div']
            self.op_repr['wk_requant_mul'] = node.attrs['wk_requant_mul']
            self.op_repr['wk_requant_div'] = node.attrs['wk_requant_div']
            self.op_repr['wv_requant_mul'] = node.attrs['wv_requant_mul']
            self.op_repr['wv_requant_div'] = node.attrs['wv_requant_div']
            self.op_repr['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
            self.op_repr['dim'] = int(self._unpack_const(node.attrs['dim']))  # Sequence Length
            self.op_repr['dim_head'] = int(self._unpack_const(node.attrs['dim_head']))  # Projection Size
            self.op_repr['heads'] = int(self._unpack_const(node.attrs['heads']))
            self.op_repr['signed'] = int(self._unpack_const(node.attrs['signed']))

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'v', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wv_weight', 'wv_bias', 'wo_weight',
            'wo_bias'
        ]
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
            self.op_repr[inputs[idx] + '_shape'] = ctxt.lookup(input_node.name).shape
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name
            self.op_repr[outputs[idx] + '_shape'] = ctxt.lookup(output_node.name).shape

        self.op_repr['size'] = np.sum([np.prod(ctxt.lookup(x.name).shape) for x in node.inputs])
        # self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)

        return ctxt, True


class LinearAttentionParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all([
            'preattn_requant_mul' in node.attrs, 'preattn_requant_div' in node.attrs, 'normalizer_requant_mul'
            in node.attrs, 'normalizer_requant_div' in node.attrs, 'postattn_requant_mul' in node.attrs,
            'postattn_requant_div' in node.attrs, 'wo_requant_mul' in node.attrs, 'wo_requant_div' in node.attrs,
            'wq_requant_mul' in node.attrs, 'wq_requant_div' in node.attrs, 'wk_requant_mul' in node.attrs,
            'wk_requant_div' in node.attrs, 'wv_requant_mul' in node.attrs, 'wv_requant_div' in node.attrs, 'Delta'
            in node.attrs, 'eps' in node.attrs, 'act_type' in node.attrs, 'n_levels' in node.attrs, 'dim' in node.attrs,
            'dim_head' in node.attrs, 'heads' in node.attrs,
            len(node.inputs) == 11,
            len(node.outputs) == 1
        ])

        if ret:
            self.op_repr['preattn_requant_mul'] = int(node.attrs['preattn_requant_mul'].values.item())
            self.op_repr['preattn_requant_shift'] = int(node.attrs['preattn_requant_shift'].values.item())
            self.op_repr['preattn_requant_div'] = int(math.log2(int(node.attrs['preattn_requant_div'].values.item())))
            self.op_repr['normalizer_requant_mul'] = int(node.attrs['normalizer_requant_mul'].values.item())
            self.op_repr['normalizer_requant_shift'] = int(node.attrs['normalizer_requant_shift'].values.item())
            self.op_repr['normalizer_requant_div'] = int(
                math.log2(int(node.attrs['normalizer_requant_div'].values.item())))
            self.op_repr['postattn_requant_mul'] = int(node.attrs['postattn_requant_mul'].values.item())
            self.op_repr['postattn_requant_shift'] = int(node.attrs['postattn_requant_shift'].values.item())
            self.op_repr['postattn_requant_div'] = int(math.log2(int(node.attrs['postattn_requant_div'].values.item())))
            self.op_repr['wo_requant_mul'] = int(node.attrs['wo_requant_mul'].values.item())
            self.op_repr['wo_requant_shift'] = int(node.attrs['wo_requant_shift'].values.item())
            self.op_repr['wo_requant_div'] = int(math.log2(int(node.attrs['wo_requant_div'].values.item())))
            self.op_repr['wq_requant_mul'] = int(node.attrs['wq_requant_mul'].values.item())
            self.op_repr['wq_requant_shift'] = int(node.attrs['wq_requant_shift'].values.item())
            self.op_repr['wq_requant_div'] = int(math.log2(int(node.attrs['wq_requant_div'].values.item())))
            self.op_repr['wk_requant_mul'] = int(node.attrs['wk_requant_mul'].values.item())
            self.op_repr['wk_requant_shift'] = int(node.attrs['wk_requant_shift'].values.item())
            self.op_repr['wk_requant_div'] = int(math.log2(int(node.attrs['wk_requant_div'].values.item())))
            self.op_repr['wv_requant_mul'] = int(node.attrs['wv_requant_mul'].values.item())
            self.op_repr['wv_requant_shift'] = int(node.attrs['wv_requant_shift'].values.item())
            self.op_repr['wv_requant_div'] = int(math.log2(int(node.attrs['wv_requant_div'].values.item())))
            self.op_repr['Delta'] = int(self._unpack_const(node.attrs['Delta']))
            self.op_repr['eps'] = int(self._unpack_const(node.attrs['eps']))
            self.op_repr['act_type'] = int(self._unpack_const(node.attrs['act_type']))
            self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
            self.op_repr['dim'] = int(node.attrs['dim'].values.item())
            self.op_repr['dim_head'] = int(node.attrs['dim_head'].values.item())
            self.op_repr['heads'] = int(node.attrs['heads'].values.item())

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'v', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wv_weight', 'wv_bias', 'wo_weight',
            'wo_bias'
        ]
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['q_shape'] = ctxt.lookup(node.inputs[0].name).shape

        return ctxt, True


class CLCAParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all([
            'Delta' in node.attrs, 'eps' in node.attrs, 'eta' in node.attrs, 'act_type' in node.attrs, 'n_levels'
            in node.attrs, 'dim' in node.attrs, 'dim_head' in node.attrs, 'out_dim' in node.attrs, 'heads'
            in node.attrs,
            len(node.inputs) == 29,
            len(node.outputs) == 1
        ])

        if ret:
            self.op_repr['Delta'] = int(self._unpack_const(node.attrs['Delta']))
            self.op_repr['eps'] = int(self._unpack_const(node.attrs['eps']))
            self.op_repr['eta'] = int(self._unpack_const(node.attrs['eta']))
            self.op_repr['act_type'] = int(self._unpack_const(node.attrs['act_type']))
            self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
            self.op_repr['dim'] = int(node.attrs['dim'].values.item())
            self.op_repr['dim_head'] = int(node.attrs['dim_head'].values.item())
            self.op_repr['out_dim'] = int(node.attrs['out_dim'].values.item())
            self.op_repr['heads'] = int(node.attrs['heads'].values.item())

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wo_weight', 'wo_bias', 'wq_requant_mul',
            'wq_requant_add', 'wq_requant_div', 'wk_requant_mul', 'wk_requant_add', 'wk_requant_div', 'wv_requant_mul',
            'wv_requant_add', 'wv_requant_div', 'kdiv_requant_mul', 'kdiv_requant_add', 'kdiv_requant_div',
            'preattn_requant_mul', 'preattn_requant_add', 'preattn_requant_div', 'postattn_requant_mul',
            'postattn_requant_add', 'postattn_requant_div', 'wo_requant_mul', 'wo_requant_add', 'wo_requant_div'
        ]
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['input_size_Q'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['input_size_KV'] = np.prod(ctxt.lookup(node.inputs[1].name).shape)
        self.op_repr['q_shape'] = ctxt.lookup(node.inputs[0].name).shape
        self.op_repr['kv_shape'] = ctxt.lookup(node.inputs[1].name).shape

        return ctxt, True


class iLayerNormParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all(['D' in node.attrs, 'n_levels' in node.attrs, len(node.inputs) == 3, len(node.outputs) == 1])

        if ret:
            self.op_repr['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
            self.op_repr['log2D'] = int(math.log2(self._unpack_const(node.attrs['D'])))

        return ret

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

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all(['epsilon' in node.attrs, len(node.inputs) == 3, len(node.outputs) >= 1])

        if ret:
            self.op_repr['epsilon'] = node.attrs['epsilon']

        return ret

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

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all(['epsilon' in node.attrs, len(node.inputs) == 4, len(node.outputs) == 1])

        if ret:
            self.op_repr['epsilon'] = node.attrs['epsilon']

        return ret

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


class MatMulParser(NodeParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__()
        self.no_bias_hoisting = no_bias_hoisting

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all([len(node.inputs) >= 2, len(node.outputs) == 1])

        # Assign GEMM-like attributes to be able to reuse same kernel binding
        if ret:
            self.op_repr['alpha'] = 1
            self.op_repr['beta'] = 1
            self.op_repr['transB'] = 0
            self.op_repr['transA'] = 0

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ret = True

        inputs = ['A', 'B']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        # Store the input and output shapes in the operator representation
        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['A_shape'] = ctxt.lookup(node.inputs[0].name).shape
        self.op_repr['B_shape'] = ctxt.lookup(node.inputs[1].name).shape
        self.op_repr['data_out_shape'] = ctxt.lookup(node.outputs[0].name).shape

        # Store the matrix dimensions in the operator representation
        self.op_repr['M'] = ctxt.lookup(node.inputs[0].name).shape[(-2 + self.op_repr['transA'])]
        self.op_repr['N'] = ctxt.lookup(node.inputs[0].name).shape[(-1 - self.op_repr['transA'])]
        self.op_repr['O'] = ctxt.lookup(node.inputs[1].name).shape[(-1 - self.op_repr['transB'])]

        # SCHEREMO: Assert that reduction dimension is the same on both matrices
        ret = ret and (self.op_repr['N'] == ctxt.lookup(node.inputs[1].name).shape[-2 + self.op_repr['transB']])

        # Check if the batch dimensions are compatible
        self.op_repr['batch_A'] = np.prod(ctxt.lookup(node.inputs[0].name).shape[:-2])
        self.op_repr['batch_B'] = np.prod(ctxt.lookup(node.inputs[1].name).shape[:-2])

        self.op_repr['batch'] = max(self.op_repr['batch_A'], self.op_repr['batch_B'])

        assert (self.op_repr["batch_A"] == self.op_repr["batch_B"]) or (self.op_repr["batch_A"] == 1) or (
            self.op_repr["batch_B"] == 1
        ), "Incompatible dimensions for input matrices. Broadcasting not yet supported for dimensions larger than 1 on one of the inputs, or equal dimensions between the 2."

        # Create flags for same dimension between each input matrix and the final batch dimension
        self.op_repr['A_batched'] = (self.op_repr['batch'] == np.prod(ctxt.lookup(node.inputs[0].name).shape[:-2]))
        self.op_repr['W_batched'] = self.op_repr['B_batched'] = (self.op_repr['batch'] == np.prod(
            ctxt.lookup(node.inputs[1].name).shape[:-2]))

        return ctxt, ret


class RQMatMulParser(MatMulParser, RQSParserInterface):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)
        self.no_bias_hoisting = no_bias_hoisting

    def parse_node(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parse_node(self, node)
        ret_matmul = MatMulParser.parse_node(self, node)

        ret = all([
            ret_rqs == True,
            ret_matmul == True,
            len(node.inputs) == 4,
            len(node.outputs) == 1,
        ])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['A', 'B', 'add', 'mul']
            outputs = ['data_out']

            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
            for idx, output_node in enumerate(node.outputs):
                self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        return new_ctxt, ret


# This parser combines Matmul nodes and GEMM nodes to the more general GEMM nodes
class GEMMParser(MatMulParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all([
            len(node.inputs) >= 2,
            len(node.outputs) == 1,
        ])

        # This is a GEMM node:
        if ret:

            if 'alpha' in node.attrs:
                self.op_repr['alpha'] = node.attrs['alpha']
            else:
                self.op_repr['alpha'] = 1

            if 'beta' in node.attrs:
                self.op_repr['beta'] = node.attrs['beta']
            else:
                self.op_repr['beta'] = 1

            if 'transA' in node.attrs:
                self.op_repr['transA'] = node.attrs['transA']
            else:
                self.op_repr['transA'] = 0

            if 'transB' in node.attrs:
                self.op_repr['transB'] = node.attrs['transB']
            else:
                self.op_repr['transB'] = 0

            if len(node.inputs) == 2 and not self.no_bias_hoisting:
                c = gs.Constant(f"{node.name}_C", np.zeros((1,)))
                node.inputs.append(c)

            return True
        # This might be a matmul node -> Cast up
        else:
            return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        # We are a true GEMM
        if ret:
            inputs = ['A', 'B']
            outputs = ['data_out']

            for idx, input_node in enumerate(node.inputs):
                if idx < len(inputs):
                    self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
            for idx, output_node in enumerate(node.outputs):
                self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

            if len(node.inputs) == 3:
                # Compute bias name and shape if present in the inputs
                self.op_repr['C'] = new_ctxt.lookup(node.inputs[2].name).name
                self.op_repr['C_shape'] = new_ctxt.lookup(node.inputs[2].name).shape

                # Create flag for same dimension between bias matrix and the final batch dimension
                self.op_repr['C_batched'] = (self.op_repr['batch'] == np.prod(
                    new_ctxt.lookup(node.inputs[2].name).shape[:-2]))

            self.op_repr['size'] = np.prod(new_ctxt.lookup(node.inputs[0].name).shape)

        return new_ctxt, ret


class RQGEMMParser(GEMMParser, RQSParserInterface):

    def __init__(self, no_bias_hoisting = True):
        self.no_bias_hoisting = no_bias_hoisting
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parse_node(self, node)
        ret_matmul = GEMMParser.parse_node(self, node)

        ret = all([
            ret_rqs == True,
            ret_matmul == True,
            len(node.inputs) == 5,
            len(node.outputs) == 1,
        ])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        # We are a true GEMM
        if ret:
            inputs = ['A', 'B', 'C', 'add', 'mul']
            outputs = ['data_out']

            for idx, input_node in enumerate(node.inputs):
                if idx < len(inputs):
                    self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
            for idx, output_node in enumerate(node.outputs):
                self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

            if len(node.inputs) == 5:
                self.op_repr['C'] = new_ctxt.lookup(node.inputs[2].name).name
            elif not self.no_bias_hoisting:
                values = np.zeros((1))
                zero_tensor = gs.Constant(f'{node.name}_C_Tensor', values = values)
                new_ctxt.hoist_constant(zero_tensor)
                self.op_repr['C'] = f'{node.name}_C_Tensor'

        return new_ctxt, ret


class DummyParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = []
        outputs = []
        for i in node.inputs:
            inputs.append(ctxt.lookup(i.name))
        for i in node.outputs:
            outputs.append(ctxt.lookup(i.name))

        self.op_repr['data_in'] = inputs[0].name
        self.op_repr['data_out'] = outputs[0].name
        self.op_repr['size'] = np.prod(inputs[0].shape)

        return ctxt, True


class IntegerDivParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([
            len(node.inputs) >= 2,
            len(node.outputs) == 1,
            'Delta' in node.attrs,
            'eps' in node.attrs,
            'eta' in node.attrs,
        ])

        if ret:
            self.op_repr['Delta'] = node.attrs['Delta']
            self.op_repr['eps'] = node.attrs['eps']
            self.op_repr['eta'] = node.attrs['eta']

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ["A", "B"]
        outputs = ["C"]
        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['sizeA'] = np.prod(ctxt.lookup(self.op_repr['A']).shape)
        self.op_repr['sizeB'] = np.prod(ctxt.lookup(self.op_repr['B']).shape)

        for idx, (a, b) in enumerate(zip(ctxt.lookup(self.op_repr['A']).shape, ctxt.lookup(self.op_repr['B']).shape)):
            if a != b:
                self.op_repr['nomStep'] = np.prod(ctxt.lookup(self.op_repr['A']).shape[idx:])
                self.op_repr['denomStep'] = np.prod(ctxt.lookup(self.op_repr['B']).shape[idx:])
                break

        return ctxt, True


class PowParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        return node.op == 'Pow' and len(node.inputs) == 2 and len(node.outputs) == 1

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        # Lookup both inputs (data and exponent)
        data_in = ctxt.lookup(node.inputs[0].name)
        exponent_tensor = ctxt.lookup(node.inputs[1].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.op_repr['data_in'] = data_in.name
        self.op_repr['exponent'] = exponent_tensor.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = int(np.prod(data_in.shape))

        return ctxt, True


class DivParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = ["A", "B"]
        outputs = ["C"]
        for idx, input_node in enumerate(node.inputs):
            if idx < len(inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['size'] = np.prod(ctxt.lookup(self.op_repr['A']).shape)

        return ctxt, True


class RQIntegerDivParser(IntegerDivParser, RQSParserInterface):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        ret = RQSParserInterface.parse_node(self, node)

        if ret:
            ret = IntegerDivParser.parse_node(self, node)

        well_formed = all([
            len(node.inputs) == 5,
        ])

        if ret:
            return well_formed

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        inputs = ["A", "B", "requant_mul", "requant_add", "requant_div"]
        outputs = ["C"]
        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        return new_ctxt, ret


class DebugParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 1, len(node.outputs) == 1],)

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)

        well_formed = False
        if len(data_in.shape) == 4:
            well_formed = True
            self.op_repr['batch'] = data_in.shape[0]
            if channels_first:
                self.op_repr['dim_im_in_ch'] = data_in.shape[1]
                self.op_repr['dim_im_in_x'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[3]
                self.op_repr['dim_im_out_ch'] = data_out.shape[1]
                self.op_repr['dim_im_out_x'] = data_out.shape[2]
                self.op_repr['dim_im_out_y'] = data_out.shape[3]
            else:
                self.op_repr['dim_im_in_x'] = data_in.shape[1]
                self.op_repr['dim_im_in_y'] = data_in.shape[2]
                self.op_repr['dim_im_in_ch'] = data_in.shape[3]
                self.op_repr['dim_im_out_x'] = data_out.shape[1]
                self.op_repr['dim_im_out_y'] = data_out.shape[2]
                self.op_repr['dim_im_out_ch'] = data_out.shape[3]

        if len(data_in.shape) == 3:
            well_formed = True
            self.op_repr['batch'] = data_in.shape[0]
            self.op_repr['dim_im_in_ch'] = 1
            self.op_repr['dim_im_in_x'] = data_in.shape[1]
            self.op_repr['dim_im_in_y'] = data_in.shape[2]
            self.op_repr['dim_im_out_ch'] = 1
            self.op_repr['dim_im_out_x'] = data_out.shape[1]
            self.op_repr['dim_im_out_y'] = data_out.shape[2]

        if len(data_in.shape) == 2:
            well_formed = True
            self.op_repr['batch'] = data_in.shape[0]
            self.op_repr['dim_im_in_x'] = 1
            self.op_repr['dim_im_out_x'] = 1
            self.op_repr['dim_im_in_ch'] = 1
            self.op_repr['dim_im_out_ch'] = 1
            self.op_repr['dim_im_in_y'] = data_in.shape[1]
            self.op_repr['dim_im_out_y'] = data_out.shape[1]

        return ctxt, well_formed


class RQAddParser(AddParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        ret = all([
            'rqs1_mul' in node.attrs,
            'rqs1_add' in node.attrs,
            'rqs1_div' in node.attrs,
            'rqs1_signed' in node.attrs,
            any(['rqs1_n_levels' in node.attrs, 'rqs1_n_levels_out' in node.attrs]),
            'rqs2_mul' in node.attrs,
            'rqs2_add' in node.attrs,
            'rqs2_div' in node.attrs,
            'rqs2_signed' in node.attrs,
            any(['rqs2_n_levels' in node.attrs, 'rqs2_n_levels_out' in node.attrs]),
            'rqsOut_mul' in node.attrs,
            'rqsOut_add' in node.attrs,
            'rqsOut_div' in node.attrs,
            'rqsOut_signed' in node.attrs,
            any(['rqsOut_n_levels' in node.attrs, 'rqsOut_n_levels_out' in node.attrs]),
        ])

        if ret:
            if 'rqs1_n_levels' in node.attrs:
                self.op_repr['rqs1_n_levels'] = int(node.attrs['rqs1_n_levels'].values.item())
            else:
                self.op_repr['rqs1_n_levels'] = int(node.attrs['rqs1_n_levels_out'].values.item())
            self.op_repr['rqs1_mul'] = int(self._unpack_const(node.attrs['rqs1_mul']))
            self.op_repr['rqs1_add'] = int(self._unpack_const(node.attrs['rqs1_add']))
            self.op_repr['rqs1_signed'] = int(node.attrs['rqs1_signed'].values.item())
            self.op_repr['rqs1_log2D'] = int(math.log2(node.attrs['rqs1_div'].values))

            if 'rqs2_n_levels' in node.attrs:
                self.op_repr['rqs2_n_levels'] = int(node.attrs['rqs2_n_levels'].values.item())
            else:
                self.op_repr['rqs2_n_levels'] = int(node.attrs['rqs2_n_levels_out'].values.item())
            self.op_repr['rqs2_mul'] = int(self._unpack_const(node.attrs['rqs2_mul']))
            self.op_repr['rqs2_add'] = int(self._unpack_const(node.attrs['rqs2_add']))
            self.op_repr['rqs2_signed'] = int(node.attrs['rqs2_signed'].values.item())
            self.op_repr['rqs2_log2D'] = int(math.log2(node.attrs['rqs2_div'].values))

            if 'rqsOut_n_levels' in node.attrs:
                self.op_repr['rqsOut_n_levels'] = int(node.attrs['rqsOut_n_levels'].values.item())
            else:
                self.op_repr['rqsOut_n_levels'] = int(node.attrs['rqsOut_n_levels_out'].values.item())
            self.op_repr['rqsOut_mul'] = int(self._unpack_const(node.attrs['rqsOut_mul']))
            self.op_repr['rqsOut_add'] = int(self._unpack_const(node.attrs['rqsOut_add']))
            self.op_repr['rqsOut_signed'] = int(node.attrs['rqsOut_signed'].values.item())
            self.op_repr['rqsOut_log2D'] = int(math.log2(node.attrs['rqsOut_div'].values))

        return ret


class QuantParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        ret = all([
            'scale' in node.attrs, 'zero_point' in node.attrs, 'bit_width' in node.attrs,
            len(node.inputs) == 1,
            len(node.outputs) == 1
        ])

        if ret:
            self.op_repr['scale'] = float(self._unpack_const(node.attrs['scale']))
            self.op_repr['zero_point'] = float(self._unpack_const(node.attrs['zero_point']))
            self.op_repr['bit_width'] = int(self._unpack_const(node.attrs['bit_width']))

            # Handle optional signed attribute
            if 'signed' in node.attrs:
                self.op_repr['signed'] = bool(node.attrs['signed'])
            else:
                self.op_repr['signed'] = True  # Default to signed

            # Calculate min and max values based on bit_width and signed
            bit_width_int = self.op_repr['bit_width']
            if self.op_repr['signed']:
                self.op_repr['min_val'] = -(2**(bit_width_int - 1))
                self.op_repr['max_val'] = (2**(bit_width_int - 1)) - 1
            else:
                self.op_repr['min_val'] = 0
                self.op_repr['max_val'] = (2**bit_width_int) - 1

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)

        return ctxt, True


class DequantParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:
        ret = all([
            'scale' in node.attrs, 'zero_point' in node.attrs, 'bit_width' in node.attrs,
            len(node.inputs) == 1,
            len(node.outputs) == 1
        ])

        if ret:
            self.op_repr['scale'] = float(self._unpack_const(node.attrs['scale']))
            self.op_repr['zero_point'] = float(self._unpack_const(node.attrs['zero_point']))
            self.op_repr['bit_width'] = int(self._unpack_const(node.attrs['bit_width']))

            self.op_repr['signed'] = bool(node.attrs['signed'])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)

        return ctxt, True


class SoftmaxCrossEntropyLossParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        logits = ctxt.lookup(node.inputs[0].name)
        labels = ctxt.lookup(node.inputs[1].name)
        log_prob = ctxt.lookup(node.outputs[0].name)
        self.op_repr['logits'] = logits.name
        self.op_repr['labels'] = labels.name
        self.op_repr['log_prob'] = log_prob.name
        self.op_repr['batch'] = logits.shape[0]
        self.op_repr['num_classes'] = logits.shape[1]

        return ctxt, True


class SoftmaxCrossEntropyLossGradParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        log_prob = ctxt.lookup(node.inputs[0].name)
        labels = ctxt.lookup(node.inputs[1].name)
        grad = ctxt.lookup(node.outputs[0].name)

        self.op_repr['log_prob'] = log_prob.name
        self.op_repr['labels'] = labels.name
        self.op_repr['grad'] = grad.name
        self.op_repr['batch'] = log_prob.shape[0]  # RW: used for tiling
        self.op_repr['total_batch'] = log_prob.shape[0]  # RW: total batch num for normalization
        self.op_repr['num_classes'] = log_prob.shape[1]

        return ctxt, True


class SGDParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1, 'lr' in node.attrs])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        weight = ctxt.lookup(node.inputs[0].name)
        grad = ctxt.lookup(node.inputs[1].name)
        weight_updated = ctxt.lookup(node.outputs[0].name)

        self.op_repr['weight'] = weight.name
        self.op_repr['grad'] = grad.name
        self.op_repr['weight_updated'] = weight_updated.name
        self.op_repr['size'] = np.prod(weight.shape)
        self.op_repr['lr'] = node.attrs['lr']

        return ctxt, True


class BatchNormParser(NodeParser):

    def __init__(self):
        super().__init__()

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


class ConvTransposeParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        if not all(
            [node.op == 'ConvTranspose',
             len(node.inputs) >= 2 and len(node.inputs) <= 3,
             len(node.outputs) == 1]):
            return False

        # Extract ONNX attributes with defaults
        auto_pad: str = node.attrs.get('auto_pad', 'NOTSET')
        group: int = node.attrs.get('group', 1)

        if not all([
                auto_pad in ('NOTSET', 'SAME_UPPER', 'SAME_LOWER', 'VALID'),
                group >= 1,
        ]):
            return False

        self.op_repr['auto_pad'] = auto_pad
        self.op_repr['group'] = group

        self.op_repr['dilations'] = node.attrs.get('dilations', None)  # default: ones
        self.op_repr['kernel_shape'] = node.attrs.get('kernel_shape', None)  # default from weights
        self.op_repr['output_padding'] = node.attrs.get('output_padding', None)  # default: zeros
        self.op_repr['output_shape'] = node.attrs.get('output_shape', None)  # overwrite pads
        self.op_repr['pads'] = node.attrs.get('pads', None)  # default: zeros
        self.op_repr['strides'] = node.attrs.get('strides', None)  # default: ones

        self.op_repr['nodeOp'] = node.op
        self.op_repr['nodeName'] = node.name

        return True

    def parse_node_ctxt(self, ctxt: NetworkContext, node: gs.Node, channels_first: bool = True):

        rep = self.op_repr

        # inputs/outputs
        data_in: VariableBuffer = ctxt.lookup(node.inputs[0].name)
        weight: ConstantBuffer = ctxt.lookup(node.inputs[1].name)
        data_out: VariableBuffer = ctxt.lookup(node.outputs[0].name)

        # check inputs/outputs
        if not all([
                len(data_in.shape) == len(data_out.shape) == len(weight.shape),  # same ndims
                all(s > 0 for s in data_in.shape),  # no empty dim
                all(s > 0 for s in weight.shape),  # no empty dim
                all(s > 0 for s in data_out.shape),  # no empty dim
                data_in.shape[0] == data_out.shape[0],  # same batch size
                len(data_in.shape) > 2,  # at least batch, channels/feature_maps, one spatial dim
        ]):
            return ctxt, False

        # retrieve info from inputs/outputs
        batch_size, channels = data_in.shape[:2]
        input_shape = data_in.shape[2:]  # spatial input shape
        output_shape = data_out.shape[2:]  # spatial output shape

        spatial_dims = len(input_shape)

        kernel_shape = list(weight.shape[2:])
        feature_maps = weight.shape[1] * rep['group']  # input channels
        if not all([
                channels % rep['group'] == 0,
                weight.shape[0] == channels,
                data_out.shape[1] == feature_maps,
        ]):
            return ctxt, False

        # optional inputs
        rep['bias'] = 'NULL'
        has_bias = len(node.inputs) == 3 and bool(node.inputs[2].name)
        if has_bias:
            bias: ConstantBuffer = ctxt.lookup(node.inputs[2].name)
            if not (len(bias.shape) == 1 and bias.shape[0] == feature_maps):
                return ctxt, False
            rep['bias'] = bias.name

        # attributes with possible inconsistences
        kernel_shape_attr: list[int] = rep['kernel_shape'] or kernel_shape
        output_shape_attr: list[int] = rep['output_shape'] or output_shape
        # check possible inconsistences
        if not all([
                kernel_shape_attr == kernel_shape,
                output_shape_attr == output_shape,
        ]):
            return ctxt, False

        # other attributes
        dilations: list[int] = rep['dilations'] or [1] * spatial_dims
        output_padding: list[int] = rep['output_padding'] or [0] * spatial_dims
        strides: list[int] = rep['strides'] or [1] * spatial_dims

        # auto_pad may lead to overwrite pads
        if rep['auto_pad'] == 'NOTSET':
            pads: list[int] = rep['pads'] or [0] * (2 * spatial_dims)
        elif rep['auto_pad'] == 'VALID':
            pads = [0] * (2 * spatial_dims)
        else:  # SAME_UPPER, SAME_LOWER
            starts = [0] * spatial_dims
            ends = [0] * spatial_dims
            for i in range(spatial_dims):
                total_padding = (strides[i] * (input_shape[i] - 1) + output_padding[i] +
                                 ((kernel_shape[i] - 1) * dilations[i] + 1) - output_shape[i])
                half = total_padding // 2
                if rep['auto_pad'] == 'SAME_UPPER':
                    starts[i] = half
                    ends[i] = total_padding - half
                else:  # SAME_LOWER
                    ends[i] = half
                    starts[i] = total_padding - half
            pads = starts + ends

        # check other attributes
        if not all([
                len(dilations) == spatial_dims,
                len(output_padding) == spatial_dims,
                len(pads) == 2 * spatial_dims,
                len(strides) == spatial_dims,
                all(d > 0 for d in dilations),
                all(p >= 0 for p in output_padding),
                all(p >= 0 for p in pads),
                all(s > 0 for s in strides),
        ]):
            return ctxt, False

        # fill operatorRepresentation
        rep['data_in'] = data_in.name
        rep['weight'] = weight.name
        rep['data_out'] = data_out.name
        rep['has_bias'] = int(has_bias)

        rep['kernel_shape'] = kernel_shape
        rep['output_shape'] = output_shape
        rep['pads'] = pads
        rep['strides'] = strides
        rep['dilations'] = dilations
        rep['output_padding'] = output_padding

        rep['batch_size'] = batch_size
        rep['channels'] = channels
        rep['feature_maps'] = feature_maps
        rep['input_shape'] = input_shape

        return ctxt, True


class ConvTranspose1DParser(ConvTransposeParser):

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return ctxt, False

        rep = self.op_repr
        spatial_dims = len(rep['kernel_shape'])
        if spatial_dims != 1:
            return ctxt, False

        # ConvTranspose1d_fp32 has no begin padding, dilation or group arguments. End padding and output_padding
        # are applied through the output length.
        if not all([rep['pads'][0] == 0, rep['dilations'][0] == 1, rep['group'] == 1]):
            return ctxt, False

        rep['input_length'], = rep['input_shape']
        rep['output_length'], = rep['output_shape']
        rep['kernel_length'], = rep['kernel_shape']
        rep['stride'], = rep['strides']

        return ctxt, True


class ConvTranspose2DParser(ConvTransposeParser):

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return ctxt, False

        rep = self.op_repr
        spatial_dims = len(rep['kernel_shape'])
        if spatial_dims != 2:
            return ctxt, False

        rep['input_height'], rep['input_width'] = rep['input_shape']
        rep['output_height'], rep['output_width'] = rep['output_shape']
        rep['kernel_height'], rep['kernel_width'] = rep['kernel_shape']
        rep['stride_h'], rep['stride_w'] = rep['strides']
        rep['dilation_h'], rep['dilation_w'] = rep['dilations']
        # Only the begin pads are passed to the kernel: end pads and output_padding are applied through the
        # output shape, so asymmetric pads are supported.
        rep['pad_top'], rep['pad_left'] = rep['pads'][:2]

        return ctxt, True


class SqrtParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Sqrt'


class CeilParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Ceil'


class FloorParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Floor'


class ClipParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        # Clip allows 1–3 inputs (optional min/max constants), so we can't use super()
        if node.op != 'Clip' \
            or len(node.outputs) != 1 \
            or (not (1 <= len(node.inputs) <= 3)):
            return False
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt, ok = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ok:
            return ctxt, False

        # defaults when optional inputs are omitted
        self.op_repr['min_val'] = -np.finfo(np.float32).max
        self.op_repr['max_val'] = np.finfo(np.float32).max

        # override defaults when min_val and max_val are available
        if len(node.inputs) > 1:
            if isinstance(node.inputs[1], gs.Constant):  # constant: just read it
                self.op_repr['min_val'] = float(node.inputs[1].values.item())
            else:  # variable: get name from context
                self.op_repr['min_val'] = ctxt.lookup(node.inputs[1].name).name
        if len(node.inputs) > 2:
            if isinstance(node.inputs[2], gs.Constant):  # constant: just read it
                self.op_repr['max_val'] = float(node.inputs[2].values.item())
            else:  # variable: get name from context
                self.op_repr['max_val'] = ctxt.lookup(node.inputs[2].name).name

        return ctxt, True


class ExpParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Exp'


class TanhParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Tanh'


class SigmoidParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Sigmoid'


class SwishParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not (super().parse_node(node) and node.op == 'Swish'):
            return False
        self.op_repr['alpha'] = node.attrs.get('alpha', 1.0)
        return True


class HardSigmoidParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not (super().parse_node(node) and node.op == 'HardSigmoid'):
            return False
        self.op_repr['alpha'] = node.attrs.get('alpha', 0.2)
        self.op_repr['beta'] = node.attrs.get('beta', 0.5)
        return True


class HardSwishParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'HardSwish'


class EluParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not (super().parse_node(node) and node.op == 'Elu'):
            return False
        self.op_repr['alpha'] = node.attrs.get('alpha', 1.0)
        return True


class SeluParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not (super().parse_node(node) and node.op == 'Selu'):
            return False
        self.op_repr['alpha'] = node.attrs.get('alpha', 1.67326319217681884765625)
        self.op_repr['gamma'] = node.attrs.get('gamma', 1.05070102214813232421875)
        return True


class LeakyReluParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not (super().parse_node(node) and node.op == 'LeakyRelu'):
            return False
        self.op_repr['alpha'] = node.attrs.get('alpha', 0.01)
        return True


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
        self.op_repr['data_in'] = data_in.name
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


class AveragePoolParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                node.op == 'AveragePool',
                len(node.inputs) == 1,
                len(node.outputs) == 1,
                'kernel_shape' in node.attrs,
        ]):
            return False

        kernel_shape = node.attrs['kernel_shape']
        spatial_ndim = len(kernel_shape)

        auto_pad = node.attrs.get('auto_pad', 'NOTSET')
        ceil_mode = node.attrs.get('ceil_mode', 0)
        count_include_pad = node.attrs.get('count_include_pad', 0)
        dilations = node.attrs.get('dilations', (1,) * spatial_ndim)
        strides = node.attrs.get('strides', (1,) * spatial_ndim)
        pads = node.attrs.get('pads', (0,) * (2 * spatial_ndim))

        if not all([
                auto_pad == 'NOTSET',  # TODO: implement other values
                ceil_mode == 0,  # TODO: implement other values
                count_include_pad == 0,  # TODO: implement other values
                all([d == 1 for d in dilations]),  # TODO: implement other values
                len(dilations) == spatial_ndim,
                len(strides) == spatial_ndim,
                len(pads) == 2 * spatial_ndim,
                all([s > 0 for s in strides]),
        ]):
            return False

        self.op_repr['kernel_shape'] = kernel_shape
        self.op_repr['auto_pad'] = auto_pad
        self.op_repr['ceil_mode'] = ceil_mode
        self.op_repr['count_include_pad'] = count_include_pad
        self.op_repr['dilations'] = dilations
        self.op_repr['strides'] = strides
        self.op_repr['pads'] = pads

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name

        self.op_repr['batch_size'] = data_in.shape[0]
        self.op_repr['num_channels'] = data_in.shape[1]
        self.op_repr['data_out_size'] = int(np.prod(data_out.shape))

        spatial_shape = data_in.shape[2:]
        if len(self.op_repr['kernel_shape']) != len(spatial_shape):
            return ctxt, False

        if len(spatial_shape) == 1:
            self.op_repr['length'] = spatial_shape[0]
        elif len(spatial_shape) == 2:
            self.op_repr['height'] = spatial_shape[0]
            self.op_repr['width'] = spatial_shape[1]
        else:
            return ctxt, False

        return ctxt, True


class AveragePool1DParser(AveragePoolParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and len(node.attrs['kernel_shape']) == 1


class AveragePool2DParser(AveragePoolParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and len(node.attrs['kernel_shape']) == 2


class GlobalPoolParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        return len(node.inputs) == 1 and len(node.outputs) == 1

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['batch_size'] = data_in.shape[0]
        self.op_repr['num_channels'] = data_in.shape[1]
        self.op_repr['spatial_size'] = np.prod(data_in.shape[2:])

        return ctxt, True


class GlobalAveragePoolParser(GlobalPoolParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'GlobalAveragePool'


class GlobalMaxPoolParser(GlobalPoolParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'GlobalMaxPool'


class ScatterParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                node.op == 'Scatter' or node.op == 'ScatterElements',
                len(node.inputs) == 3,
                len(node.outputs) == 1,
        ]):
            return False

        axis = node.attrs.get('axis', 0)
        reduction = node.attrs.get('reduction', 'none')

        if reduction not in ('none', 'add', 'mul', 'max', 'min'):
            return False

        self.op_repr['axis'] = axis
        self.op_repr['reduction'] = reduction

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        indices = ctxt.lookup(node.inputs[1].name)
        updates = ctxt.lookup(node.inputs[2].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        ndim = len(data_in.shape)
        axis = int(self.op_repr['axis'])
        if axis < 0:
            axis += ndim
        if not all([
                0 <= axis < ndim,
                list(data_out.shape) == list(data_in.shape),
                list(updates.shape) == list(indices.shape),
        ]):
            return ctxt, False

        self.op_repr['data_in'] = data_in.name
        self.op_repr['indices'] = indices.name
        self.op_repr['updates'] = updates.name
        self.op_repr['data_out'] = data_out.name

        self.op_repr['ndim'] = ndim
        self.op_repr['data_shape'] = list(data_in.shape)
        self.op_repr['indices_shape'] = list(indices.shape)

        return ctxt, True


class Col2ImParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([node.op == 'Col2Im', len(node.inputs) == 3, len(node.outputs) == 1]):
            return False

        # Deeploy is a static ahead-of-time code generator: shape tensors that
        # appear as C compound literals in the emitted code must be known at
        # parse time.
        # image_shape / block_shape are therefore assumed to be constant and
        # are not supported as variables
        if not isinstance(node.inputs[1], gs.Constant) or not isinstance(node.inputs[2], gs.Constant):
            return False

        image_shape = node.inputs[1].values.astype(int).tolist()
        block_shape = node.inputs[2].values.astype(int).tolist()
        spatial_dims = len(image_shape)

        if spatial_dims <= 0:
            return False

        dilations = list(node.attrs.get('dilations', [1] * spatial_dims))
        pads = list(node.attrs.get('pads', [0] * (2 * spatial_dims)))
        strides = list(node.attrs.get('strides', [1] * spatial_dims))

        if not all([
                len(dilations) == spatial_dims,
                len(pads) == 2 * spatial_dims,
                len(strides) == spatial_dims,
                all(s > 0 for s in image_shape),
                all(s > 0 for s in block_shape),
                all(d > 0 for d in dilations),
                all(p >= 0 for p in pads),
                all(s > 0 for s in strides),
        ]):
            return False

        col_dims = [(image_shape[p] + pads[p] + pads[p + spatial_dims] - dilations[p] *
                     (block_shape[p] - 1) - 1) // strides[p] + 1 for p in range(spatial_dims)]
        if any(d <= 0 for d in col_dims):
            return False

        self.op_repr['col_dims'] = col_dims
        self.op_repr['image_shape'] = image_shape
        self.op_repr['block_shape'] = block_shape
        self.op_repr['spatial_dims'] = spatial_dims
        self.op_repr['dilations'] = dilations
        self.op_repr['pads'] = pads
        self.op_repr['strides'] = strides

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in: VariableBuffer = ctxt.lookup(node.inputs[0].name)
        data_out: VariableBuffer = ctxt.lookup(node.outputs[0].name)

        image_shape: list = self.op_repr['image_shape']
        block_shape: list = self.op_repr['block_shape']
        col_dims: list = self.op_repr['col_dims']

        if len(data_in.shape) != 3 or len(data_out.shape) != 2 + len(image_shape):
            return ctxt, False

        n, c = data_out.shape[0], data_out.shape[1]
        block_volume = int(np.prod(block_shape))
        l = int(np.prod(col_dims))

        if list(data_in.shape) != [n, c * block_volume, l]:
            return ctxt, False

        if list(data_out.shape) != [n, c] + image_shape:
            return ctxt, False

        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['batch_size'] = n
        self.op_repr['channels'] = c

        return ctxt, True


class ResizeParser(NodeParser):

    @staticmethod
    def _is_empty(tensor: gs.Variable | gs.Constant | None) -> bool:
        if tensor is None:
            return True
        if isinstance(tensor, gs.Constant):
            return tensor.values.size <= 0
        if isinstance(tensor, gs.Variable):
            return tensor.shape is None
        return True

    def parse_node(self, node: gs.Node) -> bool:

        if not all([node.op == 'Resize', len(node.inputs) >= 1, len(node.outputs) == 1]):
            return False

        antialias = node.attrs.get('antialias', 0)
        axes = node.attrs.get('axes', None)  # None -> all axes
        coord_mode = node.attrs.get('coordinate_transformation_mode', 'half_pixel')
        cubic_coeff_a = node.attrs.get('cubic_coeff_a', -0.75)
        exclude_outside = node.attrs.get('exclude_outside', 0)
        extrapolation_value = node.attrs.get('extrapolation_value', 0.0)
        keep_aspect_ratio_policy = node.attrs.get('keep_aspect_ratio_policy', 'stretch')
        mode = node.attrs.get('mode', 'nearest')
        nearest_mode = node.attrs.get('nearest_mode', 'round_prefer_floor')

        if not all([
                coord_mode in ('half_pixel', 'half_pixel_symmetric', 'pytorch_half_pixel', 'align_corners',
                               'asymmetric', 'tf_crop_and_resize'),
                keep_aspect_ratio_policy in ('stretch', 'not_larger', 'not_smaller'),
                mode in ('nearest', 'linear', 'cubic'),
                nearest_mode in ('floor', 'ceil', 'round_prefer_floor', 'round_prefer_ceil'),
        ]):
            return False

        self.op_repr['antialias'] = antialias
        self.op_repr['axes'] = axes
        self.op_repr['coord_mode'] = coord_mode
        self.op_repr['cubic_coeff_a'] = cubic_coeff_a
        self.op_repr['exclude_outside'] = exclude_outside
        self.op_repr['extrapolation_value'] = extrapolation_value
        self.op_repr['keep_aspect_ratio_policy'] = keep_aspect_ratio_policy
        self.op_repr['mode'] = mode
        self.op_repr['nearest_mode'] = nearest_mode

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in: VariableBuffer = ctxt.lookup(node.inputs[0].name)
        data_out: VariableBuffer = ctxt.lookup(node.outputs[0].name)

        if not all([
                len(data_in.shape) == len(data_out.shape),  # same ndims
                all(s > 0 for s in data_in.shape),  # no empty dim
                all(s > 0 for s in data_out.shape),  # no empty dim
                len(data_in.shape) > 2,  # at least batch, channels, one spatial dim
                data_in.shape[:2] == data_out.shape[:2],  # batch_size and channels are unchanged
        ]):
            return ctxt, False

        roi: gs.Variable | gs.Constant | None = node.inputs[1] if len(node.inputs) > 1 else None
        scales: gs.Constant | None = node.inputs[2] if len(node.inputs) > 2 else None
        sizes: gs.Constant | None = node.inputs[3] if len(node.inputs) > 3 else None

        has_scales = not self._is_empty(scales)
        has_sizes = not self._is_empty(sizes)

        if any([
                # ONNX requires exactly one of scales / sizes to be non-empty
                has_scales and has_sizes,
            (not has_scales) and (not has_sizes),
                # scales and sizes assumed constants otherwise output shape
                # cannot be inferred at parsing time
                has_scales and not isinstance(scales, gs.Constant),
                has_sizes and not isinstance(sizes, gs.Constant),
        ]):
            return ctxt, False

        if not self._is_empty(roi):
            if isinstance(roi, gs.Constant):
                _roi = roi.values.tolist()
            elif isinstance(roi, gs.Variable):
                _roi = ctxt.lookup(roi.name).name
            else:
                return ctxt, False
        else:
            _roi = None

        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['batch_size'] = data_in.shape[0]
        self.op_repr['channels'] = data_in.shape[1]
        self.op_repr['spatial_dims'] = len(data_in.shape[2:])
        self.op_repr['input_shape'] = list(data_in.shape[2:])
        self.op_repr['output_shape'] = list(data_out.shape[2:])
        self.op_repr['roi'] = _roi
        self.op_repr['scales'] = scales.values.tolist() if has_scales else None
        self.op_repr['sizes'] = sizes.values.tolist() if has_sizes else None

        return ctxt, True


class GenericMaxPool2DParser(MaxPool2DParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([all([pad == 0 for pad in self.op_repr['pads']]), self.op_repr['ceil_mode'] == 0],)

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        return new_ctxt, ret


class GenericConv1DParser(Conv1DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)

        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['group'] == 1,
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                self.op_repr['pads'][0] == 0,
                all([coeff == 1 for coeff in self.op_repr['dilations']]),
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) > 2:
                inputs.append("bias")
                self.op_repr["has_bias"] = 1
            else:
                self.op_repr["has_bias"] = 0
                self.op_repr["bias"] = "NULL"

            for idx, input_node in enumerate(node.inputs):
                if idx >= len(inputs):
                    raise IndexError(
                        f"Index {idx} out of range for inputs of length {len(inputs)} in node {input_node.name}")

                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            return new_ctxt, True

        return ctxt, False


class GenericDWConv1DParser(Conv1DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)

        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                self.op_repr['pads'][0] == 0,
                all([coeff == 1 for coeff in self.op_repr['dilations']]),
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            if self.op_repr['group'] == self.op_repr['ch_im_in']:
                return new_ctxt, True

        return ctxt, False


class GenericConv2DParser(Conv2DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)

        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['group'] == 1,
                self.op_repr['pads'][0] == self.op_repr['pads'][2],
                self.op_repr['pads'][1] == self.op_repr['pads'][3],
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                self.op_repr['pads'][0] == 0,
                all([coeff == 1 for coeff in self.op_repr['dilations']]),
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) > 2:
                inputs.append("bias")
                self.op_repr["has_bias"] = "true"
            else:
                self.op_repr["has_bias"] = "false"
                self.op_repr["bias"] = "NULL"

            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            return new_ctxt, True
        else:
            return ctxt, False


class GenericDWConv2DParser(Conv2DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)

        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['pads'][0] == self.op_repr['pads'][2],
                self.op_repr['pads'][1] == self.op_repr['pads'][3],
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                self.op_repr['pads'][0] == 0,
                all([coeff == 1 for coeff in self.op_repr['dilations']]),
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) > 2:
                inputs.append("bias")
                self.op_repr["has_bias"] = "true"
            else:
                self.op_repr["has_bias"] = "false"
                self.op_repr["bias"] = "NULL"

            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            if self.op_repr['group'] == self.op_repr['ch_im_in']:
                return new_ctxt, True

        return ctxt, False


class GenericGEMMParser(GEMMParser):

    def __init__(self, no_bias_hoisting = False):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if ret:
            # Try to scale A offline if possible, else fail
            if not self.op_repr['alpha'].is_integer():
                name_a = self.op_repr['A']
                if new_ctxt.is_global(name_a) and isinstance(new_ctxt.lookup(name_a), ConstantBuffer):
                    a = new_ctxt.lookup(name_a)
                    np_a = np.asarray(a.values).reshape(a.shape)
                    new_a = np_a * self.op_repr['alpha']
                    new_ctxt.global_objects[name_a].values = new_a
                    self.op_repr['alpha'] = 1.0
                else:
                    return new_ctxt, False
            # Try to scale C offline if possible, else fail
            if not self.op_repr['beta'].is_integer():
                name_c = self.op_repr.get('C')
                if name_c is not None and new_ctxt.is_global(name_c) and isinstance(new_ctxt.lookup(name_c),
                                                                                    ConstantBuffer):
                    c = new_ctxt.lookup(name_c)
                    np_c = np.asarray(c.values).reshape(c.shape)
                    new_c = np_c * self.op_repr['beta']
                    new_ctxt.global_objects[name_c].values = new_c
                    self.op_repr['beta'] = 1.0
                else:
                    return new_ctxt, False

            self.op_repr['alpha'] = int(self.op_repr['alpha'])
            self.op_repr['beta'] = int(self.op_repr['beta'])
            return new_ctxt, True

        return ctxt, False
