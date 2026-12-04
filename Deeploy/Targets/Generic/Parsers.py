# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Optional, Sequence, Tuple

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, NodeParser, VariableBuffer
from Deeploy.Logging import DEFAULT_LOGGER as log


def resolveChannelsFirst(node: Optional[gs.Node], dataShape: Sequence[int], channelCount: Optional[int],
                         defaultChannelsFirst: bool) -> bool:
    """Decide whether per-channel parameters of `node` index axis 1 (channels-first) or the last axis of its data input.

    Meant for operators that the layout lowering passes do not rewrite (BatchNormalization, RequantShift): their
    layout is a property of the node, not of the platform default.

    1. No per-channel parameters (`channelCount` is None) or axis 1 is the last axis: both layouts compute the same
       result. Keep the node's `channels_first` attribute, else `defaultChannelsFirst`.
    2. `channelCount` matches exactly one of `dataShape[1]` and `dataShape[-1]`: use that layout. An explicit
       `channels_first` attribute that contradicts it is an error, since under the attribute's layout the parameter
       length does not match the channel dimension.
    3. Otherwise (both or neither match): use the node's `channels_first` attribute, else channels-first, which is
       the ONNX BatchNormalization convention and the layout upstream RequantShift assumed.
    """
    attrs = node.attrs if node is not None else {}
    explicit = bool(np.asarray(attrs['channels_first']).item()) if 'channels_first' in attrs else None
    nodeName = node.name if node is not None else "<unknown>"

    if channelCount is None or len(dataShape) < 3:
        return explicit if explicit is not None else bool(defaultChannelsFirst)

    channelsFirstMatch = dataShape[1] == channelCount
    channelsLastMatch = dataShape[-1] == channelCount

    if channelsFirstMatch != channelsLastMatch:
        if explicit is not None and explicit != channelsFirstMatch:
            raise ValueError(f"Node {nodeName}: channels_first = {int(explicit)} contradicts its {channelCount} "
                             f"per-channel parameters, which only match axis {1 if channelsFirstMatch else -1} "
                             f"of input shape {list(dataShape)}")
        return channelsFirstMatch

    resolved = explicit if explicit is not None else True
    if not channelsFirstMatch:
        log.warning(f"Node {nodeName}: {channelCount} per-channel parameters match neither axis 1 nor the last axis "
                    f"of input shape {list(dataShape)}; assuming channels_first = {int(resolved)}")

    return resolved


class UnaryElementWiseParser(NodeParser):

    def parseNode(self, node: gs.Node) -> bool:
        return len(node.inputs) == 1 and len(node.outputs) == 1

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:
        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = int(np.prod(data_in.shape))
        return ctxt, True


class ConcatParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all(['axis' in node.attrs, len(node.inputs) >= 2, len(node.outputs) == 1])

        if ret:
            self.operatorRepresentation['axis'] = node.attrs['axis']
            return True

        return False

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_out'] = data_out.name

        for idx, _inp in enumerate(node.inputs):
            data_in = ctxt.lookup(_inp.name)
            self.operatorRepresentation[f'data_in_{idx+1}'] = _inp.name

        return ctxt, True


class SplitParser(NodeParser):

    def parseNode(self, node: gs.Node) -> bool:

        if not all([len(node.inputs) in [1, 2], len(node.outputs) >= 1]):
            return False

        if len(node.inputs) == 2 and not isinstance(node.inputs[1], gs.Constant):
            return False

        if 'num_outputs' in node.attrs:  # opset 18 only
            if len(node.outputs) != node.attrs['num_outputs']:
                return False

        self.operatorRepresentation['axis'] = int(node.attrs.get('axis', 0))
        self.operatorRepresentation['num_outputs'] = len(node.outputs)

        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name

        if len(node.inputs) == 2:
            self.operatorRepresentation['split'] = ctxt.lookup(node.inputs[1].name).name

        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[f'data_out_{idx}'] = ctxt.lookup(outputNode.name).name

        input_shape: tuple[int, ...] = tuple(data_in.shape)
        axis: int = self.operatorRepresentation['axis']
        if axis < 0:
            axis += len(input_shape)
        if not 0 <= axis < len(input_shape):
            return ctxt, False
        self.operatorRepresentation['axis'] = axis

        ### check output shapes
        # for every output:
        # 1. number of dimensions matches input's
        # 2. every dimension matches the input except along the split axis
        # 3. chunks have to cover that axis exactly.

        # extract output shape
        output_shapes = [
            ctxt.lookup(self.operatorRepresentation[f'data_out_{idx}']).shape
            for idx in range(self.operatorRepresentation['num_outputs'])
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

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all(['D' in node.attrs, 'n_levels' in node.attrs, len(node.inputs) == 2, len(node.outputs) == 1])

        if ret:

            self.operatorRepresentation['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
            self.operatorRepresentation['log2D'] = int(math.log2(node.attrs['D']))

            stash_type = node.attrs.get('stash_type', 1)
            if stash_type != 1:
                raise ValueError(f"iRMSNorm: only stash_type=1 (FP32) is supported, got {stash_type}")

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        input_shape = list(ctxt.lookup(node.inputs[0].name).shape)

        axis = node.attrs.get('axis', -1)
        if axis < 0:
            axis = len(input_shape) + axis

        self.operatorRepresentation['inputSize'] = int(np.prod(input_shape))
        self.operatorRepresentation['NormalizedAxesSize'] = int(np.prod(input_shape[axis:]))
        self.operatorRepresentation['scale'] = node.inputs[1].values

        return ctxt, True


class RQSParserInterface():

    def parseNode(self, node: gs.Node) -> bool:
        if not all([
                'div' in node.attrs,
                'n_levels' in node.attrs or 'n_levels_out' in node.attrs,
                'signed' in node.attrs,
        ]):
            return False

        n_levels = node.attrs['n_levels'] if 'n_levels' in node.attrs else node.attrs['n_levels_out']
        self.operatorRepresentation['n_levels'] = int(NodeParser._unpack_const(n_levels))
        self.operatorRepresentation['signed'] = int(NodeParser._unpack_const(node.attrs['signed']))
        self.operatorRepresentation['log2D'] = int(math.log2(NodeParser._unpack_const(node.attrs['div'])))

        return True


class SliceParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        # Scheremo ONNX >= 10
        retNew = all([len(node.inputs) >= 3, len(node.inputs) <= 5, len(node.outputs) == 1])

        # Scheremo ONNX < 10
        retOld = all([len(node.inputs) == 1, 'ends' in node.attrs, 'starts' in node.attrs, len(node.outputs) == 1])

        if not (retNew or retOld):
            return False

        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['data_in_shape'] = data_in.shape
        self.operatorRepresentation['data_out_shape'] = data_out.shape
        self.operatorRepresentation['dims'] = len(data_in.shape)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name

        if len(node.inputs) <= 1:
            values = node.attrs['starts']
            startsTensor = gs.Constant(f'{node.name}_Starts_Tensor', values = values)
            ctxt.hoistConstant(startsTensor)
            node.inputs.append(startsTensor)
        if len(node.inputs) <= 2:
            values = node.attrs['ends']
            endsTensor = gs.Constant(f'{node.name}_Ends_Tensor', values = values)
            ctxt.hoistConstant(endsTensor)
            node.inputs.append(endsTensor)
        if len(node.inputs) <= 3:
            values = np.array(list(range(self.operatorRepresentation['dims'])))
            axesTensor = gs.Constant(f'{node.name}_Axes_Tensor', values = values)
            ctxt.hoistConstant(axesTensor)
            node.inputs.append(axesTensor)
        if len(node.inputs) <= 4:
            values = np.ones((self.operatorRepresentation['dims']))
            stepsTensor = gs.Constant(f'{node.name}_Steps_Tensor', values = values)
            ctxt.hoistConstant(stepsTensor)
            node.inputs.append(stepsTensor)

        self.operatorRepresentation['starts'] = node.inputs[1].name
        self.operatorRepresentation['ends'] = node.inputs[2].name

        self.operatorRepresentation['axes'] = node.inputs[3].name
        self.operatorRepresentation['steps'] = node.inputs[4].name

        return ctxt, True


class TransposeParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all(['perm' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])

        if ret:
            self.operatorRepresentation['perm'] = node.attrs['perm']
        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in_shape'] = data_in.shape
        self.operatorRepresentation['data_out_shape'] = data_out.shape
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['data_in_size'] = np.prod(data_in.shape)
        self.operatorRepresentation['data_out_size'] = np.prod(data_out.shape)

        # Transpose layout adaptation, derived purely from perm and the shapes.
        # Kept here (in the parser) rather than in the per-platform templates:
        # the multi-dim index strings and the outer-dim parallelization choice.
        # The tiled Snitch/PULPOpen templates consume these; simple templates
        # (CortexM/Generic/MemPool) just ignore the extra keys.
        perm = self.operatorRepresentation['perm']
        in_shape = list(data_in.shape)
        out_shape = list(data_out.shape)

        self.operatorRepresentation['shapeStr'] = "".join(f"[dimLen_{idx + 1}]" for idx in range(len(perm) - 1))
        self.operatorRepresentation['outShapeStr'] = "".join(
            f"[dimLen_{perm[idx + 1]}]" for idx in range(len(perm) - 1))
        self.operatorRepresentation['dimStr'] = "".join(f"[{dim}]" for dim in in_shape)
        self.operatorRepresentation['accessStr'] = "".join(f"[i_{idx}]" for idx in range(len(perm)))
        self.operatorRepresentation['outAccessStr'] = "".join(f"[i_{i}]" for i in perm)

        # Parallelize over the outermost dim with at least one element per core
        # (>= 8): each core then owns a contiguous slab, minimizing per-core
        # loop-control overhead. Fall back to the largest dim so few cores idle.
        parallelDims = [idx for idx, dim in enumerate(out_shape) if dim >= 8]
        self.operatorRepresentation['parallelDim'] = parallelDims[0] if parallelDims else out_shape.index(
            max(out_shape))

        for idx in range(len(perm)):
            self.operatorRepresentation[f"dimLen_{idx}"] = in_shape[idx]

        return ctxt, True


class MaxPoolParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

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
            self.operatorRepresentation['ceil_mode'] = node.attrs['ceil_mode']
            self.operatorRepresentation['pads'] = node.attrs['pads']
            self.operatorRepresentation['kernel_shape'] = node.attrs['kernel_shape']
            self.operatorRepresentation['strides'] = node.attrs['strides']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['data_in_size'] = np.prod(data_in.shape)
        self.operatorRepresentation['data_out_size'] = np.prod(data_out.shape)

        return ctxt, True


class MaxPool1DParser(MaxPoolParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        ret = super().parseNode(node)
        wellFormed = False
        if ret:
            pads = self.operatorRepresentation['pads']
            kernel_shape = self.operatorRepresentation['kernel_shape']
            strides = self.operatorRepresentation['strides']
            # 1D: pads should be length 2, kernel_shape length 1, strides length 1
            if len(pads) == 2 and len(kernel_shape) == 1 and len(strides) == 1:
                wellFormed = True
                self.operatorRepresentation['padding_y'] = int(pads[0])
                self.operatorRepresentation['padding_y_right'] = int(pads[1])
                self.operatorRepresentation['stride_y'] = int(strides[0])
                self.operatorRepresentation['dim_kernel_y'] = int(kernel_shape[0])
        return wellFormed

    def parseNodeCtxt(self, ctxt, node, channels_first = True):
        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        if ret:
            data_in = newCtxt.lookup(self.operatorRepresentation['data_in'])
            data_out = newCtxt.lookup(self.operatorRepresentation['data_out'])
            self.operatorRepresentation['batch'] = data_in.shape[0]
            if channels_first:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]
            else:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[2]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[1]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[2]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[1]
            if len(data_in.shape) == 3 and len(data_out.shape) == 3:
                return newCtxt, True
        return ctxt, False


class MaxPool2DParser(MaxPoolParser):
    """Use x/y for height/width, matching the spatial order in ONNX and the tiler."""

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = super().parseNode(node)
        wellFormed = False
        if ret:
            pads = self.operatorRepresentation['pads']
            kernel_shape = self.operatorRepresentation['kernel_shape']
            strides = self.operatorRepresentation['strides']
            if len(pads) == 4 and len(kernel_shape) == 2 and len(strides) == 2:
                wellFormed = True

            self.operatorRepresentation['padding_x'] = int(self.operatorRepresentation['pads'][0])
            self.operatorRepresentation['padding_y'] = int(self.operatorRepresentation['pads'][1])
            # Directional padding names follow top/left/bottom/right in ONNX pads.
            self.operatorRepresentation['padding_y_top'] = int(self.operatorRepresentation['pads'][0])
            self.operatorRepresentation['padding_x_left'] = int(self.operatorRepresentation['pads'][1])
            self.operatorRepresentation['padding_y_bottom'] = int(self.operatorRepresentation['pads'][2])
            self.operatorRepresentation['padding_x_right'] = int(self.operatorRepresentation['pads'][3])
            self.operatorRepresentation['stride_x'] = int(self.operatorRepresentation['strides'][0])
            self.operatorRepresentation['stride_y'] = int(self.operatorRepresentation['strides'][1])
            self.operatorRepresentation['dim_kernel_x'] = int(self.operatorRepresentation['kernel_shape'][0])
            self.operatorRepresentation['dim_kernel_y'] = int(self.operatorRepresentation['kernel_shape'][1])

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        wellFormed = False
        if ret:
            data_in = newCtxt.lookup(self.operatorRepresentation['data_in'])
            data_out = newCtxt.lookup(self.operatorRepresentation['data_out'])

            self.operatorRepresentation['batch'] = data_in.shape[0]
            if channels_first:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_x'] = data_in.shape[2]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[3]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_x'] = data_out.shape[2]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[3]
            else:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[3]
                self.operatorRepresentation['dim_im_in_x'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[3]
                self.operatorRepresentation['dim_im_out_x'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]

            if len(data_in.shape) == 4 and len(data_out.shape) == 4:
                wellFormed = True

        return newCtxt, wellFormed


class PadParser(NodeParser):

    def __init__(self):
        super().__init__()

    @staticmethod
    def _isOmittedInput(tensor) -> bool:
        # onnx-graphsurgeon represents an omitted optional input (empty name in ONNX) as a nameless Variable.
        return isinstance(tensor, gs.Variable) and tensor.name == ""

    def parseNode(self, node: gs.Node) -> bool:
        if len(node.outputs) != 1:
            return False

        # ONNX: 'mode' is optional and defaults to "constant". onnx-graphsurgeon decodes string attributes to str,
        # other front ends may hand over bytes.
        mode = node.attrs.get('mode', 'constant')
        if isinstance(mode, bytes):
            mode = mode.decode('utf-8')
        mode = str(mode)
        self.operatorRepresentation['mode'] = mode

        # The Pad kernels fill the output with a constant and copy the input into it; reflect / edge / wrap are not
        # implemented.
        if mode != 'constant':
            log.warning(f"Pad node '{node.name}': mode '{mode}' is not supported, only 'constant' padding is")
            return False

        if not self._parsePadsAndValue(node):
            return False

        # Negative pads crop the input; the kernels can only add padding.
        if any(p < 0 for p in self.operatorRepresentation['pads']):
            log.warning(f"Pad node '{node.name}': negative pads {self.operatorRepresentation['pads']} (cropping) "
                        "are not supported")
            return False

        return True

    def _parsePadsAndValue(self, node: gs.Node) -> bool:
        # Legacy Pad encodes pads and the optional value as attributes.
        if len(node.inputs) == 1:
            if 'pads' not in node.attrs:
                return False
            self.operatorRepresentation['pads'] = [int(p) for p in node.attrs['pads']]
            self.operatorRepresentation['value'] = node.attrs.get('value', 0)
            return True

        # Modern ONNX Pad carries pads and the optional value as constant inputs.
        # Constant folding runs before parsing, so evaluating arbitrary producer
        # subgraphs here would duplicate frontend functionality.
        if len(node.inputs) > 3:
            log.warning(f"Pad node '{node.name}': the optional 'axes' input is not supported")
            return False

        if not isinstance(node.inputs[1], gs.Constant):
            return False

        self.operatorRepresentation['pads'] = [int(p) for p in np.asarray(node.inputs[1].values).reshape(-1)]

        # constant_value is optional; when it is absent, ONNX pads with 0.
        if len(node.inputs) == 2:
            self.operatorRepresentation['value'] = 0
            return True

        # An omitted constant_value (empty input name) also means 0, but the framework resolves every node input by
        # name (NodeParser.parseInputs, type checking), which fails for the nameless tensor. Reject it explicitly.
        if self._isOmittedInput(node.inputs[2]):
            log.warning(f"Pad node '{node.name}': an omitted (empty-name) constant_value input is not supported; "
                        "drop the empty input to pad with 0")
            return False

        if not isinstance(node.inputs[2], gs.Constant):
            return False
        self.operatorRepresentation['value'] = np.asarray(node.inputs[2].values).reshape(-1)[0].item()
        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['data_in_size'] = np.prod(data_in.shape)
        self.operatorRepresentation['data_out_size'] = np.prod(data_out.shape)

        # The opset-11+ constant inputs (pads, constant_value) were decoded into 'pads' / 'value' by parseNode and
        # the templates only use those. Exclude the tensors from allocation, tiling and code generation, as for the
        # ReduceMean / ReduceSum axes, and do not reference them in the operatorRepresentation. The Pad bindings
        # still declare their types, because binding reads the type of every global node input.
        for constInput in node.inputs[1:]:
            constBuffer = ctxt.lookup(constInput.name)
            constBuffer._live = False
            constBuffer._deploy = False

        return ctxt, True


class Pad2DParser(PadParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = super().parseNode(node)
        wellFormed = False
        if ret:
            # pads is in ONNX order [N, C, H, W begin, N, C, H, W end]. NCHWtoNHWCPadPass transposes the data but not
            # pads, so this order holds for both layouts.
            pads = self.operatorRepresentation['pads']
            if len(pads) == 8 and pads[0] == 0 and pads[4] == 0 \
            and pads[1] == 0 and pads[5] == 0:
                # The kernels only receive the begin pads. Asymmetric W padding is handled through the output width,
                # but the Generic NCHW kernel and the untiled PULPOpen kernel assume end == begin for H.
                if pads[2] != pads[6]:
                    log.warning(f"Pad node '{node.name}': asymmetric H padding (begin {pads[2]}, end {pads[6]}) is "
                                "not supported by the Pad2D kernels")
                    return False
                wellFormed = True
                self.operatorRepresentation['pad_x'] = int(pads[3])
                self.operatorRepresentation['pad_y'] = int(pads[2])

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        wellFormed = False
        if ret:
            data_in = newCtxt.lookup(node.inputs[0].name)
            data_out = newCtxt.lookup(node.outputs[0].name)
            if len(data_in.shape) == 4:
                wellFormed = True
                self.operatorRepresentation['batch'] = data_in.shape[0]
                if channels_first:
                    self.operatorRepresentation['dim_im_in_x'] = data_in.shape[2]
                    self.operatorRepresentation['dim_im_in_y'] = data_in.shape[3]
                    self.operatorRepresentation['dim_im_in_ch'] = data_in.shape[1]
                    self.operatorRepresentation['dim_im_out_x'] = data_out.shape[2]
                    self.operatorRepresentation['dim_im_out_y'] = data_out.shape[3]
                    self.operatorRepresentation['dim_im_out_ch'] = data_out.shape[1]
                else:
                    self.operatorRepresentation['dim_im_in_x'] = data_in.shape[1]
                    self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
                    self.operatorRepresentation['dim_im_in_ch'] = data_in.shape[3]
                    self.operatorRepresentation['dim_im_out_x'] = data_out.shape[1]
                    self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]
                    self.operatorRepresentation['dim_im_out_ch'] = data_out.shape[3]
        return newCtxt, wellFormed


class Pad1DParser(PadParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = super().parseNode(node)
        wellFormed = False
        if ret:
            # pads is in ONNX order [N, C, L begin, N, C, L end] for both layouts (see Pad2DParser). The kernels read
            # the begin pad and the output length, so asymmetric L padding is supported.
            pads = self.operatorRepresentation['pads']
            if len(pads) == 6 and pads[0] == 0 and pads[3] == 0 \
            and pads[1] == 0 and pads[4] == 0:
                wellFormed = True
                self.operatorRepresentation['pad_y'] = int(pads[2])
                self.operatorRepresentation['pad_x'] = 0

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        wellFormed = False
        if ret:
            data_in = newCtxt.lookup(node.inputs[0].name)
            data_out = newCtxt.lookup(node.outputs[0].name)
            if len(data_in.shape) == 3:
                wellFormed = True
                self.operatorRepresentation['batch'] = data_in.shape[0]
                self.operatorRepresentation['dim_im_in_x'] = 1
                self.operatorRepresentation['dim_im_out_x'] = 1
                if channels_first:
                    self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
                    self.operatorRepresentation['dim_im_in_ch'] = data_in.shape[1]
                    self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]
                    self.operatorRepresentation['dim_im_out_ch'] = data_out.shape[1]
                else:
                    self.operatorRepresentation['dim_im_in_y'] = data_in.shape[1]
                    self.operatorRepresentation['dim_im_in_ch'] = data_in.shape[2]
                    self.operatorRepresentation['dim_im_out_y'] = data_out.shape[1]
                    self.operatorRepresentation['dim_im_out_ch'] = data_out.shape[2]
        return newCtxt, wellFormed


class AddParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:
        data_in_1 = ctxt.lookup(node.inputs[0].name)
        data_in_2 = ctxt.lookup(node.inputs[1].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['data_in_1'] = data_in_1.name
        self.operatorRepresentation['data_in_2'] = data_in_2.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_out.shape)

        return ctxt, True


SubParser = AddParser


class ReduceParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all(['axes' in node.attrs, 'keepdims' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])

        if ret:
            if isinstance(node.attrs['axes'], int):
                self.operatorRepresentation['axes'] = [node.attrs['axes']]
            else:
                self.operatorRepresentation['axes'] = node.attrs['axes']
            self.operatorRepresentation['keepdims'] = int(self._unpack_const(node.attrs['keepdims']))

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['data_in_shape'] = data_in.shape
        self.operatorRepresentation['data_out_shape'] = data_out.shape
        self.operatorRepresentation['size'] = np.prod(data_in.shape)
        self.operatorRepresentation['axisLength'] = data_in.shape[self.operatorRepresentation['axes'][0]]

        return ctxt, True


class ReduceMeanParser(ReduceParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        if 1 <= len(node.inputs) and ("axes" not in node.attrs):
            # Float node, requiring 1 or 2 inputs (ONNX opset version >= 18).
            # "axes" input is optional.
            # If axes is not provided, then reduction will happen over all dimensions.
            #
            # WARNING: noop_with_empty_axes attribute not handled

            wellFormed = all(['keepdims' in node.attrs, 1 <= len(node.inputs) <= 2, len(node.outputs) == 1])

            if wellFormed:
                self.operatorRepresentation['keepdims'] = int(self._unpack_const(node.attrs['keepdims']))
        else:
            # Integer node, requiring 1 input (ONNX opset version < 18)
            wellFormed = super().parseNode(node)

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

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
            nonSingletonAxes = []
            for axis in axes:
                if data_in.shape[axis] != 1:
                    nonSingletonAxes.append(axis)
            if len(nonSingletonAxes) == 0:
                nonSingletonAxes.append(axes[0])
            axes = np.array(nonSingletonAxes)

            # Update operator representation
            self.operatorRepresentation['data_in'] = data_in.name
            self.operatorRepresentation['data_out'] = data_out.name

            self.operatorRepresentation['data_in_shape'] = data_in.shape
            self.operatorRepresentation['data_out_shape'] = data_out.shape

            self.operatorRepresentation['size'] = np.prod(data_in.shape)

            self.operatorRepresentation['axes'] = axes
            self.operatorRepresentation['axisLength'] = data_in.shape[axes[0]]

            return ctxt, True
        else:
            newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
            return newCtxt, ret


class ReduceSumParser(ReduceParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        wellFormed = super().parseNode(node)

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        return newCtxt, ret


class ReduceLogSumExpParser(NodeParser):

    def __init__(self):
        super().__init__()

    @staticmethod
    def _normalizeAxes(axes, rank: int):
        """Convert negative axes to their non-negative ONNX representation."""
        normalizedAxes = []
        for axis in np.asarray(axes, dtype = np.int64).reshape(-1):
            normalizedAxis = int(axis)
            if normalizedAxis < 0:
                normalizedAxis += rank
            if normalizedAxis < 0 or normalizedAxis >= rank or normalizedAxis in normalizedAxes:
                return None
            normalizedAxes.append(normalizedAxis)

        return sorted(normalizedAxes)

    @staticmethod
    def _reductionShapeAndSizes(inputShape, axes, keepdims):
        """Return the output shape and flattened regions around consecutive reduction axes."""
        firstAxis = axes[0]
        lastAxis = axes[-1]

        # The kernel flattens the dimensions before, within, and after the reduced block into
        # outerSize, axisLength, and innerSize respectively. Non-consecutive axes cannot be
        # represented by this layout without first transposing the input.
        if axes != list(range(firstAxis, lastAxis + 1)):
            return None

        outerSize = int(np.prod(inputShape[:firstAxis])) if firstAxis > 0 else 1
        axisLength = int(np.prod(inputShape[firstAxis:lastAxis + 1]))
        innerSize = int(np.prod(inputShape[lastAxis + 1:])) if lastAxis + 1 < len(inputShape) else 1

        if keepdims:
            outputShape = list(inputShape)
            for axis in axes:
                outputShape[axis] = 1
        else:
            outputShape = [dim for idx, dim in enumerate(inputShape) if idx not in axes]
            if len(outputShape) == 0:
                outputShape = [1]

        return outputShape, outerSize, axisLength, innerSize

    def parseNode(self, node: gs.Node) -> bool:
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

        normalizedAxes = self._normalizeAxes(axes, rank)
        keepdims = int(node.attrs.get('keepdims', 1))
        reduction = None if normalizedAxes is None else self._reductionShapeAndSizes(
            node.inputs[0].shape, normalizedAxes, keepdims)
        if reduction is None:
            return False

        self.operatorRepresentation['keepdims'] = keepdims
        self.operatorRepresentation['axes'] = np.asarray(normalizedAxes, dtype = np.int64)
        node.outputs[0].shape = reduction[0]
        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        if len(node.inputs) == 2:
            axes_buffer = ctxt.lookup(node.inputs[1].name)
            axes_buffer._live = False
            axes_buffer._deploy = False

        axes = list(self.operatorRepresentation['axes'])
        reduction = self._reductionShapeAndSizes(data_in.shape, axes, self.operatorRepresentation['keepdims'])
        if reduction is None:
            return ctxt, False
        outputShape, outerSize, axisLength, innerSize = reduction

        data_out.shape = outputShape
        node.outputs[0].shape = outputShape

        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['data_in_shape'] = data_in.shape
        self.operatorRepresentation['data_out_shape'] = outputShape
        self.operatorRepresentation['size'] = int(np.prod(data_in.shape))
        self.operatorRepresentation['axisLength'] = axisLength
        self.operatorRepresentation['outerSize'] = outerSize
        self.operatorRepresentation['innerSize'] = innerSize

        return ctxt, True


class SoftmaxParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 1, len(node.outputs) == 1])
        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_in.shape)
        if 'axis' in node.attrs:
            self.operatorRepresentation['axis'] = int(self._unpack_const(node.attrs['axis']))
            axis = self.operatorRepresentation['axis']
            self.operatorRepresentation['lastDimLength'] = data_in.shape[axis]
        else:
            self.operatorRepresentation['lastDimLength'] = data_in.shape[-1]

        return ctxt, True


class SoftmaxGradParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        upstream_grad = ctxt.lookup(node.inputs[0].name)
        softmax_output = ctxt.lookup(node.inputs[1].name)
        softmax_grad = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['upstream_grad'] = upstream_grad.name
        self.operatorRepresentation['softmax_output'] = softmax_output.name
        self.operatorRepresentation['softmax_grad'] = softmax_grad.name
        self.operatorRepresentation['size'] = np.prod(upstream_grad.shape)
        if 'axis' in node.attrs:
            self.operatorRepresentation['axis'] = int(self._unpack_const(node.attrs['axis']))
            axis = self.operatorRepresentation['axis']
            self.operatorRepresentation['lastDimLength'] = upstream_grad.shape[axis]
        else:
            self.operatorRepresentation['lastDimLength'] = upstream_grad.shape[-1]
        return ctxt, True


class iSoftmaxParser(SoftmaxParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        wellFormed = super().parseNode(node)

        if wellFormed:
            wellFormed = all([
                'coeffA' in node.attrs,
                'coeffB' in node.attrs,
                'coeffC' in node.attrs,
                'log2' in node.attrs,
            ])

        if wellFormed:
            self.operatorRepresentation['coeffA'] = int(node.attrs['coeffA'].values.item())
            self.operatorRepresentation['coeffB'] = int(node.attrs['coeffB'].values.item())
            self.operatorRepresentation['coeffC'] = int(node.attrs['coeffC'].values.item())
            self.operatorRepresentation['log2'] = int(node.attrs['log2'].values.item())
            self.operatorRepresentation['n_levels'] = int(node.attrs['n_levels'].values.item())

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        return newCtxt, ret


class ITAMaxParser(SoftmaxParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        wellFormed = super().parseNode(node)

        ret = all(['n_levels' in node.attrs])

        if ret and wellFormed:
            self.operatorRepresentation['n_levels'] = int(node.attrs['n_levels'].values.item())
            return True

        return False

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        return newCtxt, ret


class ITAPartialMaxParser(SoftmaxParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        wellFormed = super().parseNode(node)

        ret = all(['group_width' in node.attrs, 'n_levels' in node.attrs])

        if ret and wellFormed:
            self.operatorRepresentation['group_width'] = int(self._unpack_const(node.attrs['group_width']))
            self.operatorRepresentation['n_levels'] = int(node.attrs['n_levels'].values.item())
            return True

        return False

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        return newCtxt, ret


class GELUParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) >= 1, len(node.outputs) == 1])

        if 'b' in node.attrs and 'one' in node.attrs:
            self.operatorRepresentation['b'] = node.attrs['b']
            self.operatorRepresentation['one'] = node.attrs['one']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_in.shape)

        return ctxt, True


class GELUGradParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        upstream_grad = ctxt.lookup(node.inputs[0].name)
        gelu_input = ctxt.lookup(node.inputs[1].name)
        gelu_grad = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['grad_in'] = upstream_grad.name
        self.operatorRepresentation['data_in'] = gelu_input.name
        self.operatorRepresentation['grad_out'] = gelu_grad.name
        self.operatorRepresentation['size'] = np.prod(upstream_grad.shape)

        return ctxt, True


class RQSiGELUParser(GELUParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        wellFormed = all([
            len(node.inputs) == 4,
        ])

        ret = super().parseNode(node)
        ret_RQ = all(['b' in node.attrs, 'one' in node.attrs])

        return (ret and ret_RQ and wellFormed)

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:

            inputs = ['data_in', 'mul', 'add', 'shift']
            outputs = ['data_out']

            for idx, inputNode in enumerate(node.inputs):
                self.operatorRepresentation[inputs[idx]] = newCtxt.lookup(inputNode.name).name
            for idx, outputNode in enumerate(node.outputs):
                self.operatorRepresentation[outputs[idx]] = newCtxt.lookup(outputNode.name).name

            return newCtxt, True
        return ctxt, False


class iHardswishParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all(['one_over_six' in node.attrs, 'six' in node.attrs, 'three' in node.attrs])

        if ret:
            self.operatorRepresentation['one_over_six'] = node.attrs['one_over_six']
            self.operatorRepresentation['six'] = node.attrs['six']
            self.operatorRepresentation['three'] = node.attrs['three']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_in.shape)

        return ctxt, True


class iNoNormParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all(['D' in node.attrs, 'mul' in node.attrs, 'n_levels' in node.attrs])

        if ret:
            self.operatorRepresentation['D'] = node.attrs['D']
            self.operatorRepresentation['log2D'] = int(np.log2(node.attrs['D'].values).tolist()[0])
            self.operatorRepresentation['mul'] = int(node.attrs['mul'].values.tolist()[0])
            self.operatorRepresentation['n_levels'] = node.attrs['n_levels']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        weights = ctxt.lookup(node.inputs[1].name)
        bias = ctxt.lookup(node.inputs[2].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['weights'] = weights.name
        self.operatorRepresentation['bias'] = bias.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_in.shape)

        return ctxt, True


class RQSiHardswishParser(iHardswishParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node):

        wellFormed = all([len(node.inputs) == 1, 'mul' in node.attrs, 'add' in node.attrs, 'shift' in node.attrs])
        ret = super().parseNode(node)

        if ret and wellFormed:
            self.operatorRepresentation['mul'] = node.attrs['mul']
            self.operatorRepresentation['add'] = node.attrs['add']
            self.operatorRepresentation['shift'] = node.attrs['shift']

            return True

        return False

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:

            inputs = ['data_in']
            outputs = ['data_out']

            for idx, inputNode in enumerate(node.inputs):
                self.operatorRepresentation[inputs[idx]] = newCtxt.lookup(inputNode.name).name
            for idx, outputNode in enumerate(node.outputs):
                self.operatorRepresentation[outputs[idx]] = newCtxt.lookup(outputNode.name).name

            return newCtxt, True
        return ctxt, False


class GatherParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):
        if not (len(node.inputs) == 2 and len(node.outputs) == 1):
            return False

        indices_shape = node.inputs[1].shape
        assert np.prod(indices_shape) == 1, f"Only indices of size 1 supported. Got indices of shape {indices_shape}"

        self.operatorRepresentation['axis'] = node.attrs['axis'] if 'axis' in node.attrs else 0
        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ['data_in', 'indices']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        axis = self.operatorRepresentation['axis']
        shape = ctxt.lookup(node.inputs[0].name).shape
        self.operatorRepresentation['batch'] = np.prod(shape[:axis])
        self.operatorRepresentation['batch_length'] = np.prod(shape[axis:])
        self.operatorRepresentation['axis_length'] = np.prod(shape[axis + 1:])
        self.operatorRepresentation['index'] = int(node.inputs[1].values.item())

        return ctxt, True


class FlattenParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all(['axis' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])

        if ret:
            self.operatorRepresentation['axis'] = node.attrs['axis']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ['data_in']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        return ctxt, True


class UnsqueezeParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

        # ONNX v11: 'axes' is a node attribute
        if 'axes' in node.attrs:
            ret = all(['axes' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1])
        # ONNX v13+: 'axes' becomes an input with the data
        # Source: https://onnx.ai/onnx/operators/onnx__Unsqueeze.html
        else:
            ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        if ret and 'axes' in node.attrs:
            axes_attr = node.attrs['axes']
            self.operatorRepresentation['axes'] = [int(axes_attr)] if isinstance(axes_attr, int) \
                else [int(a) for a in axes_attr]
        # For opset 13+, axes will be extracted from the second input in parseNodeCtxt

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        outputs = ['data_out']
        if len(node.inputs) == 1:
            inputs = ['data_in']
            for idx, inputNode in enumerate(node.inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
            for idx, outputNode in enumerate(node.outputs):
                self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name
        else:
            data_in = ctxt.lookup(node.inputs[0].name)
            data_out = ctxt.lookup(node.outputs[0].name)
            self.operatorRepresentation['data_in'] = data_in.name
            self.operatorRepresentation['data_out'] = data_out.name
            # axes must be a constant; extract values
            axes_buf = ctxt.lookup(node.inputs[1].name)
            assert hasattr(axes_buf, 'values'), "Unsqueeze: expected constant 'axes' input for opset 13+"
            axes_vals = np.array(axes_buf.values).astype(int).flatten().tolist()
            self.operatorRepresentation['axes'] = axes_vals
            # Do not deploy the axes tensor
            axes_buf._live = False
            axes_buf._deploy = False

        return ctxt, True


class ReluParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'Relu'


class ReshapeParser(NodeParser):

    def parseNode(self, node: gs.Node) -> (bool):
        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])
        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:
        for tensor, symName in zip(node.inputs, ['data_in', 'shape']):
            self.operatorRepresentation[symName] = ctxt.lookup(tensor.name).name
        for tensor, symName in zip(node.outputs, ['data_out']):
            self.operatorRepresentation[symName] = ctxt.lookup(tensor.name).name
        return ctxt, True


class RequantShiftParser(NodeParser, RQSParserInterface):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):
        if not RQSParserInterface.parseNode(self, node):
            return False
        return len(node.inputs) == 3 and len(node.outputs) == 1

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:
        inputs = ['data_in', 'mul', 'add']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        data_in = ctxt.lookup(node.inputs[0].name)
        assert isinstance(data_in, VariableBuffer)
        shape = data_in.shape

        assert len(shape) >= 2, f"Unsupported shape length ({len(shape)}). Supported shape lengths greater then 2"

        # The layout was resolved by RequantShiftLayer.computeShapes, which runs before this method and has the
        # parameter shapes before broadcasting (mul / add are broadcast to it here, so their sizes no longer
        # identify the channel axis).
        channels_first = self.operatorRepresentation['channels_first']

        self.operatorRepresentation['batch'] = shape[0]
        if channels_first:
            self.operatorRepresentation['channels'] = shape[1]
            self.operatorRepresentation['channel_width'] = np.prod(shape[2:]) if len(shape) > 2 else 1
        else:
            self.operatorRepresentation['channels'] = shape[-1]
            self.operatorRepresentation['channel_width'] = np.prod(shape[1:-1]) if len(shape) > 2 else 1
        self.operatorRepresentation['size'] = np.prod(shape)

        return ctxt, True


class UniformRequantShiftParser(RequantShiftParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):
        ret1 = super().parseNode(node)

        ret2 = all([
            np.prod(node.inputs[1].values.shape) == 1,
            np.prod(node.inputs[2].values.shape) == 1,
        ])

        return (ret1 and ret2)


class MulParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

        wellFormed = all([
            len(node.inputs) == 2,
            len(node.outputs) == 1,
        ])

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        # The Mul kernels compute C[i] = A[i] * B[i] or, when sizeB == 1, C[i] = A[i] * B[0], for i < size. They must
        # never index an operand beyond the elements it stores, so only these patterns are accepted:
        #   - both inputs have as many elements as the output (element-wise);
        #   - one input has a single element. Mul is commutative, so a single-element A is swapped into B.
        # MulLayer.computeShapes keeps the real shape of any other non-constant operand, which is rejected here.
        A = ctxt.lookup(node.inputs[0].name)
        B = ctxt.lookup(node.inputs[1].name)
        C = ctxt.lookup(node.outputs[0].name)

        size = int(np.prod(C.shape))
        sizeA = int(np.prod(A.shape))
        sizeB = int(np.prod(B.shape))

        if size == 0:
            log.warning(f"Mul node '{node.name}': zero-size output {tuple(C.shape)} is not supported")
            return ctxt, False

        if sizeA == 1 and sizeB == size and size > 1:
            A, B = B, A
            sizeA, sizeB = sizeB, sizeA

        if sizeA != size or sizeB not in (size, 1):
            log.warning(f"Mul node '{node.name}': cannot broadcast input shapes {tuple(A.shape)} and {tuple(B.shape)} "
                        f"to output shape {tuple(C.shape)}. Only equal-size inputs or a single-element input are "
                        f"supported, other non-constant broadcasts are not")
            return ctxt, False

        self.operatorRepresentation['A'] = A.name
        self.operatorRepresentation['B'] = B.name
        self.operatorRepresentation['C'] = C.name
        self.operatorRepresentation['size'] = size
        self.operatorRepresentation['sizeB'] = sizeB

        return ctxt, True


class ConvParser(NodeParser):

    def __init__(self, noBiasHoisting):
        super().__init__()
        self.noBiasHoisting = noBiasHoisting

    def parseNode(self, node: gs.Node) -> (bool):

        wellFormed = all([
            'dilations' in node.attrs,
            'group' in node.attrs,
            'pads' in node.attrs,
            'strides' in node.attrs,
            len(node.outputs) == 1,
        ])

        if wellFormed:
            self.operatorRepresentation['group'] = node.attrs['group']
            self.operatorRepresentation['pads'] = node.attrs['pads']
            self.operatorRepresentation['strides'] = node.attrs['strides']
            self.operatorRepresentation['dilations'] = node.attrs['dilations']

        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            if idx < len(inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        if len(node.inputs) == 3:
            self.operatorRepresentation['bias'] = ctxt.lookup(node.inputs[2].name).name
        else:
            if not self.noBiasHoisting:
                values = np.zeros((1))
                zeroTensor = gs.Constant(f'{node.name}_Bias_Tensor', values = values)
                ctxt.hoistConstant(zeroTensor)
                node.inputs.append(zeroTensor)
                self.operatorRepresentation['bias'] = f'{node.name}_Bias_Tensor'

        self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)

        return ctxt, True


class Conv2DParser(ConvParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):

        wellFormed = super().parseNode(node)
        ret = False

        if wellFormed:
            ret = all([
                # Make sure strides are 2D
                len(node.attrs['strides']) == 2,
                len(node.attrs['pads']) == 4,
                len(node.attrs['dilations']) == 2,
            ])

        if ret:
            if 'kernel_shape' not in node.attrs:
                node.attrs['kernel_shape'] = node.inputs[1].shape[-2:]
            self.operatorRepresentation['kernel_shape'] = node.attrs['kernel_shape']
            self.operatorRepresentation['dim_kernel_x'] = int(self.operatorRepresentation['kernel_shape'][0])
            self.operatorRepresentation['dim_kernel_y'] = int(self.operatorRepresentation['kernel_shape'][1])
            self.operatorRepresentation['dilation_x'] = int(self.operatorRepresentation['dilations'][0])
            self.operatorRepresentation['dilation_y'] = int(self.operatorRepresentation['dilations'][1])
            self.operatorRepresentation['padding_x'] = int(self.operatorRepresentation['pads'][0])
            self.operatorRepresentation['padding_y'] = int(self.operatorRepresentation['pads'][1])
            self.operatorRepresentation['stride_x'] = int(self.operatorRepresentation['strides'][0])
            self.operatorRepresentation['stride_y'] = int(self.operatorRepresentation['strides'][1])
            self.operatorRepresentation['bias_shift'] = int(0)
            self.operatorRepresentation['out_shift'] = int(0)

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:
            data_in = newCtxt.lookup(self.operatorRepresentation['data_in'])
            data_out = newCtxt.lookup(self.operatorRepresentation['data_out'])
            weight = newCtxt.lookup(self.operatorRepresentation['weight'])

            self.operatorRepresentation['batch'] = data_in.shape[0]
            if channels_first:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_x'] = data_in.shape[2]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[3]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_x'] = data_out.shape[2]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[3]
            else:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[3]
                self.operatorRepresentation['dim_im_in_x'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[3]
                self.operatorRepresentation['dim_im_out_x'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]

            if len(data_in.shape) == 4 and len(weight.shape) == 4:
                return newCtxt, True

        return ctxt, False


class RQSConv2DParser(Conv2DParser, RQSParserInterface):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parseNode(self, node)
        ret_conv = Conv2DParser.parseNode(self, node)

        ret = all([
            ret_rqs == True,
            ret_conv == True,
        ])

        return ret


class Conv1DParser(ConvParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):

        wellFormed = super().parseNode(node)
        ret = False

        if wellFormed:
            ret = all([
                # Make sure strides are 2D
                len(node.attrs['strides']) == 1,
                len(node.attrs['pads']) == 2,
                len(node.attrs['dilations']) == 1,
            ])

        if ret:
            if 'kernel_shape' not in node.attrs:
                node.attrs['kernel_shape'] = node.inputs[1].shape[-1:]
            self.operatorRepresentation['kernel_shape'] = node.attrs['kernel_shape']
            self.operatorRepresentation['dim_kernel_y'] = int(self.operatorRepresentation['kernel_shape'][0])
            self.operatorRepresentation['dilation_y'] = int(self.operatorRepresentation['dilations'][0])
            self.operatorRepresentation['padding_y'] = int(self.operatorRepresentation['pads'][0])
            self.operatorRepresentation['stride_y'] = int(self.operatorRepresentation['strides'][0])
            self.operatorRepresentation['bias_shift'] = int(0)
            self.operatorRepresentation['out_shift'] = int(0)

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:
            data_in = newCtxt.lookup(self.operatorRepresentation['data_in'])
            data_out = newCtxt.lookup(self.operatorRepresentation['data_out'])
            weight = newCtxt.lookup(self.operatorRepresentation['weight'])

            self.operatorRepresentation['batch'] = data_in.shape[0]
            self.operatorRepresentation['dim_im_in_x'] = 1

            # Necessary, since we use the same Convlayer for all convolutions
            self.operatorRepresentation['dim_im_out_x'] = 1

            if channels_first:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]
            else:
                self.operatorRepresentation['ch_im_in'] = data_in.shape[2]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[1]
                self.operatorRepresentation['ch_im_out'] = data_out.shape[2]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[1]

            self.operatorRepresentation[
                'batchOffsetIn'] = self.operatorRepresentation['ch_im_in'] * self.operatorRepresentation['dim_im_in_y']
            self.operatorRepresentation['batchOffsetOut'] = self.operatorRepresentation[
                'ch_im_out'] * self.operatorRepresentation['dim_im_out_y']

            if len(data_in.shape) == 3 and len(weight.shape) == 3:
                return newCtxt, True

        return ctxt, False


class RQSConv1DParser(Conv1DParser, RQSParserInterface):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parseNode(self, node)
        ret_conv = Conv1DParser.parseNode(self, node)

        ret = all([
            ret_rqs == True,
            ret_conv == True,
        ])

        return ret


class MHSAParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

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
            self.operatorRepresentation['preattn_requant_mul'] = node.attrs['preattn_requant_mul']
            self.operatorRepresentation['preattn_requant_div'] = node.attrs['preattn_requant_div']
            self.operatorRepresentation['postattn_requant_mul'] = node.attrs['postattn_requant_mul']
            self.operatorRepresentation['postattn_requant_div'] = node.attrs['postattn_requant_div']
            self.operatorRepresentation['wo_requant_mul'] = node.attrs['wo_requant_mul']
            self.operatorRepresentation['wo_requant_div'] = node.attrs['wo_requant_div']
            self.operatorRepresentation['wq_requant_mul'] = node.attrs['wq_requant_mul']
            self.operatorRepresentation['wq_requant_div'] = node.attrs['wq_requant_div']
            self.operatorRepresentation['wk_requant_mul'] = node.attrs['wk_requant_mul']
            self.operatorRepresentation['wk_requant_div'] = node.attrs['wk_requant_div']
            self.operatorRepresentation['wv_requant_mul'] = node.attrs['wv_requant_mul']
            self.operatorRepresentation['wv_requant_div'] = node.attrs['wv_requant_div']
            self.operatorRepresentation['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
            self.operatorRepresentation['dim'] = int(self._unpack_const(node.attrs['dim']))  # Sequence Length
            self.operatorRepresentation['dim_head'] = int(self._unpack_const(node.attrs['dim_head']))  # Projection Size
            self.operatorRepresentation['heads'] = int(self._unpack_const(node.attrs['heads']))
            self.operatorRepresentation['signed'] = int(self._unpack_const(node.attrs['signed']))

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'v', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wv_weight', 'wv_bias', 'wo_weight',
            'wo_bias'
        ]
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
            self.operatorRepresentation[inputs[idx] + '_shape'] = ctxt.lookup(inputNode.name).shape
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name
            self.operatorRepresentation[outputs[idx] + '_shape'] = ctxt.lookup(outputNode.name).shape

        self.operatorRepresentation['size'] = np.sum([np.prod(ctxt.lookup(x.name).shape) for x in node.inputs])
        # self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)

        return ctxt, True


class LinearAttentionParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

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
            self.operatorRepresentation['preattn_requant_mul'] = int(node.attrs['preattn_requant_mul'].values.item())
            self.operatorRepresentation['preattn_requant_shift'] = int(
                node.attrs['preattn_requant_shift'].values.item())
            self.operatorRepresentation['preattn_requant_div'] = int(
                math.log2(int(node.attrs['preattn_requant_div'].values.item())))
            self.operatorRepresentation['normalizer_requant_mul'] = int(
                node.attrs['normalizer_requant_mul'].values.item())
            self.operatorRepresentation['normalizer_requant_shift'] = int(
                node.attrs['normalizer_requant_shift'].values.item())
            self.operatorRepresentation['normalizer_requant_div'] = int(
                math.log2(int(node.attrs['normalizer_requant_div'].values.item())))
            self.operatorRepresentation['postattn_requant_mul'] = int(node.attrs['postattn_requant_mul'].values.item())
            self.operatorRepresentation['postattn_requant_shift'] = int(
                node.attrs['postattn_requant_shift'].values.item())
            self.operatorRepresentation['postattn_requant_div'] = int(
                math.log2(int(node.attrs['postattn_requant_div'].values.item())))
            self.operatorRepresentation['wo_requant_mul'] = int(node.attrs['wo_requant_mul'].values.item())
            self.operatorRepresentation['wo_requant_shift'] = int(node.attrs['wo_requant_shift'].values.item())
            self.operatorRepresentation['wo_requant_div'] = int(
                math.log2(int(node.attrs['wo_requant_div'].values.item())))
            self.operatorRepresentation['wq_requant_mul'] = int(node.attrs['wq_requant_mul'].values.item())
            self.operatorRepresentation['wq_requant_shift'] = int(node.attrs['wq_requant_shift'].values.item())
            self.operatorRepresentation['wq_requant_div'] = int(
                math.log2(int(node.attrs['wq_requant_div'].values.item())))
            self.operatorRepresentation['wk_requant_mul'] = int(node.attrs['wk_requant_mul'].values.item())
            self.operatorRepresentation['wk_requant_shift'] = int(node.attrs['wk_requant_shift'].values.item())
            self.operatorRepresentation['wk_requant_div'] = int(
                math.log2(int(node.attrs['wk_requant_div'].values.item())))
            self.operatorRepresentation['wv_requant_mul'] = int(node.attrs['wv_requant_mul'].values.item())
            self.operatorRepresentation['wv_requant_shift'] = int(node.attrs['wv_requant_shift'].values.item())
            self.operatorRepresentation['wv_requant_div'] = int(
                math.log2(int(node.attrs['wv_requant_div'].values.item())))
            self.operatorRepresentation['Delta'] = int(self._unpack_const(node.attrs['Delta']))
            self.operatorRepresentation['eps'] = int(self._unpack_const(node.attrs['eps']))
            self.operatorRepresentation['act_type'] = int(self._unpack_const(node.attrs['act_type']))
            self.operatorRepresentation['n_levels'] = int(node.attrs['n_levels'].values.item())
            self.operatorRepresentation['dim'] = int(node.attrs['dim'].values.item())
            self.operatorRepresentation['dim_head'] = int(node.attrs['dim_head'].values.item())
            self.operatorRepresentation['heads'] = int(node.attrs['heads'].values.item())

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'v', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wv_weight', 'wv_bias', 'wo_weight',
            'wo_bias'
        ]
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.operatorRepresentation['q_shape'] = ctxt.lookup(node.inputs[0].name).shape

        return ctxt, True


class CLCAParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all([
            'Delta' in node.attrs, 'eps' in node.attrs, 'eta' in node.attrs, 'act_type' in node.attrs, 'n_levels'
            in node.attrs, 'dim' in node.attrs, 'dim_head' in node.attrs, 'out_dim' in node.attrs, 'heads'
            in node.attrs,
            len(node.inputs) == 29,
            len(node.outputs) == 1
        ])

        if ret:
            self.operatorRepresentation['Delta'] = int(self._unpack_const(node.attrs['Delta']))
            self.operatorRepresentation['eps'] = int(self._unpack_const(node.attrs['eps']))
            self.operatorRepresentation['eta'] = int(self._unpack_const(node.attrs['eta']))
            self.operatorRepresentation['act_type'] = int(self._unpack_const(node.attrs['act_type']))
            self.operatorRepresentation['n_levels'] = int(node.attrs['n_levels'].values.item())
            self.operatorRepresentation['dim'] = int(node.attrs['dim'].values.item())
            self.operatorRepresentation['dim_head'] = int(node.attrs['dim_head'].values.item())
            self.operatorRepresentation['out_dim'] = int(node.attrs['out_dim'].values.item())
            self.operatorRepresentation['heads'] = int(node.attrs['heads'].values.item())

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wo_weight', 'wo_bias', 'wq_requant_mul',
            'wq_requant_add', 'wq_requant_div', 'wk_requant_mul', 'wk_requant_add', 'wk_requant_div', 'wv_requant_mul',
            'wv_requant_add', 'wv_requant_div', 'kdiv_requant_mul', 'kdiv_requant_add', 'kdiv_requant_div',
            'preattn_requant_mul', 'preattn_requant_add', 'preattn_requant_div', 'postattn_requant_mul',
            'postattn_requant_add', 'postattn_requant_div', 'wo_requant_mul', 'wo_requant_add', 'wo_requant_div'
        ]
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        self.operatorRepresentation['input_size_Q'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.operatorRepresentation['input_size_KV'] = np.prod(ctxt.lookup(node.inputs[1].name).shape)
        self.operatorRepresentation['q_shape'] = ctxt.lookup(node.inputs[0].name).shape
        self.operatorRepresentation['kv_shape'] = ctxt.lookup(node.inputs[1].name).shape

        return ctxt, True


class iLayerNormParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all(['D' in node.attrs, 'n_levels' in node.attrs, len(node.inputs) == 3, len(node.outputs) == 1])

        if ret:
            self.operatorRepresentation['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
            self.operatorRepresentation['log2D'] = int(math.log2(self._unpack_const(node.attrs['D'])))

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight', 'bias']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.operatorRepresentation['lastDimLength'] = ctxt.lookup(node.inputs[0].name).shape[-1]

        return ctxt, True


class LayerNormParser(iLayerNormParser):

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all(['epsilon' in node.attrs, len(node.inputs) == 3, len(node.outputs) >= 1])

        if ret:
            self.operatorRepresentation['epsilon'] = node.attrs['epsilon']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ['data_in', 'weight', 'bias']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.operatorRepresentation['lastDimLength'] = ctxt.lookup(node.inputs[0].name).shape[-1]

        return ctxt, True


class LayerNormGradParser(iLayerNormParser):

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all(['epsilon' in node.attrs, len(node.inputs) == 4, len(node.outputs) == 1])

        if ret:
            self.operatorRepresentation['epsilon'] = node.attrs['epsilon']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ['grad_in', 'data_in', 'weight', 'bias']
        outputs = ['grad_out']

        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.operatorRepresentation['lastDimLength'] = ctxt.lookup(node.inputs[0].name).shape[-1]

        return ctxt, True


class MatMulParser(NodeParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__()
        self.noBiasHoisting = noBiasHoisting

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all([len(node.inputs) >= 2, len(node.outputs) == 1])

        # Assign GEMM-like attributes to be able to reuse same kernel binding
        if ret:
            self.operatorRepresentation['alpha'] = 1
            self.operatorRepresentation['beta'] = 1
            self.operatorRepresentation['transB'] = 0
            self.operatorRepresentation['transA'] = 0

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        ret = True

        inputs = ['A', 'B']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs):
            if idx < len(inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        # Store the input and output shapes in the operator representation
        self.operatorRepresentation['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.operatorRepresentation['A_shape'] = ctxt.lookup(node.inputs[0].name).shape
        self.operatorRepresentation['B_shape'] = ctxt.lookup(node.inputs[1].name).shape
        self.operatorRepresentation['data_out_shape'] = ctxt.lookup(node.outputs[0].name).shape

        # Store the matrix dimensions in the operator representation
        self.operatorRepresentation['M'] = ctxt.lookup(
            node.inputs[0].name).shape[(-2 + self.operatorRepresentation['transA'])]
        self.operatorRepresentation['N'] = ctxt.lookup(
            node.inputs[0].name).shape[(-1 - self.operatorRepresentation['transA'])]
        self.operatorRepresentation['O'] = ctxt.lookup(
            node.inputs[1].name).shape[(-1 - self.operatorRepresentation['transB'])]

        # SCHEREMO: Assert that reduction dimension is the same on both matrices
        ret = ret and (self.operatorRepresentation['N'] == ctxt.lookup(
            node.inputs[1].name).shape[-2 + self.operatorRepresentation['transB']])

        # Check if the batch dimensions are compatible
        self.operatorRepresentation['batch_A'] = np.prod(ctxt.lookup(node.inputs[0].name).shape[:-2])
        self.operatorRepresentation['batch_B'] = np.prod(ctxt.lookup(node.inputs[1].name).shape[:-2])

        self.operatorRepresentation['batch'] = max(self.operatorRepresentation['batch_A'],
                                                   self.operatorRepresentation['batch_B'])

        assert (self.operatorRepresentation["batch_A"] == self.operatorRepresentation["batch_B"]) or (
            self.operatorRepresentation["batch_A"] == 1
        ) or (
            self.operatorRepresentation["batch_B"] == 1
        ), "Incompatible dimensions for input matrices. Broadcasting not yet supported for dimensions larger than 1 on one of the inputs, or equal dimensions between the 2."

        # Create flags for same dimension between each input matrix and the final batch dimension
        self.operatorRepresentation['A_batched'] = (self.operatorRepresentation['batch'] == np.prod(
            ctxt.lookup(node.inputs[0].name).shape[:-2]))
        self.operatorRepresentation['W_batched'] = self.operatorRepresentation['B_batched'] = (
            self.operatorRepresentation['batch'] == np.prod(ctxt.lookup(node.inputs[1].name).shape[:-2]))

        return ctxt, ret


class RQMatMulParser(MatMulParser, RQSParserInterface):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)
        self.noBiasHoisting = noBiasHoisting

    def parseNode(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parseNode(self, node)
        ret_matmul = MatMulParser.parseNode(self, node)

        ret = all([
            ret_rqs == True,
            ret_matmul == True,
            len(node.inputs) == 4,
            len(node.outputs) == 1,
        ])

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:
            inputs = ['A', 'B', 'add', 'mul']
            outputs = ['data_out']

            for idx, inputNode in enumerate(node.inputs):
                self.operatorRepresentation[inputs[idx]] = newCtxt.lookup(inputNode.name).name
            for idx, outputNode in enumerate(node.outputs):
                self.operatorRepresentation[outputs[idx]] = newCtxt.lookup(outputNode.name).name

        return newCtxt, ret


# This parser combines Matmul nodes and GEMM nodes to the more general GEMM nodes
class GEMMParser(MatMulParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all([
            len(node.inputs) >= 2,
            len(node.outputs) == 1,
        ])

        # This is a GEMM node:
        if ret:

            if 'alpha' in node.attrs:
                self.operatorRepresentation['alpha'] = node.attrs['alpha']
            else:
                self.operatorRepresentation['alpha'] = 1

            if 'beta' in node.attrs:
                self.operatorRepresentation['beta'] = node.attrs['beta']
            else:
                self.operatorRepresentation['beta'] = 1

            if 'transA' in node.attrs:
                self.operatorRepresentation['transA'] = node.attrs['transA']
            else:
                self.operatorRepresentation['transA'] = 0

            if 'transB' in node.attrs:
                self.operatorRepresentation['transB'] = node.attrs['transB']
            else:
                self.operatorRepresentation['transB'] = 0

            if len(node.inputs) == 2 and not self.noBiasHoisting:
                C = gs.Constant(f"{node.name}_C", np.zeros((1,)))
                node.inputs.append(C)

            return True
        # This might be a matmul node -> Cast up
        else:
            return False

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        # We are a true GEMM
        if ret:
            inputs = ['A', 'B']
            outputs = ['data_out']

            for idx, inputNode in enumerate(node.inputs):
                if idx < len(inputs):
                    self.operatorRepresentation[inputs[idx]] = newCtxt.lookup(inputNode.name).name
            for idx, outputNode in enumerate(node.outputs):
                self.operatorRepresentation[outputs[idx]] = newCtxt.lookup(outputNode.name).name

            if len(node.inputs) == 3:
                # Compute bias name and shape if present in the inputs
                self.operatorRepresentation['C'] = newCtxt.lookup(node.inputs[2].name).name
                self.operatorRepresentation['C_shape'] = newCtxt.lookup(node.inputs[2].name).shape

                # Create flag for same dimension between bias matrix and the final batch dimension
                self.operatorRepresentation['C_batched'] = (self.operatorRepresentation['batch'] == np.prod(
                    newCtxt.lookup(node.inputs[2].name).shape[:-2]))

            self.operatorRepresentation['size'] = np.prod(newCtxt.lookup(node.inputs[0].name).shape)

        return newCtxt, ret


class RQGEMMParser(GEMMParser, RQSParserInterface):

    def __init__(self, noBiasHoisting = True):
        self.noBiasHoisting = noBiasHoisting
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):
        ret_rqs = RQSParserInterface.parseNode(self, node)
        ret_matmul = GEMMParser.parseNode(self, node)

        ret = all([
            ret_rqs == True,
            ret_matmul == True,
            len(node.inputs) == 5,
            len(node.outputs) == 1,
        ])

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        # We are a true GEMM
        if ret:
            inputs = ['A', 'B', 'C', 'add', 'mul']
            outputs = ['data_out']

            for idx, inputNode in enumerate(node.inputs):
                if idx < len(inputs):
                    self.operatorRepresentation[inputs[idx]] = newCtxt.lookup(inputNode.name).name
            for idx, outputNode in enumerate(node.outputs):
                self.operatorRepresentation[outputs[idx]] = newCtxt.lookup(outputNode.name).name

            if len(node.inputs) == 5:
                self.operatorRepresentation['C'] = newCtxt.lookup(node.inputs[2].name).name
            elif not self.noBiasHoisting:
                values = np.zeros((1))
                zeroTensor = gs.Constant(f'{node.name}_C_Tensor', values = values)
                newCtxt.hoistConstant(zeroTensor)
                self.operatorRepresentation['C'] = f'{node.name}_C_Tensor'

        return newCtxt, ret


class DummyParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = []
        outputs = []
        for i in node.inputs:
            inputs.append(ctxt.lookup(i.name))
        for i in node.outputs:
            outputs.append(ctxt.lookup(i.name))

        self.operatorRepresentation['data_in'] = inputs[0].name
        self.operatorRepresentation['data_out'] = outputs[0].name
        self.operatorRepresentation['size'] = np.prod(inputs[0].shape)

        return ctxt, True


class IntegerDivParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([
            len(node.inputs) >= 2,
            len(node.outputs) == 1,
            'Delta' in node.attrs,
            'eps' in node.attrs,
            'eta' in node.attrs,
        ])

        if ret:
            self.operatorRepresentation['Delta'] = node.attrs['Delta']
            self.operatorRepresentation['eps'] = node.attrs['eps']
            self.operatorRepresentation['eta'] = node.attrs['eta']

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ["A", "B"]
        outputs = ["C"]
        for idx, inputNode in enumerate(node.inputs):
            if idx < len(inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        self.operatorRepresentation['sizeA'] = np.prod(ctxt.lookup(self.operatorRepresentation['A']).shape)
        self.operatorRepresentation['sizeB'] = np.prod(ctxt.lookup(self.operatorRepresentation['B']).shape)

        for idx, (a, b) in enumerate(
                zip(
                    ctxt.lookup(self.operatorRepresentation['A']).shape,
                    ctxt.lookup(self.operatorRepresentation['B']).shape)):
            if a != b:
                self.operatorRepresentation['nomStep'] = np.prod(
                    ctxt.lookup(self.operatorRepresentation['A']).shape[idx:])
                self.operatorRepresentation['denomStep'] = np.prod(
                    ctxt.lookup(self.operatorRepresentation['B']).shape[idx:])
                break

        return ctxt, True


class PowParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        return node.op == 'Pow' and len(node.inputs) == 2 and len(node.outputs) == 1

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        # Lookup both inputs (data and exponent)
        data_in = ctxt.lookup(node.inputs[0].name)
        exponent_tensor = ctxt.lookup(node.inputs[1].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['exponent'] = exponent_tensor.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = int(np.prod(data_in.shape))

        return ctxt, True


class DivParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        inputs = ["A", "B"]
        outputs = ["C"]
        for idx, inputNode in enumerate(node.inputs):
            if idx < len(inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = ctxt.lookup(outputNode.name).name

        self.operatorRepresentation['size'] = np.prod(ctxt.lookup(self.operatorRepresentation['A']).shape)

        return ctxt, True


class RQIntegerDivParser(IntegerDivParser, RQSParserInterface):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        ret = RQSParserInterface.parseNode(self, node)

        if ret:
            ret = IntegerDivParser.parseNode(self, node)

        wellFormed = all([
            len(node.inputs) == 5,
        ])

        if ret:
            return wellFormed

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:
        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        inputs = ["A", "B", "requant_mul", "requant_add", "requant_div"]
        outputs = ["C"]
        for idx, inputNode in enumerate(node.inputs):
            self.operatorRepresentation[inputs[idx]] = newCtxt.lookup(inputNode.name).name
        for idx, outputNode in enumerate(node.outputs):
            self.operatorRepresentation[outputs[idx]] = newCtxt.lookup(outputNode.name).name

        return newCtxt, ret


class DebugParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 1, len(node.outputs) == 1],)

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_in.shape)

        wellFormed = False
        if len(data_in.shape) == 4:
            wellFormed = True
            self.operatorRepresentation['batch'] = data_in.shape[0]
            if channels_first:
                self.operatorRepresentation['dim_im_in_ch'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_x'] = data_in.shape[2]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[3]
                self.operatorRepresentation['dim_im_out_ch'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_x'] = data_out.shape[2]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[3]
            else:
                self.operatorRepresentation['dim_im_in_x'] = data_in.shape[1]
                self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
                self.operatorRepresentation['dim_im_in_ch'] = data_in.shape[3]
                self.operatorRepresentation['dim_im_out_x'] = data_out.shape[1]
                self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]
                self.operatorRepresentation['dim_im_out_ch'] = data_out.shape[3]

        if len(data_in.shape) == 3:
            wellFormed = True
            self.operatorRepresentation['batch'] = data_in.shape[0]
            self.operatorRepresentation['dim_im_in_ch'] = 1
            self.operatorRepresentation['dim_im_in_x'] = data_in.shape[1]
            self.operatorRepresentation['dim_im_in_y'] = data_in.shape[2]
            self.operatorRepresentation['dim_im_out_ch'] = 1
            self.operatorRepresentation['dim_im_out_x'] = data_out.shape[1]
            self.operatorRepresentation['dim_im_out_y'] = data_out.shape[2]

        if len(data_in.shape) == 2:
            wellFormed = True
            self.operatorRepresentation['batch'] = data_in.shape[0]
            self.operatorRepresentation['dim_im_in_x'] = 1
            self.operatorRepresentation['dim_im_out_x'] = 1
            self.operatorRepresentation['dim_im_in_ch'] = 1
            self.operatorRepresentation['dim_im_out_ch'] = 1
            self.operatorRepresentation['dim_im_in_y'] = data_in.shape[1]
            self.operatorRepresentation['dim_im_out_y'] = data_out.shape[1]

        return ctxt, wellFormed


class GenericMaxPool2DParser(MaxPool2DParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        wellFormed = super().parseNode(node)
        if wellFormed:
            ret = all([
                all([pad == 0 for pad in self.operatorRepresentation['pads']]), self.operatorRepresentation['ceil_mode']
                == 0
            ],)

            return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        return newCtxt, ret


class GenericConv1DParser(Conv1DParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):
        wellFormed = super().parseNode(node)

        if wellFormed:
            ret = all([
                # Make sure padding is square
                self.operatorRepresentation['group'] == 1,
                self.operatorRepresentation['pads'][0] == self.operatorRepresentation['pads'][1],
                self.operatorRepresentation['pads'][0] == 0,
                all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
            ])

            return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) > 2:
                inputs.append("bias")
                self.operatorRepresentation["has_bias"] = 1
            else:
                self.operatorRepresentation["has_bias"] = 0
                self.operatorRepresentation["bias"] = "NULL"

            for idx, inputNode in enumerate(node.inputs):
                if idx >= len(inputs):
                    raise IndexError(
                        f"Index {idx} out of range for inputs of length {len(inputs)} in node {inputNode.name}")

                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name

            return newCtxt, True

        return ctxt, False


class GenericDWConv1DParser(Conv1DParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):
        wellFormed = super().parseNode(node)

        if wellFormed:
            ret = all([
                # Make sure padding is square
                self.operatorRepresentation['pads'][0] == self.operatorRepresentation['pads'][1],
                self.operatorRepresentation['pads'][0] == 0,
                all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
            ])

            return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']
            for idx, inputNode in enumerate(node.inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name

            if self.operatorRepresentation['group'] == self.operatorRepresentation['ch_im_in']:
                return newCtxt, True

        return ctxt, False


class GenericConv2DParser(Conv2DParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):
        wellFormed = super().parseNode(node)

        if wellFormed:
            ret = all([
                # Make sure padding is square
                self.operatorRepresentation['group'] == 1,
                self.operatorRepresentation['pads'][0] == self.operatorRepresentation['pads'][2],
                self.operatorRepresentation['pads'][1] == self.operatorRepresentation['pads'][3],
                self.operatorRepresentation['pads'][0] == self.operatorRepresentation['pads'][1],
                self.operatorRepresentation['pads'][0] == 0,
                all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
            ])

            return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) > 2:
                inputs.append("bias")
                self.operatorRepresentation["has_bias"] = "true"
            else:
                self.operatorRepresentation["has_bias"] = "false"
                self.operatorRepresentation["bias"] = "NULL"

            for idx, inputNode in enumerate(node.inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name

            return newCtxt, True
        else:
            return ctxt, False

        assert len(node.inputs
                  ) == 2, f'Supports only parsing 2 input tensors, data_in and weight. Received: {len(node.inputs)}'
        for node, sym_name in zip(node.inputs, ['data_in', 'weight']):
            self.operatorRepresentation[sym_name] = ctxt.lookup(node.name).name

        return newCtxt, True


class GenericDWConv2DParser(Conv2DParser):

    def __init__(self, noBiasHoisting = True):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):
        wellFormed = super().parseNode(node)

        if wellFormed:
            ret = all([
                # Make sure padding is square
                self.operatorRepresentation['pads'][0] == self.operatorRepresentation['pads'][2],
                self.operatorRepresentation['pads'][1] == self.operatorRepresentation['pads'][3],
                self.operatorRepresentation['pads'][0] == self.operatorRepresentation['pads'][1],
                self.operatorRepresentation['pads'][0] == 0,
                all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
            ])

            return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight']

            # Handle bias, if present
            if len(node.inputs) > 2:
                inputs.append("bias")
                self.operatorRepresentation["has_bias"] = "true"
            else:
                self.operatorRepresentation["has_bias"] = "false"
                self.operatorRepresentation["bias"] = "NULL"

            for idx, inputNode in enumerate(node.inputs):
                self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name

            if self.operatorRepresentation['group'] == self.operatorRepresentation['ch_im_in']:
                return newCtxt, True

        return ctxt, False


class GenericGEMMParser(GEMMParser):

    def __init__(self, noBiasHoisting = False):
        super().__init__(noBiasHoisting)

    def parseNode(self, node: gs.Node) -> (bool):

        wellFormed = super().parseNode(node)
        return wellFormed

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        newCtxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        if ret:
            # Try to scale A offline if possible, else fail
            if not self.operatorRepresentation['alpha'].is_integer():
                nameA = self.operatorRepresentation['A']
                if newCtxt.is_global(nameA) and isinstance(newCtxt.lookup(nameA), ConstantBuffer):
                    A = newCtxt.lookup(nameA)
                    npA = np.asarray(A.values).reshape(A.shape)
                    newA = npA * self.operatorRepresentation['beta']
                    newCtxt.globalObjects[nameA].values = newA
                    self.operatorRepresentation['alpha'] = 1.0
                else:
                    return newCtxt, False
            # Try to scale B offline if possible, else fail
            if not self.operatorRepresentation['beta'].is_integer():
                nameB = self.operatorRepresentation['B']
                if newCtxt.is_global(nameB) and isinstance(newCtxt.lookup(nameB), ConstantBuffer):
                    B = newCtxt.lookup(nameB)
                    npB = np.asarray(B.values).reshape(B.shape)
                    newB = npB * self.operatorRepresentation['beta']
                    newCtxt.globalObjects[nameB].values = newB
                    self.operatorRepresentation['beta'] = 1.0
                else:
                    return newCtxt, False

            self.operatorRepresentation['alpha'] = int(self.operatorRepresentation['alpha'])
            self.operatorRepresentation['beta'] = int(self.operatorRepresentation['beta'])
            return newCtxt, True

        return ctxt, False


class RQAddParser(AddParser):

    def parseNode(self, node: gs.Node) -> bool:

        if not super().parseNode(node):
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
                self.operatorRepresentation['rqs1_n_levels'] = int(node.attrs['rqs1_n_levels'].values.item())
            else:
                self.operatorRepresentation['rqs1_n_levels'] = int(node.attrs['rqs1_n_levels_out'].values.item())
            self.operatorRepresentation['rqs1_mul'] = int(self._unpack_const(node.attrs['rqs1_mul']))
            self.operatorRepresentation['rqs1_add'] = int(self._unpack_const(node.attrs['rqs1_add']))
            self.operatorRepresentation['rqs1_signed'] = int(node.attrs['rqs1_signed'].values.item())
            self.operatorRepresentation['rqs1_log2D'] = int(math.log2(node.attrs['rqs1_div'].values))

            if 'rqs2_n_levels' in node.attrs:
                self.operatorRepresentation['rqs2_n_levels'] = int(node.attrs['rqs2_n_levels'].values.item())
            else:
                self.operatorRepresentation['rqs2_n_levels'] = int(node.attrs['rqs2_n_levels_out'].values.item())
            self.operatorRepresentation['rqs2_mul'] = int(self._unpack_const(node.attrs['rqs2_mul']))
            self.operatorRepresentation['rqs2_add'] = int(self._unpack_const(node.attrs['rqs2_add']))
            self.operatorRepresentation['rqs2_signed'] = int(node.attrs['rqs2_signed'].values.item())
            self.operatorRepresentation['rqs2_log2D'] = int(math.log2(node.attrs['rqs2_div'].values))

            if 'rqsOut_n_levels' in node.attrs:
                self.operatorRepresentation['rqsOut_n_levels'] = int(node.attrs['rqsOut_n_levels'].values.item())
            else:
                self.operatorRepresentation['rqsOut_n_levels'] = int(node.attrs['rqsOut_n_levels_out'].values.item())
            self.operatorRepresentation['rqsOut_mul'] = int(self._unpack_const(node.attrs['rqsOut_mul']))
            self.operatorRepresentation['rqsOut_add'] = int(self._unpack_const(node.attrs['rqsOut_add']))
            self.operatorRepresentation['rqsOut_signed'] = int(node.attrs['rqsOut_signed'].values.item())
            self.operatorRepresentation['rqsOut_log2D'] = int(math.log2(node.attrs['rqsOut_div'].values))

        return ret


class QuantParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> (bool):

        ret = all([
            'scale' in node.attrs, 'zero_point' in node.attrs, 'bit_width' in node.attrs,
            len(node.inputs) == 1,
            len(node.outputs) == 1
        ])

        if ret:
            self.operatorRepresentation['scale'] = float(self._unpack_const(node.attrs['scale']))
            self.operatorRepresentation['zero_point'] = float(self._unpack_const(node.attrs['zero_point']))
            self.operatorRepresentation['bit_width'] = int(self._unpack_const(node.attrs['bit_width']))

            # Handle optional signed attribute
            if 'signed' in node.attrs:
                self.operatorRepresentation['signed'] = bool(node.attrs['signed'])
            else:
                self.operatorRepresentation['signed'] = True  # Default to signed

            # Calculate min and max values based on bit_width and signed
            bit_width_int = self.operatorRepresentation['bit_width']
            if self.operatorRepresentation['signed']:
                self.operatorRepresentation['min_val'] = -(2**(bit_width_int - 1))
                self.operatorRepresentation['max_val'] = (2**(bit_width_int - 1)) - 1
            else:
                self.operatorRepresentation['min_val'] = 0
                self.operatorRepresentation['max_val'] = (2**bit_width_int) - 1

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_in.shape)

        return ctxt, True


class DequantParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        ret = all([
            'scale' in node.attrs, 'zero_point' in node.attrs, 'bit_width' in node.attrs,
            len(node.inputs) == 1,
            len(node.outputs) == 1
        ])

        if ret:
            self.operatorRepresentation['scale'] = float(self._unpack_const(node.attrs['scale']))
            self.operatorRepresentation['zero_point'] = float(self._unpack_const(node.attrs['zero_point']))
            self.operatorRepresentation['bit_width'] = int(self._unpack_const(node.attrs['bit_width']))

            self.operatorRepresentation['signed'] = bool(node.attrs['signed'])

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['size'] = np.prod(data_in.shape)

        return ctxt, True


class SoftmaxCrossEntropyLossParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        logits = ctxt.lookup(node.inputs[0].name)
        labels = ctxt.lookup(node.inputs[1].name)
        log_prob = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['logits'] = logits.name
        self.operatorRepresentation['labels'] = labels.name
        self.operatorRepresentation['log_prob'] = log_prob.name
        self.operatorRepresentation['batch'] = logits.shape[0]
        self.operatorRepresentation['num_classes'] = logits.shape[1]

        return ctxt, True


class SoftmaxCrossEntropyLossGradParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1])

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        log_prob = ctxt.lookup(node.inputs[0].name)
        labels = ctxt.lookup(node.inputs[1].name)
        grad = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['log_prob'] = log_prob.name
        self.operatorRepresentation['labels'] = labels.name
        self.operatorRepresentation['grad'] = grad.name
        self.operatorRepresentation['batch'] = log_prob.shape[0]  # RW: used for tiling
        self.operatorRepresentation['total_batch'] = log_prob.shape[0]  # RW: total batch num for normalization
        self.operatorRepresentation['num_classes'] = log_prob.shape[1]

        return ctxt, True


class SGDParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

        ret = all([len(node.inputs) == 2, len(node.outputs) == 1, 'lr' in node.attrs])

        return ret

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        weight = ctxt.lookup(node.inputs[0].name)
        grad = ctxt.lookup(node.inputs[1].name)
        weight_updated = ctxt.lookup(node.outputs[0].name)

        self.operatorRepresentation['weight'] = weight.name
        self.operatorRepresentation['grad'] = grad.name
        self.operatorRepresentation['weight_updated'] = weight_updated.name
        self.operatorRepresentation['size'] = np.prod(weight.shape)
        self.operatorRepresentation['lr'] = node.attrs['lr']

        return ctxt, True


class BatchNormParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:
        # Common Inputs: 5 (X, scale, B, mean, var)
        if len(node.inputs) < 5:
            return False

        # Save attributes (ONNX defaults when attributes are omitted)
        self.operatorRepresentation['epsilon'] = node.attrs.get('epsilon', 1e-5)
        self.operatorRepresentation['momentum'] = node.attrs.get('momentum', 0.9)
        self.operatorRepresentation['training_mode'] = node.attrs.get('training_mode', 0)

        return True

    def parseNodeCtxt(self, ctxt, node: gs.Node, channels_first: bool = True):
        inputs = ['data_in', 'scale', 'bias', 'mean', 'variance']
        outputs = ['data_out']

        for idx, inputNode in enumerate(node.inputs[:5]):
            self.operatorRepresentation[inputs[idx]] = ctxt.lookup(inputNode.name).name

        # Output (Y)
        self.operatorRepresentation[outputs[0]] = ctxt.lookup(node.outputs[0].name).name

        input_shape = ctxt.lookup(node.inputs[0].name).shape
        param_shape = ctxt.lookup(node.inputs[1].name).shape

        # The parameter length identifies the channel axis for mixed-layout graphs; ambiguous shapes use the
        # node's layout (ONNX: channels-first), not the platform default.
        channel_count = int(np.prod(param_shape)) if len(input_shape) >= 2 else None
        channels_first = resolveChannelsFirst(node, input_shape, channel_count, channels_first)

        # BatchNorm runs on flattened [N, C, L] for channels-first and [N, L, C]
        # for channels-last, where L covers all spatial positions.
        self.operatorRepresentation['batch_size'] = input_shape[0]
        self.operatorRepresentation['channel_size'] = input_shape[1] if channels_first else input_shape[-1]
        if channels_first:
            self.operatorRepresentation['window_size'] = int(np.prod(input_shape[2:]))
        else:
            self.operatorRepresentation['window_size'] = int(np.prod(input_shape[1:-1]))
        self.operatorRepresentation['channels_first'] = int(channels_first)

        return ctxt, True


class ConvTransposeParser(NodeParser):

    def __init__(self):
        super().__init__()

    def parseNode(self, node: gs.Node) -> bool:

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

        self.operatorRepresentation['auto_pad'] = auto_pad
        self.operatorRepresentation['group'] = group

        self.operatorRepresentation['dilations'] = node.attrs.get('dilations', None)  # default: ones
        self.operatorRepresentation['kernel_shape'] = node.attrs.get('kernel_shape', None)  # default from weights
        self.operatorRepresentation['output_padding'] = node.attrs.get('output_padding', None)  # default: zeros
        self.operatorRepresentation['output_shape'] = node.attrs.get('output_shape', None)  # overwrite pads
        self.operatorRepresentation['pads'] = node.attrs.get('pads', None)  # default: zeros
        self.operatorRepresentation['strides'] = node.attrs.get('strides', None)  # default: ones

        self.operatorRepresentation['nodeOp'] = node.op
        self.operatorRepresentation['nodeName'] = node.name

        return True

    def parseNodeCtxt(self, ctxt: NetworkContext, node: gs.Node, channels_first: bool = True):

        rep = self.operatorRepresentation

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

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        ctxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        if not ret:
            return ctxt, False

        rep = self.operatorRepresentation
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

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        ctxt, ret = super().parseNodeCtxt(ctxt, node, channels_first)
        if not ret:
            return ctxt, False

        rep = self.operatorRepresentation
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

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'Sqrt'


class CeilParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'Ceil'


class FloorParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'Floor'


class ClipParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        # Clip allows 1–3 inputs (optional min/max constants), so we can't use super()
        if node.op != 'Clip' \
            or len(node.outputs) != 1 \
            or (not (1 <= len(node.inputs) <= 3)):
            return False
        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        ctxt, ok = super().parseNodeCtxt(ctxt, node, channels_first)
        if not ok:
            return ctxt, False

        # defaults when optional inputs are omitted
        self.operatorRepresentation['min_val'] = -np.finfo(np.float32).max
        self.operatorRepresentation['max_val'] = np.finfo(np.float32).max

        # override defaults when min_val and max_val are available
        if len(node.inputs) > 1:
            if isinstance(node.inputs[1], gs.Constant):  # constant: just read it
                self.operatorRepresentation['min_val'] = float(node.inputs[1].values.item())
            else:  # variable: get name from context
                self.operatorRepresentation['min_val'] = ctxt.lookup(node.inputs[1].name).name
        if len(node.inputs) > 2:
            if isinstance(node.inputs[2], gs.Constant):  # constant: just read it
                self.operatorRepresentation['max_val'] = float(node.inputs[2].values.item())
            else:  # variable: get name from context
                self.operatorRepresentation['max_val'] = ctxt.lookup(node.inputs[2].name).name

        return ctxt, True


class ExpParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'Exp'


class TanhParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'Tanh'


class SigmoidParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'Sigmoid'


class SwishParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        if not (super().parseNode(node) and node.op == 'Swish'):
            return False
        self.operatorRepresentation['alpha'] = node.attrs.get('alpha', 1.0)
        return True


class HardSigmoidParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        if not (super().parseNode(node) and node.op == 'HardSigmoid'):
            return False
        self.operatorRepresentation['alpha'] = node.attrs.get('alpha', 0.2)
        self.operatorRepresentation['beta'] = node.attrs.get('beta', 0.5)
        return True


class HardSwishParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'HardSwish'


class EluParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        if not (super().parseNode(node) and node.op == 'Elu'):
            return False
        self.operatorRepresentation['alpha'] = node.attrs.get('alpha', 1.0)
        return True


class SeluParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        if not (super().parseNode(node) and node.op == 'Selu'):
            return False
        self.operatorRepresentation['alpha'] = node.attrs.get('alpha', 1.67326319217681884765625)
        self.operatorRepresentation['gamma'] = node.attrs.get('gamma', 1.05070102214813232421875)
        return True


class LeakyReluParser(UnaryElementWiseParser):

    def parseNode(self, node: gs.Node) -> bool:
        if not (super().parseNode(node) and node.op == 'LeakyRelu'):
            return False
        self.operatorRepresentation['alpha'] = node.attrs.get('alpha', 0.01)
        return True


class NormalizationParser(NodeParser):

    def parseNode(self, node: gs.Node) -> bool:
        if not all([
                len(node.inputs) == 3,
                len(node.outputs) == 1,
        ]):
            return False

        self.operatorRepresentation['epsilon'] = node.attrs.get('epsilon', 1e-5)

        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:
        data_in = ctxt.lookup(node.inputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['scale'] = ctxt.lookup(node.inputs[1].name).name
        self.operatorRepresentation['bias'] = ctxt.lookup(node.inputs[2].name).name
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = ctxt.lookup(node.outputs[0].name).name
        self.operatorRepresentation['batch_size'] = data_in.shape[0]
        self.operatorRepresentation['num_channels'] = data_in.shape[1]
        self.operatorRepresentation['spatial'] = np.prod(data_in.shape[2:])
        return ctxt, True


class InstanceNormParser(NormalizationParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'InstanceNormalization'


class GroupNormParser(NormalizationParser):

    def parseNode(self, node: gs.Node) -> bool:
        if not all([
                super().parseNode(node),
                node.op == 'GroupNormalization',
                'num_groups' in node.attrs,
        ]):
            return False
        self.operatorRepresentation['num_groups'] = node.attrs['num_groups']
        self.operatorRepresentation['stash_type'] = node.attrs.get('stash_type', 1)
        return True


class AveragePoolParser(NodeParser):

    def parseNode(self, node: gs.Node) -> bool:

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

        self.operatorRepresentation['kernel_shape'] = kernel_shape
        self.operatorRepresentation['auto_pad'] = auto_pad
        self.operatorRepresentation['ceil_mode'] = ceil_mode
        self.operatorRepresentation['count_include_pad'] = count_include_pad
        self.operatorRepresentation['dilations'] = dilations
        self.operatorRepresentation['strides'] = strides
        self.operatorRepresentation['pads'] = pads

        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name

        self.operatorRepresentation['batch_size'] = data_in.shape[0]
        self.operatorRepresentation['num_channels'] = data_in.shape[1]
        self.operatorRepresentation['data_out_size'] = int(np.prod(data_out.shape))

        spatial_shape = data_in.shape[2:]
        if len(self.operatorRepresentation['kernel_shape']) != len(spatial_shape):
            return ctxt, False

        if len(spatial_shape) == 1:
            self.operatorRepresentation['length'] = spatial_shape[0]
        elif len(spatial_shape) == 2:
            self.operatorRepresentation['height'] = spatial_shape[0]
            self.operatorRepresentation['width'] = spatial_shape[1]
        else:
            return ctxt, False

        return ctxt, True


class AveragePool1DParser(AveragePoolParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and len(node.attrs['kernel_shape']) == 1


class AveragePool2DParser(AveragePoolParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and len(node.attrs['kernel_shape']) == 2


class GlobalPoolParser(NodeParser):

    def parseNode(self, node: gs.Node) -> bool:
        return len(node.inputs) == 1 and len(node.outputs) == 1

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['batch_size'] = data_in.shape[0]
        self.operatorRepresentation['num_channels'] = data_in.shape[1]
        self.operatorRepresentation['spatial_size'] = np.prod(data_in.shape[2:])

        return ctxt, True


class GlobalAveragePoolParser(GlobalPoolParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'GlobalAveragePool'


class GlobalMaxPoolParser(GlobalPoolParser):

    def parseNode(self, node: gs.Node) -> bool:
        return super().parseNode(node) and node.op == 'GlobalMaxPool'


class ScatterParser(NodeParser):

    def parseNode(self, node: gs.Node) -> bool:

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

        self.operatorRepresentation['axis'] = axis
        self.operatorRepresentation['reduction'] = reduction

        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        indices = ctxt.lookup(node.inputs[1].name)
        updates = ctxt.lookup(node.inputs[2].name)
        data_out = ctxt.lookup(node.outputs[0].name)

        ndim = len(data_in.shape)
        axis = int(self.operatorRepresentation['axis'])
        if axis < 0:
            axis += ndim
        if not all([
                0 <= axis < ndim,
                list(data_out.shape) == list(data_in.shape),
                list(updates.shape) == list(indices.shape),
        ]):
            return ctxt, False

        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['indices'] = indices.name
        self.operatorRepresentation['updates'] = updates.name
        self.operatorRepresentation['data_out'] = data_out.name

        self.operatorRepresentation['ndim'] = ndim
        self.operatorRepresentation['data_shape'] = list(data_in.shape)
        self.operatorRepresentation['indices_shape'] = list(indices.shape)

        return ctxt, True


class Col2ImParser(NodeParser):

    def parseNode(self, node: gs.Node) -> bool:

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

        self.operatorRepresentation['col_dims'] = col_dims
        self.operatorRepresentation['image_shape'] = image_shape
        self.operatorRepresentation['block_shape'] = block_shape
        self.operatorRepresentation['spatial_dims'] = spatial_dims
        self.operatorRepresentation['dilations'] = dilations
        self.operatorRepresentation['pads'] = pads
        self.operatorRepresentation['strides'] = strides

        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

        data_in: VariableBuffer = ctxt.lookup(node.inputs[0].name)
        data_out: VariableBuffer = ctxt.lookup(node.outputs[0].name)

        image_shape: list = self.operatorRepresentation['image_shape']
        block_shape: list = self.operatorRepresentation['block_shape']
        col_dims: list = self.operatorRepresentation['col_dims']

        if len(data_in.shape) != 3 or len(data_out.shape) != 2 + len(image_shape):
            return ctxt, False

        N, C = data_out.shape[0], data_out.shape[1]
        block_volume = int(np.prod(block_shape))
        L = int(np.prod(col_dims))

        if list(data_in.shape) != [N, C * block_volume, L]:
            return ctxt, False

        if list(data_out.shape) != [N, C] + image_shape:
            return ctxt, False

        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['batch_size'] = N
        self.operatorRepresentation['channels'] = C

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

    def parseNode(self, node: gs.Node) -> bool:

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

        self.operatorRepresentation['antialias'] = antialias
        self.operatorRepresentation['axes'] = axes
        self.operatorRepresentation['coord_mode'] = coord_mode
        self.operatorRepresentation['cubic_coeff_a'] = cubic_coeff_a
        self.operatorRepresentation['exclude_outside'] = exclude_outside
        self.operatorRepresentation['extrapolation_value'] = extrapolation_value
        self.operatorRepresentation['keep_aspect_ratio_policy'] = keep_aspect_ratio_policy
        self.operatorRepresentation['mode'] = mode
        self.operatorRepresentation['nearest_mode'] = nearest_mode

        return True

    def parseNodeCtxt(self,
                      ctxt: NetworkContext,
                      node: gs.Node,
                      channels_first: bool = True) -> Tuple[NetworkContext, bool]:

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

        self.operatorRepresentation['data_in'] = data_in.name
        self.operatorRepresentation['data_out'] = data_out.name
        self.operatorRepresentation['batch_size'] = data_in.shape[0]
        self.operatorRepresentation['channels'] = data_in.shape[1]
        self.operatorRepresentation['spatial_dims'] = len(data_in.shape[2:])
        self.operatorRepresentation['input_shape'] = list(data_in.shape[2:])
        self.operatorRepresentation['output_shape'] = list(data_out.shape[2:])
        self.operatorRepresentation['roi'] = _roi
        self.operatorRepresentation['scales'] = scales.values.tolist() if has_scales else None
        self.operatorRepresentation['sizes'] = sizes.values.tolist() if has_sizes else None

        return ctxt, True
