# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser, VariableBuffer
from deeploy.logging import DEFAULT_LOGGER as log


class ConcatParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['axis' in node.attrs, len(node.inputs) >= 2, len(node.outputs) == 1]):
            return False

        self.op_repr['axis'] = node.attrs['axis']

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_out = ctxt.lookup(node.outputs[0].name)
        self.op_repr['data_out'] = data_out.name

        for idx, _inp in enumerate(node.inputs):
            self.op_repr[f'data_in_{idx+1}'] = ctxt.lookup(_inp.name).name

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


class SliceParser(NodeParser):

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

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['perm' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1]):
            return False

        self.op_repr['perm'] = node.attrs['perm']

        return True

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


class PadParser(NodeParser):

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

        # An omitted constant_value (empty input name) also means 0, but
        # the framework resolves every node input by name
        # (NodeParser.parse_inputs, type checking), which fails for the
        # nameless tensor. Reject it explicitly.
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

        # The opset-11+ constant inputs (pads, constant_value) were
        # decoded into 'pads' / 'value' by parse_node and the templates
        # only use those. Exclude the tensors from allocation, tiling
        # and code generation, as for the ReduceMean / ReduceSum axes,
        # and do not reference them in the op_repr. The Pad bindings
        # still declare their types, because binding reads the type of
        # every global node input.
        for const_input in node.inputs[1:]:
            const_buffer = ctxt.lookup(const_input.name)
            const_buffer._live = False
            const_buffer._deploy = False

        return ctxt, True


class Pad2DParser(PadParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        # pads is in ONNX order [N, C, H, W begin, N, C, H, W end].
        # NCHWtoNHWCPadPass transposes the data but not pads, so this
        # order holds for both layouts.
        pads = self.op_repr['pads']
        if not (len(pads) == 8 and pads[0] == 0 and pads[4] == 0 and pads[1] == 0 and pads[5] == 0):
            return False

        # The kernels only receive the begin pads. Asymmetric W padding
        # is handled through the output width, but the Generic NCHW
        # kernel and the untiled PULPOpen kernel assume end == begin
        # for H.
        if pads[2] != pads[6]:
            log.warning(f"Pad node '{node.name}': asymmetric H padding (begin {pads[2]}, end {pads[6]}) is "
                        "not supported by the Pad2D kernels")
            return False

        self.op_repr['pad_x'] = int(pads[3])
        self.op_repr['pad_y'] = int(pads[2])

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return new_ctxt, False

        data_in = new_ctxt.lookup(node.inputs[0].name)
        data_out = new_ctxt.lookup(node.outputs[0].name)
        if len(data_in.shape) != 4:
            return new_ctxt, False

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

        return new_ctxt, True


class Pad1DParser(PadParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        # pads is in ONNX order [N, C, L begin, N, C, L end] for both
        # layouts (see Pad2DParser). The kernels read the begin pad and
        # the output length, so asymmetric L padding is supported.
        pads = self.op_repr['pads']
        if not (len(pads) == 6 and pads[0] == 0 and pads[3] == 0 and pads[1] == 0 and pads[4] == 0):
            return False

        self.op_repr['pad_y'] = int(pads[2])
        self.op_repr['pad_x'] = 0

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return new_ctxt, False

        data_in = new_ctxt.lookup(node.inputs[0].name)
        data_out = new_ctxt.lookup(node.outputs[0].name)
        if len(data_in.shape) != 3:
            return new_ctxt, False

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

        return new_ctxt, True


class GatherParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not (len(node.inputs) == 2 and len(node.outputs) == 1):
            return False

        indices_shape = node.inputs[1].shape
        assert np.prod(indices_shape) == 1, f"Only indices of size 1 supported. Got indices of shape {indices_shape}"

        self.op_repr['axis'] = node.attrs.get('axis', 0)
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

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['axis' in node.attrs, len(node.inputs) == 1, len(node.outputs) == 1]):
            return False

        self.op_repr['axis'] = node.attrs['axis']

        return True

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

    def parse_node(self, node: gs.Node) -> bool:

        # ONNX v11: 'axes' is a node attribute
        if 'axes' in node.attrs:
            if not all([len(node.inputs) == 1, len(node.outputs) == 1]):
                return False

            axes_attr = node.attrs['axes']
            self.op_repr['axes'] = [int(axes_attr)] if isinstance(axes_attr, int) \
                else [int(a) for a in axes_attr]
            return True

        # ONNX v13+: 'axes' becomes an input with the data, read in
        # parse_node_ctxt.
        # Source: https://onnx.ai/onnx/operators/onnx__Unsqueeze.html
        return all([len(node.inputs) == 2, len(node.outputs) == 1])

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


class ReshapeParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        return all([len(node.inputs) == 2, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        for tensor, sym_name in zip(node.inputs, ['data_in', 'shape']):
            self.op_repr[sym_name] = ctxt.lookup(tensor.name).name
        for tensor, sym_name in zip(node.outputs, ['data_out']):
            self.op_repr[sym_name] = ctxt.lookup(tensor.name).name
        return ctxt, True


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
