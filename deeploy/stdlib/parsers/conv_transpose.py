# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import ConstantBuffer, NetworkContext, NodeParser, VariableBuffer


class ConvTransposeParser(NodeParser):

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

        # fill op_repr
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
