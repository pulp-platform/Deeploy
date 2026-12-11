# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser


class MaxPoolParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                'ceil_mode' in node.attrs,
                'kernel_shape' in node.attrs,
                'pads' in node.attrs,
                'strides' in node.attrs,
                len(node.inputs) == 1,
                len(node.outputs) >= 1,
                all([stride > 0 for stride in node.attrs['strides']]),
        ]):
            return False

        self.op_repr['ceil_mode'] = node.attrs['ceil_mode']
        self.op_repr['pads'] = node.attrs['pads']
        self.op_repr['kernel_shape'] = node.attrs['kernel_shape']
        self.op_repr['strides'] = node.attrs['strides']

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

        return ctxt, True


class MaxPool1DParser(MaxPoolParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        pads = self.op_repr['pads']
        kernel_shape = self.op_repr['kernel_shape']
        strides = self.op_repr['strides']
        # 1D: pads has length 2, kernel_shape and strides length 1
        if not all([len(pads) == 2, len(kernel_shape) == 1, len(strides) == 1]):
            return False

        self.op_repr['padding_y'] = int(pads[0])
        self.op_repr['padding_y_right'] = int(pads[1])
        self.op_repr['stride_y'] = int(strides[0])
        self.op_repr['dim_kernel_y'] = int(kernel_shape[0])

        return True

    def parse_node_ctxt(self, ctxt, node, channels_first = True):
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return ctxt, False

        data_in = new_ctxt.lookup(self.op_repr['data_in'])
        data_out = new_ctxt.lookup(self.op_repr['data_out'])
        if not all([len(data_in.shape) == 3, len(data_out.shape) == 3]):
            return ctxt, False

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

        return new_ctxt, True


class MaxPool2DParser(MaxPoolParser):
    """Use x/y for height/width, matching the spatial order in ONNX and the tiler."""

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        pads = self.op_repr['pads']
        kernel_shape = self.op_repr['kernel_shape']
        strides = self.op_repr['strides']
        if not all([len(pads) == 4, len(kernel_shape) == 2, len(strides) == 2]):
            return False

        self.op_repr['padding_x'] = int(self.op_repr['pads'][0])
        self.op_repr['padding_y'] = int(self.op_repr['pads'][1])
        # Directional padding names follow top/left/bottom/right in
        # ONNX pads.
        self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
        self.op_repr['padding_x_left'] = int(self.op_repr['pads'][1])
        self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][2])
        self.op_repr['padding_x_right'] = int(self.op_repr['pads'][3])
        self.op_repr['stride_x'] = int(self.op_repr['strides'][0])
        self.op_repr['stride_y'] = int(self.op_repr['strides'][1])
        self.op_repr['dim_kernel_x'] = int(self.op_repr['kernel_shape'][0])
        self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][1])

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return new_ctxt, False

        data_in = new_ctxt.lookup(self.op_repr['data_in'])
        data_out = new_ctxt.lookup(self.op_repr['data_out'])
        if not all([len(data_in.shape) == 4, len(data_out.shape) == 4]):
            return new_ctxt, False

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

        return new_ctxt, True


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


class GenericMaxPool2DParser(MaxPool2DParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        return all([all([pad == 0 for pad in self.op_repr['pads']]), self.op_repr['ceil_mode'] == 0])
