# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.deeploy_types import NetworkContext
from deeploy.targets.generic.parsers import Conv2DParser, ConvParser, RQSParserInterface


class NeurekaConv2DBaseParser(Conv2DParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        if not all([
                # No dilation support
                self.op_repr['dilations'] == [1, 1],
                # Channels have to be last
                'channels_first' in self.op_repr and not self.op_repr['channels_first'],
                # Expect "weight_offset" attribute in the node
                "weight_offset" in node.attrs,
        ]):
            return False

        self.op_repr['padding_y_top'] = int(self.op_repr['pads'][0])
        self.op_repr['padding_x_left'] = int(self.op_repr['pads'][1])
        self.op_repr['padding_y_bottom'] = int(self.op_repr['pads'][2])
        self.op_repr['padding_x_right'] = int(self.op_repr['pads'][3])
        self.op_repr['weight_offset'] = int(self._unpack_const(node.attrs["weight_offset"]))

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        # LMACAN: Cannot reuse the Conv2DParser's parserNodeCtxt because it requires the weight shape
        #         to be of length 4 whereas neureka does a specific weight encoding so the shape
        #         ends up being equal to 3.
        new_ctxt, ret = ConvParser.parse_node_ctxt(self, ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        # LMACAN: c/p of Conv2DParser's parserNodeCtxt but with a different weight shape check
        #         and enforcing that the channels_first is false
        data_in = new_ctxt.lookup(self.op_repr['data_in'])
        data_out = new_ctxt.lookup(self.op_repr['data_out'])
        # MARCHIOA: weight depends on the type of convolution so it requires to be parsed by the child parsers
        #           - PW -> 3-dim
        #           - DW -> 4-dim
        #           - Dense -> 4-dim
        # weight = newCtxt.lookup(self.operatorRepresentation['weight'])

        if not all([
                channels_first == False,
                len(data_in.shape) == 4,
                # # LMACAN: weight shape should be equal to 3 because we have to do the neureka's
                # #         special weight encoding
                # len(weight.shape) == 3,
        ]):
            return new_ctxt, False

        self.op_repr['batch'] = data_in.shape[0]
        self.op_repr['dim_im_in_x'] = data_in.shape[1]
        self.op_repr['dim_im_in_y'] = data_in.shape[2]
        self.op_repr['ch_im_in'] = data_in.shape[3]
        self.op_repr['dim_im_out_x'] = data_out.shape[1]
        self.op_repr['dim_im_out_y'] = data_out.shape[2]
        self.op_repr['ch_im_out'] = data_out.shape[3]

        # No requantization
        self.op_repr['mul'] = 'NULL'
        self.op_repr['add'] = 'NULL'
        self.op_repr['shift'] = 'NULL'

        return new_ctxt, True


class NeurekaDWConv2DParser(NeurekaConv2DBaseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        weights = node.inputs[1]

        # weigths reshaped by the weigths encoder into
        # (cout, cinMajor, bits, weightBandwidthBytes)
        # where:
        # - cout: 1 by definition (it is cin from ONNX)
        # - cinMajor: number of tiles over the channels
        # - bits: weight bit width (only 8 is supported)
        # - weightBandwidthBytes: which is 32 in Siracusa
        if not all([
                self.op_repr['kernel_shape'] == [3, 3],
                len(weights.shape) == 4,
                weights.shape[0] == 1,  # ch_im_out
        ]):
            return False

        return True

    def parse_node_ctxt(self, ctxt, node, channels_first = True):

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return new_ctxt, False

        weight = new_ctxt.lookup(self.op_repr['weight'])
        if not (len(weight.shape) == 4):
            return new_ctxt, False

        return new_ctxt, True


class NeurekaRQSDWConv2DParser(NeurekaDWConv2DParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
        ret = all([
            RQSParserInterface.parse_node(self, node),
            NeurekaDWConv2DParser.parse_node(self, node),
        ])

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        inputs = ['data_in', 'weight', 'mul', 'add']
        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

        return new_ctxt, True


class NeurekaPWConv2DParser(NeurekaConv2DBaseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        if not all([
                self.op_repr['kernel_shape'] == [1, 1],
                self.op_repr['group'] == 1,
        ]):
            return False

        return True

    def parse_node_ctxt(self, ctxt, node, channels_first = True):

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return new_ctxt, False

        weight = new_ctxt.lookup(self.op_repr['weight'])
        if not (len(weight.shape) == 3):
            return new_ctxt, False

        return new_ctxt, True


class NeurekaRQSPWConv2DParser(NeurekaPWConv2DParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
        ret = all([
            RQSParserInterface.parse_node(self, node),
            NeurekaPWConv2DParser.parse_node(self, node),
        ])
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        data_in = ctxt.lookup(node.inputs[0].name)
        weight = ctxt.lookup(node.inputs[1].name)
        mul = ctxt.lookup(node.inputs[2].name)
        add = ctxt.lookup(node.inputs[3].name)

        # The Neureka PW conv's RQS unit only supports per-tensor or
        # per-output-channel requantization: mul/add must have either 1
        # element or one element per output channel (weight's dim 0).
        out_channels = weight.shape[0]
        for tensor in (mul, add):
            size = int(np.prod(tensor.shape))
            if size not in (1, out_channels):
                return ctxt, False

        self.op_repr['data_in'] = data_in.name
        self.op_repr['weight'] = weight.name
        self.op_repr['mul'] = mul.name
        self.op_repr['add'] = add.name

        return new_ctxt, True


class NeurekaDenseConv2DParser(NeurekaConv2DBaseParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        if not all([
                self.op_repr['kernel_shape'] == [3, 3],
                self.op_repr['group'] == 1,
        ]):
            return False

        return True

    def parse_node_ctxt(self, ctxt, node, channels_first = True):

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ret:
            return new_ctxt, False

        weight = new_ctxt.lookup(self.op_repr['weight'])
        if not (len(weight.shape) == 4):
            return new_ctxt, False

        return new_ctxt, True


class NeurekaRQSDenseConv2DParser(NeurekaDenseConv2DParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
        ret = all([
            RQSParserInterface.parse_node(self, node),
            NeurekaDenseConv2DParser.parse_node(self, node),
        ])
        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        inputs = ['data_in', 'weight', 'mul', 'add']
        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

        return new_ctxt, True
