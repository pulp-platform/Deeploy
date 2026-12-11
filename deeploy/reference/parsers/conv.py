# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser
from deeploy.reference.parsers.quantization import RQSParserInterface


class ConvParser(NodeParser):

    def __init__(self, no_bias_hoisting):
        super().__init__()
        self.no_bias_hoisting = no_bias_hoisting

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                'dilations' in node.attrs,
                'group' in node.attrs,
                'pads' in node.attrs,
                'strides' in node.attrs,
                len(node.outputs) == 1,
        ]):
            return False

        self.op_repr['group'] = node.attrs['group']
        self.op_repr['pads'] = node.attrs['pads']
        self.op_repr['strides'] = node.attrs['strides']
        self.op_repr['dilations'] = node.attrs['dilations']

        return True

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

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        if not all([
                # Make sure strides are 2D
                len(node.attrs['strides']) == 2,
                len(node.attrs['pads']) == 4,
                len(node.attrs['dilations']) == 2,
        ]):
            return False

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

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        data_in = new_ctxt.lookup(self.op_repr['data_in'])
        data_out = new_ctxt.lookup(self.op_repr['data_out'])
        weight = new_ctxt.lookup(self.op_repr['weight'])

        if not all([len(data_in.shape) == 4, len(weight.shape) == 4]):
            return ctxt, False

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


class RQSConv2DParser(Conv2DParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
        if not RQSParserInterface.parse_node(self, node):
            return False

        return Conv2DParser.parse_node(self, node)


class Conv1DParser(ConvParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        if not all([
                # Make sure strides are 2D
                len(node.attrs['strides']) == 1,
                len(node.attrs['pads']) == 2,
                len(node.attrs['dilations']) == 1,
        ]):
            return False

        if 'kernel_shape' not in node.attrs:
            node.attrs['kernel_shape'] = node.inputs[1].shape[-1:]
        self.op_repr['kernel_shape'] = node.attrs['kernel_shape']
        self.op_repr['dim_kernel_y'] = int(self.op_repr['kernel_shape'][0])
        self.op_repr['dilation_y'] = int(self.op_repr['dilations'][0])
        self.op_repr['padding_y'] = int(self.op_repr['pads'][0])
        self.op_repr['stride_y'] = int(self.op_repr['strides'][0])
        self.op_repr['bias_shift'] = int(0)
        self.op_repr['out_shift'] = int(0)

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        data_in = new_ctxt.lookup(self.op_repr['data_in'])
        data_out = new_ctxt.lookup(self.op_repr['data_out'])
        weight = new_ctxt.lookup(self.op_repr['weight'])

        if not all([len(data_in.shape) == 3, len(weight.shape) == 3]):
            return ctxt, False

        self.op_repr['batch'] = data_in.shape[0]
        self.op_repr['dim_im_in_x'] = 1

        # Necessary, since all convolutions use the same Convlayer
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

        return new_ctxt, True


class RQSConv1DParser(Conv1DParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
        if not RQSParserInterface.parse_node(self, node):
            return False

        return Conv1DParser.parse_node(self, node)


class GenericConv1DParser(Conv1DParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        return all([
            # Make sure padding is square
            self.op_repr['group'] == 1,
            self.op_repr['pads'][0] == self.op_repr['pads'][1],
            self.op_repr['pads'][0] == 0,
            all([coeff == 1 for coeff in self.op_repr['dilations']]),
        ])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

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


class GenericDWConv1DParser(Conv1DParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        return all([
            # Make sure padding is square
            self.op_repr['pads'][0] == self.op_repr['pads'][1],
            self.op_repr['pads'][0] == 0,
            all([coeff == 1 for coeff in self.op_repr['dilations']]),
        ])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        inputs = ['data_in', 'weight']
        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

        if self.op_repr['group'] != self.op_repr['ch_im_in']:
            return ctxt, False

        return new_ctxt, True


class GenericConv2DParser(Conv2DParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        return all([
            # Make sure padding is square
            self.op_repr['group'] == 1,
            self.op_repr['pads'][0] == self.op_repr['pads'][2],
            self.op_repr['pads'][1] == self.op_repr['pads'][3],
            self.op_repr['pads'][0] == self.op_repr['pads'][1],
            self.op_repr['pads'][0] == 0,
            all([coeff == 1 for coeff in self.op_repr['dilations']]),
        ])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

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


class GenericDWConv2DParser(Conv2DParser):

    def parse_node(self, node: gs.Node) -> bool:
        if not super().parse_node(node):
            return False

        return all([
            # Make sure padding is square
            self.op_repr['pads'][0] == self.op_repr['pads'][2],
            self.op_repr['pads'][1] == self.op_repr['pads'][3],
            self.op_repr['pads'][0] == self.op_repr['pads'][1],
            self.op_repr['pads'][0] == 0,
            all([coeff == 1 for coeff in self.op_repr['dilations']]),
        ])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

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

        if self.op_repr['group'] != self.op_repr['ch_im_in']:
            return ctxt, False

        return new_ctxt, True
