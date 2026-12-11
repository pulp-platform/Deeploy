# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser, VariableBuffer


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


class RequantShiftParser(NodeParser, RQSParserInterface):

    def parse_node(self, node: gs.Node) -> bool:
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

        # The layout was resolved by RequantShiftLayer.compute_shapes,
        # which runs before this method and has the parameter shapes
        # before broadcasting (mul / add are broadcast to it here, so
        # their sizes no longer identify the channel axis).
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

    def parse_node(self, node: gs.Node) -> bool:
        ret1 = super().parse_node(node)

        ret2 = all([
            np.prod(node.inputs[1].values.shape) == 1,
            np.prod(node.inputs[2].values.shape) == 1,
        ])

        return (ret1 and ret2)


class QuantParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                'scale' in node.attrs, 'zero_point' in node.attrs, 'bit_width' in node.attrs,
                len(node.inputs) == 1,
                len(node.outputs) == 1
        ]):
            return False

        self.op_repr['scale'] = float(self._unpack_const(node.attrs['scale']))
        self.op_repr['zero_point'] = float(self._unpack_const(node.attrs['zero_point']))
        self.op_repr['bit_width'] = int(self._unpack_const(node.attrs['bit_width']))

        self.op_repr['signed'] = bool(node.attrs.get('signed', True))

        # Calculate min and max values based on bit_width and signed
        bit_width_int = self.op_repr['bit_width']
        if self.op_repr['signed']:
            self.op_repr['min_val'] = -(2**(bit_width_int - 1))
            self.op_repr['max_val'] = (2**(bit_width_int - 1)) - 1
        else:
            self.op_repr['min_val'] = 0
            self.op_repr['max_val'] = (2**bit_width_int) - 1

        return True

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

    def parse_node(self, node: gs.Node) -> bool:
        if not all([
                'scale' in node.attrs, 'zero_point' in node.attrs, 'bit_width' in node.attrs,
                len(node.inputs) == 1,
                len(node.outputs) == 1
        ]):
            return False

        self.op_repr['scale'] = float(self._unpack_const(node.attrs['scale']))
        self.op_repr['zero_point'] = float(self._unpack_const(node.attrs['zero_point']))
        self.op_repr['bit_width'] = int(self._unpack_const(node.attrs['bit_width']))

        self.op_repr['signed'] = bool(node.attrs['signed'])

        return True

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
