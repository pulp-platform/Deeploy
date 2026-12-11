# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser
from deeploy.reference.parsers.unary import UnaryElementWiseParser


class GELUParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([len(node.inputs) >= 1, len(node.outputs) == 1]):
            return False

        if 'b' in node.attrs and 'one' in node.attrs:
            self.op_repr['b'] = node.attrs['b']
            self.op_repr['one'] = node.attrs['one']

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


class GELUGradParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 2, len(node.outputs) == 1])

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

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        return all([len(node.inputs) == 4, 'b' in node.attrs, 'one' in node.attrs])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        inputs = ['data_in', 'mul', 'add', 'shift']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        return new_ctxt, True


class iHardswishParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all(['one_over_six' in node.attrs, 'six' in node.attrs, 'three' in node.attrs]):
            return False

        self.op_repr['one_over_six'] = node.attrs['one_over_six']
        self.op_repr['six'] = node.attrs['six']
        self.op_repr['three'] = node.attrs['three']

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


class RQSiHardswishParser(iHardswishParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        if not all([len(node.inputs) == 1, 'mul' in node.attrs, 'add' in node.attrs, 'shift' in node.attrs]):
            return False

        self.op_repr['mul'] = node.attrs['mul']
        self.op_repr['add'] = node.attrs['add']
        self.op_repr['shift'] = node.attrs['shift']

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if not ret:
            return ctxt, False

        inputs = ['data_in']
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = new_ctxt.lookup(output_node.name).name

        return new_ctxt, True


class ReluParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Relu'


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
