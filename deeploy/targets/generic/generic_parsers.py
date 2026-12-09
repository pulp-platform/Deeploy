# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import ConstantBuffer, NetworkContext
from deeploy.reference import Conv1DParser, Conv2DParser, GEMMParser, MaxPool2DParser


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
