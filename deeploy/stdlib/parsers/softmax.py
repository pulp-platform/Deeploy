# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser


class SoftmaxParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 1, len(node.outputs) == 1])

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

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 2, len(node.outputs) == 1])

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

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        if not all([
                'coeffA' in node.attrs,
                'coeffB' in node.attrs,
                'coeffC' in node.attrs,
                'log2' in node.attrs,
        ]):
            return False

        self.op_repr['coeffA'] = int(node.attrs['coeffA'].values.item())
        self.op_repr['coeffB'] = int(node.attrs['coeffB'].values.item())
        self.op_repr['coeffC'] = int(node.attrs['coeffC'].values.item())
        self.op_repr['log2'] = int(node.attrs['log2'].values.item())
        self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())

        return True


class ITAMaxParser(SoftmaxParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        if 'n_levels' not in node.attrs:
            return False

        self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        return super().parse_node_ctxt(ctxt.copy(), node, channels_first)


class ITAPartialMaxParser(SoftmaxParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not super().parse_node(node):
            return False

        if not all(['group_width' in node.attrs, 'n_levels' in node.attrs]):
            return False

        self.op_repr['group_width'] = int(self._unpack_const(node.attrs['group_width']))
        self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())

        return True
