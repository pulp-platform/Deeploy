# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser


class SoftmaxCrossEntropyLossParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 2, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        logits = ctxt.lookup(node.inputs[0].name)
        labels = ctxt.lookup(node.inputs[1].name)
        log_prob = ctxt.lookup(node.outputs[0].name)
        self.op_repr['logits'] = logits.name
        self.op_repr['labels'] = labels.name
        self.op_repr['log_prob'] = log_prob.name
        self.op_repr['batch'] = logits.shape[0]
        self.op_repr['num_classes'] = logits.shape[1]

        return ctxt, True


class SoftmaxCrossEntropyLossGradParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 2, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        log_prob = ctxt.lookup(node.inputs[0].name)
        labels = ctxt.lookup(node.inputs[1].name)
        grad = ctxt.lookup(node.outputs[0].name)

        self.op_repr['log_prob'] = log_prob.name
        self.op_repr['labels'] = labels.name
        self.op_repr['grad'] = grad.name
        self.op_repr['batch'] = log_prob.shape[0]  # RW: used for tiling
        self.op_repr['total_batch'] = log_prob.shape[0]  # RW: total batch num for normalization
        self.op_repr['num_classes'] = log_prob.shape[1]

        return ctxt, True


class SGDParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 2, len(node.outputs) == 1, 'lr' in node.attrs])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        weight = ctxt.lookup(node.inputs[0].name)
        grad = ctxt.lookup(node.inputs[1].name)
        weight_updated = ctxt.lookup(node.outputs[0].name)

        self.op_repr['weight'] = weight.name
        self.op_repr['grad'] = grad.name
        self.op_repr['weight_updated'] = weight_updated.name
        self.op_repr['size'] = np.prod(weight.shape)
        self.op_repr['lr'] = node.attrs['lr']

        return ctxt, True
