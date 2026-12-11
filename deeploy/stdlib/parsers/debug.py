# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser


class DummyParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = []
        outputs = []
        for i in node.inputs:
            inputs.append(ctxt.lookup(i.name))
        for i in node.outputs:
            outputs.append(ctxt.lookup(i.name))

        self.op_repr['data_in'] = inputs[0].name
        self.op_repr['data_out'] = outputs[0].name
        self.op_repr['size'] = np.prod(inputs[0].shape)

        return ctxt, True


class DebugParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        return all([len(node.inputs) == 1, len(node.outputs) == 1])

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        data_in = ctxt.lookup(node.inputs[0].name)
        data_out = ctxt.lookup(node.outputs[0].name)
        if len(data_in.shape) not in (2, 3, 4):
            return ctxt, False

        self.op_repr['data_in'] = data_in.name
        self.op_repr['data_out'] = data_out.name
        self.op_repr['size'] = np.prod(data_in.shape)
        self.op_repr['batch'] = data_in.shape[0]

        if len(data_in.shape) == 4:
            if channels_first:
                self.op_repr['dim_im_in_ch'] = data_in.shape[1]
                self.op_repr['dim_im_in_x'] = data_in.shape[2]
                self.op_repr['dim_im_in_y'] = data_in.shape[3]
                self.op_repr['dim_im_out_ch'] = data_out.shape[1]
                self.op_repr['dim_im_out_x'] = data_out.shape[2]
                self.op_repr['dim_im_out_y'] = data_out.shape[3]
            else:
                self.op_repr['dim_im_in_x'] = data_in.shape[1]
                self.op_repr['dim_im_in_y'] = data_in.shape[2]
                self.op_repr['dim_im_in_ch'] = data_in.shape[3]
                self.op_repr['dim_im_out_x'] = data_out.shape[1]
                self.op_repr['dim_im_out_y'] = data_out.shape[2]
                self.op_repr['dim_im_out_ch'] = data_out.shape[3]
        elif len(data_in.shape) == 3:
            self.op_repr['dim_im_in_ch'] = 1
            self.op_repr['dim_im_in_x'] = data_in.shape[1]
            self.op_repr['dim_im_in_y'] = data_in.shape[2]
            self.op_repr['dim_im_out_ch'] = 1
            self.op_repr['dim_im_out_x'] = data_out.shape[1]
            self.op_repr['dim_im_out_y'] = data_out.shape[2]
        else:
            self.op_repr['dim_im_in_x'] = 1
            self.op_repr['dim_im_out_x'] = 1
            self.op_repr['dim_im_in_ch'] = 1
            self.op_repr['dim_im_out_ch'] = 1
            self.op_repr['dim_im_in_y'] = data_in.shape[1]
            self.op_repr['dim_im_out_y'] = data_out.shape[1]

        return ctxt, True
