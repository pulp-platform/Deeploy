# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser


class UnaryElementWiseParser(NodeParser):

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
        self.op_repr['size'] = int(np.prod(data_in.shape))
        return ctxt, True


class SqrtParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Sqrt'


class CeilParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Ceil'


class FloorParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Floor'


class ClipParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        # Clip allows 1–3 inputs (optional min/max constants), so we can't use super()
        if node.op != 'Clip' \
            or len(node.outputs) != 1 \
            or (not (1 <= len(node.inputs) <= 3)):
            return False
        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt, ok = super().parse_node_ctxt(ctxt, node, channels_first)
        if not ok:
            return ctxt, False

        # defaults when optional inputs are omitted
        self.op_repr['min_val'] = -np.finfo(np.float32).max
        self.op_repr['max_val'] = np.finfo(np.float32).max

        # override defaults when min_val and max_val are available
        if len(node.inputs) > 1:
            if isinstance(node.inputs[1], gs.Constant):  # constant: just read it
                self.op_repr['min_val'] = float(node.inputs[1].values.item())
            else:  # variable: get name from context
                self.op_repr['min_val'] = ctxt.lookup(node.inputs[1].name).name
        if len(node.inputs) > 2:
            if isinstance(node.inputs[2], gs.Constant):  # constant: just read it
                self.op_repr['max_val'] = float(node.inputs[2].values.item())
            else:  # variable: get name from context
                self.op_repr['max_val'] = ctxt.lookup(node.inputs[2].name).name

        return ctxt, True


class ExpParser(UnaryElementWiseParser):

    def parse_node(self, node: gs.Node) -> bool:
        return super().parse_node(node) and node.op == 'Exp'
