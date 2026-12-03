# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy.deeploy_types import NetworkContext
from deeploy.targets.generic.parsers import MHSAParser


class MemPoolMHSAParser(MHSAParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)
        if well_formed:
            well_formed = all([
                self.op_repr['n_levels'] == 256,
                'preattn_requant_add' in node.attrs,
                'postattn_requant_add' in node.attrs,
                'wo_requant_add' in node.attrs,
                'wq_requant_add' in node.attrs,
                'wk_requant_add' in node.attrs,
                'wv_requant_add' in node.attrs,
            ])

        if well_formed:
            self.op_repr['preattn_requant_add'] = node.attrs['preattn_requant_add']
            self.op_repr['postattn_requant_add'] = node.attrs['postattn_requant_add']
            self.op_repr['wo_requant_add'] = node.attrs['wo_requant_add']
            self.op_repr['wq_requant_add'] = node.attrs['wq_requant_add']
            self.op_repr['wk_requant_add'] = node.attrs['wk_requant_add']
            self.op_repr['wv_requant_add'] = node.attrs['wv_requant_add']

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        k = ctxt.lookup(self.op_repr['k'])
        v = ctxt.lookup(self.op_repr['v'])

        self.op_repr['E'] = int(k.shape[-1])  # Embedding size

        well_formed = all([
            k.name == v.name  # K and V has to be the same for ITA
        ])

        return new_ctxt, well_formed


class MemPoolM1HSAParser(MemPoolMHSAParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)
        if well_formed:
            well_formed = all([
                self.op_repr['heads'] == 1,
            ])

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        return new_ctxt, ret


class MemPoolM2HSAParser(MemPoolMHSAParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)
        if well_formed:
            well_formed = all([
                self.op_repr['heads'] == 2,
            ])

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        return new_ctxt, ret


class MemPoolITAM4HSAParser(MemPoolMHSAParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):
        well_formed = super().parse_node(node)
        if well_formed:
            well_formed = all([
                self.op_repr['heads'] % 4 == 0,
            ])

        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        return new_ctxt, ret
