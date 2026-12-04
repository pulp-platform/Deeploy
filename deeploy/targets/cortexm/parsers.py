# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.deeploy_types import ConstantBuffer, NetworkContext
from deeploy.targets.generic.parsers import CLCAParser, GEMMParser, LinearAttentionParser, MaxPool2DParser, \
    MHSAParser, RQSConv1DParser, RQSConv2DParser, RQSParserInterface


class CMSISMaxPool2DParser(MaxPool2DParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> bool:

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                self.op_repr['pads'][0] == 0,
                self.op_repr['pads'][1] == 0,
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        return super().parse_node_ctxt(ctxt, node, channels_first)


class CMSISDWConv2DParser(RQSConv2DParser):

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
                # Don't support dilations
                #all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
                len(node.inputs) == 5,
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:

            if not self.op_repr['group'] == new_ctxt.lookup(self.op_repr['weight']).shape[0]:
                return ctxt, False

            inputs = ['data_in', 'weight', 'mul', 'add', 'shift']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name

            data_in = new_ctxt.lookup(self.op_repr['data_in'])
            data_out = new_ctxt.lookup(self.op_repr['data_out'])
            weight = new_ctxt.lookup(self.op_repr['weight'])

            if not new_ctxt.is_global(self.op_repr['weight']):
                return ctxt, False

            # SCHEREMO: Transpose weights to be num filters last
            new_ctxt.global_objects[self.op_repr['weight']].values = np.transpose(
                weight.values,
                list(range(len(weight.shape)))[1:] + [0])

            return new_ctxt, True

        return ctxt, False


class CMSISConv2DParser(RQSConv2DParser):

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
                #self.operatorRepresentation['pads'][0] == 0,
                # Don't support dilations
                #all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
                len(node.inputs) == 5,
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight', 'mul', 'add', 'shift']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            return new_ctxt, True

        return ctxt, False


class CMSISDWConv1DParser(RQSConv1DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                #self.operatorRepresentation['pads'][0] == 0,
                # Don't support dilations
                #all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
                len(node.inputs) == 5,
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:

            inputs = ['data_in', 'weight', 'mul', 'add', 'shift']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name

            if not self.op_repr['group'] == new_ctxt.lookup(self.op_repr['weight']).shape[-1]:
                return ctxt, False

            return new_ctxt, True

        return ctxt, False


class CMSISConv1DParser(RQSConv1DParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        if well_formed:
            ret = all([
                # Make sure padding is square
                self.op_repr['group'] == 1,
                self.op_repr['pads'][0] == self.op_repr['pads'][1],
                #self.operatorRepresentation['pads'][0] == 0,
                # Don't support dilations
                #all([coeff == 1 for coeff in self.operatorRepresentation['dilations']]),
                len(node.inputs) == 5,
            ])

            return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['data_in', 'weight', 'mul', 'add', 'shift']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name

            return new_ctxt, True

        return ctxt, False


class CMSISLinearParser(GEMMParser):

    def __init__(self, no_bias_hoisting = True):
        super().__init__(no_bias_hoisting)

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if ret:
            # Try to transpose A offline if possible, else fail
            if self.op_repr['transA'] == 1:
                name_a = self.op_repr['A']
                if new_ctxt.is_global(name_a) and isinstance(new_ctxt.lookup(name_a), ConstantBuffer):
                    a = new_ctxt.lookup(name_a)
                    np_a = np.asarray(a.values).reshape(a.shape)
                    new_a = np.transpose(np_a, list(range(len(a.shape) - 2)) + [len(a.shape) - 1, len(a.shape) - 2])
                    new_ctxt.global_objects[name_a].shape = new_a.shape
                    new_ctxt.global_objects[name_a].values = new_a
                    self.op_repr['transA'] = 0
                else:
                    return new_ctxt, False

            # Try to transpose B offline if possible, else fail
            # SCHEREMO: Magic trick - CMSIS works a bit weirdly with matmuls...
            if self.op_repr['transB'] == 0:
                name_b = self.op_repr['B']
                if new_ctxt.is_global(name_b) and isinstance(new_ctxt.lookup(name_b), ConstantBuffer):
                    b = new_ctxt.lookup(name_b)
                    np_b = np.asarray(b.values).reshape(b.shape)
                    new_b = np.transpose(np_b, list(range(len(b.shape) - 2)) + [len(b.shape) - 1, len(b.shape) - 2])
                    new_ctxt.global_objects[name_b].values = new_b
                    new_ctxt.global_objects[name_b].shape = new_b.shape
                    self.op_repr['transB'] = 1
                else:
                    return new_ctxt, False

            # Try to scale A offline if possible, else fail
            if self.op_repr['alpha'] != 1.0:
                name_a = self.op_repr['A']
                if new_ctxt.is_global(name_a) and isinstance(new_ctxt.lookup(name_a), ConstantBuffer):
                    a = new_ctxt.lookup(name_a)
                    np_a = np.asarray(a.values).reshape(a.shape)
                    new_a = np_a * self.op_repr['beta']
                    new_ctxt.global_objects[name_a].values = new_a
                    self.op_repr['alpha'] = 1.0
                else:
                    return new_ctxt, False

            # Try to scale B offline if possible, else fail
            if self.op_repr['beta'] != 1.0:
                name_b = self.op_repr['B']
                if new_ctxt.is_global(name_b) and isinstance(new_ctxt.lookup(name_b), ConstantBuffer):
                    b = new_ctxt.lookup(name_b)
                    np_b = np.asarray(b.values).reshape(b.shape)
                    new_b = np_b * self.op_repr['beta']
                    new_ctxt.global_objects[name_b].values = new_b
                    self.op_repr['beta'] = 1.0
                else:
                    return new_ctxt, False

            return new_ctxt, True

        return ctxt, False


class CMSISGEMMParser(CMSISLinearParser, RQSParserInterface):

    def __init__(self):
        super().__init__(no_bias_hoisting = True)

    def parse_node(self, node: gs.Node) -> (bool):

        ret_linear = CMSISLinearParser.parse_node(self, node)
        ret_rqs = RQSParserInterface.parse_node(self, node)

        ret = all([
            ret_linear == True,
            ret_rqs == True,
            'shift' in node.attrs,
            len(node.inputs) == 4,
        ])

        if ret:
            self.op_repr['shift'] = int(node.attrs['shift'].values.item())

        return ret

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            inputs = ['A', 'B', 'C', 'mul', 'add']
            for idx, input_node in enumerate(node.inputs):
                self.op_repr[inputs[idx]] = new_ctxt.lookup(input_node.name).name

            return new_ctxt, True

        else:
            return ctxt, False


class CMSISMHSAParser(MHSAParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)

        if well_formed:
            ret = all([
                'isoftmaxA' in node.attrs,
                'isoftmaxB' in node.attrs,
                'isoftmaxC' in node.attrs,
                'isoftmaxlog2' in node.attrs,
            ])

            if ret:
                self.op_repr['signed'] = 1
                self.op_repr['preattn_requant_shift'] = int(node.attrs['preattn_requant_shift'].values.item())
                self.op_repr['preattn_requant_div'] = int(
                    math.log2(int(node.attrs['preattn_requant_div'].values.item())))
                self.op_repr['postattn_requant_shift'] = int(node.attrs['postattn_requant_shift'].values.item())
                self.op_repr['postattn_requant_div'] = int(
                    math.log2(int(node.attrs['postattn_requant_div'].values.item())))
                self.op_repr['wo_requant_shift'] = int(node.attrs['wo_requant_shift'].values.item())
                self.op_repr['wo_requant_div'] = int(math.log2(int(node.attrs['wo_requant_div'].values.item())))
                self.op_repr['wq_requant_shift'] = int(node.attrs['wq_requant_shift'].values.item())
                self.op_repr['wq_requant_div'] = int(math.log2(int(node.attrs['wq_requant_div'].values.item())))
                self.op_repr['wk_requant_shift'] = int(node.attrs['wk_requant_shift'].values.item())
                self.op_repr['wk_requant_div'] = int(math.log2(int(node.attrs['wk_requant_div'].values.item())))
                self.op_repr['wv_requant_shift'] = int(node.attrs['wv_requant_shift'].values.item())
                self.op_repr['wv_requant_div'] = int(math.log2(int(node.attrs['wv_requant_div'].values.item())))
                self.op_repr['isoftmaxA'] = int(node.attrs['isoftmaxA'].values.item())
                self.op_repr['isoftmaxB'] = int(node.attrs['isoftmaxB'].values.item())
                self.op_repr['isoftmaxC'] = int(node.attrs['isoftmaxC'].values.item())
                self.op_repr['isoftmaxlog2'] = int(node.attrs['isoftmaxlog2'].values.item())

            return ret

        return False

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            return new_ctxt, ret
        else:
            return ctxt, False


class CMSISLinearAttentionParser(LinearAttentionParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        self.op_repr['signed'] = 1
        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)

        if ret:
            return new_ctxt, ret
        else:
            return ctxt, False


class CMSISCLCAParser(CLCAParser):

    def __init__(self):
        super().__init__()

    def parse_node(self, node: gs.Node) -> (bool):

        well_formed = super().parse_node(node)
        return well_formed

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        ctxt = ctxt.copy()
        new_ctxt, ret = super().parse_node_ctxt(ctxt, node, channels_first)
        if ret:
            # Div to shift:
            new_ctxt.global_objects[self.op_repr['wq_requant_div']].values = np.log2(
                new_ctxt.global_objects[self.op_repr['wq_requant_div']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wk_requant_div']].values = np.log2(
                new_ctxt.global_objects[self.op_repr['wk_requant_div']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wv_requant_div']].values = np.log2(
                new_ctxt.global_objects[self.op_repr['wv_requant_div']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wo_requant_div']].values = np.log2(
                new_ctxt.global_objects[self.op_repr['wo_requant_div']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['kdiv_requant_div']].values = np.log2(
                new_ctxt.global_objects[self.op_repr['kdiv_requant_div']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['preattn_requant_div']].values = np.log2(
                new_ctxt.global_objects[self.op_repr['preattn_requant_div']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['postattn_requant_div']].values = np.log2(
                new_ctxt.global_objects[self.op_repr['postattn_requant_div']].values).astype('int')

            # Fold additions:
            new_ctxt.global_objects[
                self.op_repr['wo_bias']].values = new_ctxt.global_objects[self.op_repr['wo_bias']].values + (
                    new_ctxt.global_objects[self.op_repr['wo_requant_add']].values /
                    new_ctxt.global_objects[self.op_repr['wo_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wo_requant_add']]._deploy = False
            new_ctxt.global_objects[
                self.op_repr['wq_bias']].values = new_ctxt.global_objects[self.op_repr['wq_bias']].values + (
                    new_ctxt.global_objects[self.op_repr['wq_requant_add']].values /
                    new_ctxt.global_objects[self.op_repr['wq_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wq_requant_add']]._deploy = False
            new_ctxt.global_objects[
                self.op_repr['wk_bias']].values = new_ctxt.global_objects[self.op_repr['wk_bias']].values + (
                    new_ctxt.global_objects[self.op_repr['wv_requant_add']].values /
                    new_ctxt.global_objects[self.op_repr['wv_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wv_requant_add']]._deploy = False

            # Rescale requant adds:
            new_ctxt.global_objects[self.op_repr['postattn_requant_add']].values = (
                new_ctxt.global_objects[self.op_repr['postattn_requant_add']].values /
                new_ctxt.global_objects[self.op_repr['postattn_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['preattn_requant_add']].values = (
                new_ctxt.global_objects[self.op_repr['preattn_requant_add']].values /
                new_ctxt.global_objects[self.op_repr['preattn_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['kdiv_requant_add']].values = (
                new_ctxt.global_objects[self.op_repr['kdiv_requant_add']].values /
                new_ctxt.global_objects[self.op_repr['kdiv_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wk_requant_add']].values = (
                new_ctxt.global_objects[self.op_repr['wk_requant_add']].values /
                new_ctxt.global_objects[self.op_repr['wk_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wo_requant_add']].values = (
                new_ctxt.global_objects[self.op_repr['wo_requant_add']].values /
                new_ctxt.global_objects[self.op_repr['wo_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wq_requant_add']].values = (
                new_ctxt.global_objects[self.op_repr['wq_requant_add']].values /
                new_ctxt.global_objects[self.op_repr['wq_requant_mul']].values).astype('int')
            new_ctxt.global_objects[self.op_repr['wv_requant_add']].values = (
                new_ctxt.global_objects[self.op_repr['wv_requant_add']].values /
                new_ctxt.global_objects[self.op_repr['wv_requant_mul']].values).astype('int')

            # Delta into mul
            new_ctxt.global_objects[self.op_repr['kdiv_requant_mul']].values = new_ctxt.global_objects[
                self.op_repr['kdiv_requant_mul']].values * self.op_repr['Delta']

            return new_ctxt, ret
        else:
            return ctxt, False
