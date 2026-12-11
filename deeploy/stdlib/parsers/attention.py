# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import onnx_graphsurgeon as gs

from deeploy import NetworkContext, NodeParser


class MHSAParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                'preattn_requant_mul' in node.attrs, 'preattn_requant_div' in node.attrs, 'postattn_requant_mul'
                in node.attrs, 'postattn_requant_div' in node.attrs, 'wo_requant_mul' in node.attrs, 'wo_requant_div'
                in node.attrs, 'wq_requant_mul' in node.attrs, 'wq_requant_div' in node.attrs, 'wk_requant_mul'
                in node.attrs, 'wk_requant_div' in node.attrs, 'wv_requant_mul' in node.attrs, 'wv_requant_div'
                in node.attrs, 'n_levels' in node.attrs, 'dim' in node.attrs, 'dim_head' in node.attrs, 'heads'
                in node.attrs, 'signed' in node.attrs,
                len(node.inputs) == 11,
                len(node.outputs) == 1
        ]):
            return False

        self.op_repr['preattn_requant_mul'] = node.attrs['preattn_requant_mul']
        self.op_repr['preattn_requant_div'] = node.attrs['preattn_requant_div']
        self.op_repr['postattn_requant_mul'] = node.attrs['postattn_requant_mul']
        self.op_repr['postattn_requant_div'] = node.attrs['postattn_requant_div']
        self.op_repr['wo_requant_mul'] = node.attrs['wo_requant_mul']
        self.op_repr['wo_requant_div'] = node.attrs['wo_requant_div']
        self.op_repr['wq_requant_mul'] = node.attrs['wq_requant_mul']
        self.op_repr['wq_requant_div'] = node.attrs['wq_requant_div']
        self.op_repr['wk_requant_mul'] = node.attrs['wk_requant_mul']
        self.op_repr['wk_requant_div'] = node.attrs['wk_requant_div']
        self.op_repr['wv_requant_mul'] = node.attrs['wv_requant_mul']
        self.op_repr['wv_requant_div'] = node.attrs['wv_requant_div']
        self.op_repr['n_levels'] = int(self._unpack_const(node.attrs['n_levels']))
        self.op_repr['dim'] = int(self._unpack_const(node.attrs['dim']))  # Sequence Length
        self.op_repr['dim_head'] = int(self._unpack_const(node.attrs['dim_head']))  # Projection Size
        self.op_repr['heads'] = int(self._unpack_const(node.attrs['heads']))
        self.op_repr['signed'] = int(self._unpack_const(node.attrs['signed']))

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'v', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wv_weight', 'wv_bias', 'wo_weight',
            'wo_bias'
        ]
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
            self.op_repr[inputs[idx] + '_shape'] = ctxt.lookup(input_node.name).shape
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name
            self.op_repr[outputs[idx] + '_shape'] = ctxt.lookup(output_node.name).shape

        self.op_repr['size'] = np.sum([np.prod(ctxt.lookup(x.name).shape) for x in node.inputs])

        return ctxt, True


class LinearAttentionParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                'preattn_requant_mul' in node.attrs, 'preattn_requant_div' in node.attrs, 'normalizer_requant_mul'
                in node.attrs, 'normalizer_requant_div' in node.attrs, 'postattn_requant_mul' in node.attrs,
                'postattn_requant_div' in node.attrs, 'wo_requant_mul' in node.attrs, 'wo_requant_div' in node.attrs,
                'wq_requant_mul' in node.attrs, 'wq_requant_div' in node.attrs, 'wk_requant_mul' in node.attrs,
                'wk_requant_div' in node.attrs, 'wv_requant_mul' in node.attrs, 'wv_requant_div' in node.attrs, 'Delta'
                in node.attrs, 'eps' in node.attrs, 'act_type' in node.attrs, 'n_levels' in node.attrs, 'dim'
                in node.attrs, 'dim_head' in node.attrs, 'heads' in node.attrs,
                len(node.inputs) == 11,
                len(node.outputs) == 1
        ]):
            return False

        self.op_repr['preattn_requant_mul'] = int(node.attrs['preattn_requant_mul'].values.item())
        self.op_repr['preattn_requant_shift'] = int(node.attrs['preattn_requant_shift'].values.item())
        self.op_repr['preattn_requant_div'] = int(math.log2(int(node.attrs['preattn_requant_div'].values.item())))
        self.op_repr['normalizer_requant_mul'] = int(node.attrs['normalizer_requant_mul'].values.item())
        self.op_repr['normalizer_requant_shift'] = int(node.attrs['normalizer_requant_shift'].values.item())
        self.op_repr['normalizer_requant_div'] = int(math.log2(int(node.attrs['normalizer_requant_div'].values.item())))
        self.op_repr['postattn_requant_mul'] = int(node.attrs['postattn_requant_mul'].values.item())
        self.op_repr['postattn_requant_shift'] = int(node.attrs['postattn_requant_shift'].values.item())
        self.op_repr['postattn_requant_div'] = int(math.log2(int(node.attrs['postattn_requant_div'].values.item())))
        self.op_repr['wo_requant_mul'] = int(node.attrs['wo_requant_mul'].values.item())
        self.op_repr['wo_requant_shift'] = int(node.attrs['wo_requant_shift'].values.item())
        self.op_repr['wo_requant_div'] = int(math.log2(int(node.attrs['wo_requant_div'].values.item())))
        self.op_repr['wq_requant_mul'] = int(node.attrs['wq_requant_mul'].values.item())
        self.op_repr['wq_requant_shift'] = int(node.attrs['wq_requant_shift'].values.item())
        self.op_repr['wq_requant_div'] = int(math.log2(int(node.attrs['wq_requant_div'].values.item())))
        self.op_repr['wk_requant_mul'] = int(node.attrs['wk_requant_mul'].values.item())
        self.op_repr['wk_requant_shift'] = int(node.attrs['wk_requant_shift'].values.item())
        self.op_repr['wk_requant_div'] = int(math.log2(int(node.attrs['wk_requant_div'].values.item())))
        self.op_repr['wv_requant_mul'] = int(node.attrs['wv_requant_mul'].values.item())
        self.op_repr['wv_requant_shift'] = int(node.attrs['wv_requant_shift'].values.item())
        self.op_repr['wv_requant_div'] = int(math.log2(int(node.attrs['wv_requant_div'].values.item())))
        self.op_repr['Delta'] = int(self._unpack_const(node.attrs['Delta']))
        self.op_repr['eps'] = int(self._unpack_const(node.attrs['eps']))
        self.op_repr['act_type'] = int(self._unpack_const(node.attrs['act_type']))
        self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
        self.op_repr['dim'] = int(node.attrs['dim'].values.item())
        self.op_repr['dim_head'] = int(node.attrs['dim_head'].values.item())
        self.op_repr['heads'] = int(node.attrs['heads'].values.item())

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'v', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wv_weight', 'wv_bias', 'wo_weight',
            'wo_bias'
        ]
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['size'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['q_shape'] = ctxt.lookup(node.inputs[0].name).shape

        return ctxt, True


class CLCAParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:

        if not all([
                'Delta' in node.attrs, 'eps' in node.attrs, 'eta' in node.attrs, 'act_type' in node.attrs, 'n_levels'
                in node.attrs, 'dim' in node.attrs, 'dim_head' in node.attrs, 'out_dim' in node.attrs, 'heads'
                in node.attrs,
                len(node.inputs) == 29,
                len(node.outputs) == 1
        ]):
            return False

        self.op_repr['Delta'] = int(self._unpack_const(node.attrs['Delta']))
        self.op_repr['eps'] = int(self._unpack_const(node.attrs['eps']))
        self.op_repr['eta'] = int(self._unpack_const(node.attrs['eta']))
        self.op_repr['act_type'] = int(self._unpack_const(node.attrs['act_type']))
        self.op_repr['n_levels'] = int(node.attrs['n_levels'].values.item())
        self.op_repr['dim'] = int(node.attrs['dim'].values.item())
        self.op_repr['dim_head'] = int(node.attrs['dim_head'].values.item())
        self.op_repr['out_dim'] = int(node.attrs['out_dim'].values.item())
        self.op_repr['heads'] = int(node.attrs['heads'].values.item())

        return True

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:

        inputs = [
            'q', 'k', 'wq_weight', 'wq_bias', 'wk_weight', 'wk_bias', 'wo_weight', 'wo_bias', 'wq_requant_mul',
            'wq_requant_add', 'wq_requant_div', 'wk_requant_mul', 'wk_requant_add', 'wk_requant_div', 'wv_requant_mul',
            'wv_requant_add', 'wv_requant_div', 'kdiv_requant_mul', 'kdiv_requant_add', 'kdiv_requant_div',
            'preattn_requant_mul', 'preattn_requant_add', 'preattn_requant_div', 'postattn_requant_mul',
            'postattn_requant_add', 'postattn_requant_div', 'wo_requant_mul', 'wo_requant_add', 'wo_requant_div'
        ]
        outputs = ['data_out']

        for idx, input_node in enumerate(node.inputs):
            self.op_repr[inputs[idx]] = ctxt.lookup(input_node.name).name
        for idx, output_node in enumerate(node.outputs):
            self.op_repr[outputs[idx]] = ctxt.lookup(output_node.name).name

        self.op_repr['input_size_Q'] = np.prod(ctxt.lookup(node.inputs[0].name).shape)
        self.op_repr['input_size_KV'] = np.prod(ctxt.lookup(node.inputs[1].name).shape)
        self.op_repr['q_shape'] = ctxt.lookup(node.inputs[0].name).shape
        self.op_repr['kv_shape'] = ctxt.lookup(node.inputs[1].name).shape

        return ctxt, True
