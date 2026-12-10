# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import int8_t, int32_t, uint8_t
from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation
from Deeploy.Targets.MemPool.DataTypes import MemPoolStructDataTypes

# ITA Configuration
_ITA_PE = 16


def _transform_ita_inputs(ctxt: NetworkContext, op_repr: OperatorRepresentation):
    wq_bias = ctxt.lookup(op_repr['wq_bias'])
    wk_bias = ctxt.lookup(op_repr['wk_bias'])
    wv_bias = ctxt.lookup(op_repr['wv_bias'])
    wo_bias = ctxt.lookup(op_repr['wo_bias'])
    wq_weight = ctxt.lookup(op_repr['wq_weight'])
    wk_weight = ctxt.lookup(op_repr['wk_weight'])
    wv_weight = ctxt.lookup(op_repr['wv_weight'])
    wo_weight = ctxt.lookup(op_repr['wo_weight'])

    # Disable buffers
    wq_bias._deploy = False
    wk_bias._deploy = False
    wv_bias._deploy = False
    wo_bias._deploy = False
    wq_weight._deploy = False
    wk_weight._deploy = False
    wv_weight._deploy = False
    wo_weight._deploy = False

    op_repr['S'] = op_repr['dim']
    op_repr['P'] = op_repr['dim_head']

    n = op_repr['heads']
    s = op_repr['S']
    e = op_repr['E']
    p = op_repr['P']

    # Extract values and transform them to layout required by ITA
    wq_bias_ita = wq_bias.values.reshape(n, 1, p)

    wk_bias_ita = wk_bias.values.reshape(n, 1, p)

    wv_bias_ita = wv_bias.values.reshape(n, 1, p)

    wo_bias_ita = wo_bias.values.reshape(n, 1, e)

    wq_weight_ita = wq_weight.values.reshape(n, e, p)
    wq_weight_ita = np.concatenate(
        [np.concatenate(np.split(np.transpose(wq_weight_ita[i]), e // _ITA_PE, axis = 1)) for i in range(n)])
    wq_weight_ita = np.reshape(wq_weight_ita, (n, p, e))

    wk_weight_ita = wk_weight.values.reshape(n, e, p)
    wk_weight_ita = np.concatenate([np.transpose(wk_weight_ita[i]) for i in range(n)])
    wk_weight_ita = np.reshape(wk_weight_ita, (n, p, e))

    wv_weight_ita = wv_weight.values.reshape(n, e, p)
    wv_weight_ita = np.concatenate([np.transpose(wv_weight_ita[i]) for i in range(n)])
    wv_weight_ita = np.reshape(wv_weight_ita, (n, p, e))

    wo_weight_ita = wo_weight.values.reshape(n, p, e)
    wo_weight_ita = np.concatenate([np.transpose(wo_weight_ita[i]) for i in range(n)])
    wo_weight_ita = np.reshape(wo_weight_ita, (n, e, p))

    q_ita = np.zeros((n, s, e))
    k_ita = np.zeros((n, s, e))

    return ctxt, op_repr, wq_bias_ita, wk_bias_ita, wv_bias_ita, wo_bias_ita, wq_weight_ita, wk_weight_ita, wv_weight_ita, wo_weight_ita, q_ita, k_ita


class _1HSATemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        name_list = []

        ctxt, op_repr, wq_bias_ita, wk_bias_ita, wv_bias_ita, wo_bias_ita, wq_weight_ita, wk_weight_ita, wv_weight_ita, wo_weight_ita, q_ita, k_ita = _transform_ita_inputs(
            ctxt, op_repr)

        data_out = ctxt.lookup(op_repr['data_out'])
        q = ctxt.lookup(op_repr['q'])
        k = ctxt.lookup(op_repr['k'])

        node_name = op_repr['nodeName']

        # Fuse all inputs together and store in L2
        wo_weight_ita = np.reshape(wo_weight_ita, (-1,))
        wv_weight_ita = np.reshape(wv_weight_ita, (-1,))
        wk_weight_ita = np.reshape(wk_weight_ita, (-1,))
        q_ita = np.reshape(q_ita, (-1,))
        k_ita = np.reshape(k_ita, (-1,))
        wq_weight_ita = np.reshape(wq_weight_ita, (-1,))
        wo_bias_ita = np.reshape(wo_bias_ita.astype(np.int32), (-1,)).view(np.int8)
        wv_bias_ita = np.reshape(wv_bias_ita.astype(np.int32), (-1,)).view(np.int8)
        wk_bias_ita = np.reshape(wk_bias_ita.astype(np.int32), (-1,)).view(np.int8)
        wq_bias_ita = np.reshape(wq_bias_ita.astype(np.int32), (-1,)).view(np.int8)

        data = np.concatenate([
            wo_weight_ita,
            wv_weight_ita,
            wk_weight_ita,
            q_ita,
            k_ita,
            wq_weight_ita,
            wo_bias_ita,
            wv_bias_ita,
            wk_bias_ita,
            wq_bias_ita,
        ])

        data_in = ctxt.constant_buffer_cls(name = f'{node_name}_input', shape = data.shape, values = data)
        ctxt.add(data_in, 'global')
        data_in._type = pointer_class(int8_t)
        op_repr['data_in'] = data_in.name
        name_list += [data_in.name]

        requant_mult_data = np.array([
            int(np.asarray(op_repr['wq_requant_mul']).item()),
            int(np.asarray(op_repr['wk_requant_mul']).item()),
            int(np.asarray(op_repr['preattn_requant_mul']).item()),
            int(np.asarray(op_repr['wv_requant_mul']).item()),
            int(np.asarray(op_repr['postattn_requant_mul']).item()),
            int(np.asarray(op_repr['wo_requant_mul']).item()),
            0,
            0,
        ])
        requant_mult = ctxt.constant_buffer_cls(name = f'{node_name}_requant_mult',
                                                shape = requant_mult_data.shape,
                                                values = requant_mult_data)
        ctxt.add(requant_mult, 'global')
        requant_mult._type = pointer_class(uint8_t)
        op_repr['requant_mult'] = requant_mult.name
        name_list += [requant_mult.name]

        requant_shift_data = np.array([
            int(np.log2(np.asarray(op_repr['wq_requant_div']).item())),
            int(np.log2(np.asarray(op_repr['wk_requant_div']).item())),
            int(np.log2(np.asarray(op_repr['preattn_requant_div']).item())),
            int(np.log2(np.asarray(op_repr['wv_requant_div']).item())),
            int(np.log2(np.asarray(op_repr['postattn_requant_div']).item())),
            int(np.log2(np.asarray(op_repr['wo_requant_div']).item())),
            0,
            0,
        ])
        requant_shift = ctxt.constant_buffer_cls(name = f'{node_name}_requant_shift',
                                                 shape = requant_shift_data.shape,
                                                 values = requant_shift_data)
        ctxt.add(requant_shift, 'global')
        requant_shift._type = pointer_class(uint8_t)
        op_repr['requant_shift'] = requant_shift.name
        name_list += [requant_shift.name]

        requant_add_data = np.array([
            int(np.asarray(op_repr['wq_requant_add']).item()),
            int(np.asarray(op_repr['wk_requant_add']).item()),
            int(np.asarray(op_repr['preattn_requant_add']).item()),
            int(np.asarray(op_repr['wv_requant_add']).item()),
            int(np.asarray(op_repr['postattn_requant_add']).item()),
            int(np.asarray(op_repr['wo_requant_add']).item()),
            0,
            0,
        ])
        requant_add = ctxt.constant_buffer_cls(name = f'{node_name}_requant_add',
                                               shape = requant_add_data.shape,
                                               values = requant_add_data)
        ctxt.add(requant_add, 'global')
        requant_add._type = pointer_class(int32_t)
        op_repr['requant_add'] = requant_add.name
        name_list += [requant_add.name]

        quant_dict = {
            'eps_mult': op_repr['requant_mult'],
            'right_shift': op_repr['requant_shift'],
            'add': op_repr['requant_add']
        }
        name_list += [ctxt.hoist_struct(quant_dict, f'{node_name}_quant_param', MemPoolStructDataTypes.ita_quant_t)]
        op_repr['quant_param'] = ctxt.lookup(f'{node_name}_quant_param').name

        op_repr['q_offset'] = (q._signed == 0) * int(q.n_levels // 2)
        op_repr['k_offset'] = (k._signed == 0) * int(k.n_levels // 2)
        op_repr['output_offset'] = 0
        if hasattr(data_out, "_signed") and hasattr(data_out, "n_levels"):
            op_repr['output_offset'] = -(data_out._signed == 0) * int(data_out.n_levels // 2)

        return ctxt, op_repr, name_list


class _MHSATemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        name_list = []

        ctxt, op_repr, wq_bias_ita, wk_bias_ita, wv_bias_ita, wo_bias_ita, wq_weight_ita, wk_weight_ita, wv_weight_ita, wo_weight_ita, q_ita, k_ita = _transform_ita_inputs(
            ctxt, op_repr)

        data_out = ctxt.lookup(op_repr['data_out'])
        q = ctxt.lookup(op_repr['q'])
        k = ctxt.lookup(op_repr['k'])

        node_name = op_repr['nodeName']
        n = op_repr['heads']

        data_in = n * [None]
        requant_mult = n * [None]
        requant_shift = n * [None]
        requant_add = n * [None]

        for h in range(n):
            # Create dummy array for key and values

            # Fuse all inputs together and store in L2
            data = np.concatenate([
                np.reshape(wo_weight_ita[h], -1),
                np.reshape(wv_weight_ita[h], -1),
                np.reshape(wk_weight_ita[h], -1),
                np.reshape(q_ita[h], -1),
                np.reshape(k_ita[h], -1),
                np.reshape(wq_weight_ita[h], -1),
                np.reshape(wo_bias_ita[h].astype(np.int32), (-1,)).view(np.int8),
                np.reshape(wv_bias_ita[h].astype(np.int32), (-1,)).view(np.int8),
                np.reshape(wk_bias_ita[h].astype(np.int32), (-1,)).view(np.int8),
                np.reshape(wq_bias_ita[h].astype(np.int32), (-1,)).view(np.int8),
            ])

            data_in[h] = ctxt.constant_buffer_cls(name = f'{node_name}_input_head{h}',
                                                  shape = data.shape,
                                                  values = data)
            ctxt.add(data_in[h], 'global')
            data_in[h]._type = pointer_class(int8_t)
            op_repr[f'data_in_head{h}'] = data_in[h].name
            name_list += [data_in[h].name]

            requant_mult_data = np.array([
                op_repr['wq_requant_mul'][h], op_repr['wk_requant_mul'][h], op_repr['preattn_requant_mul'][h],
                op_repr['wv_requant_mul'][h], op_repr['postattn_requant_mul'][h], op_repr['wo_requant_mul'][h], 0, 0
            ])
            requant_mult[h] = ctxt.constant_buffer_cls(name = f'{node_name}_requant_mult_head{h}',
                                                       shape = requant_mult_data.shape,
                                                       values = requant_mult_data)
            ctxt.add(requant_mult[h], 'global')
            requant_mult[h]._type = pointer_class(uint8_t)
            op_repr[f'requant_mult_head{h}'] = requant_mult[h].name
            name_list += [requant_mult[h].name]

            requant_shift_data = np.array([
                int(np.log2(op_repr['wq_requant_div'][h])),
                int(np.log2(op_repr['wk_requant_div'][h])),
                int(np.log2(op_repr['preattn_requant_div'][h])),
                int(np.log2(op_repr['wv_requant_div'][h])),
                int(np.log2(op_repr['postattn_requant_div'][h])),
                int(np.log2(op_repr['wo_requant_div'][h])), 0, 0
            ])
            requant_shift[h] = ctxt.constant_buffer_cls(name = f'{node_name}_requant_shift_head{h}',
                                                        shape = requant_shift_data.shape,
                                                        values = requant_shift_data)
            ctxt.add(requant_shift[h], 'global')
            requant_shift[h]._type = pointer_class(uint8_t)
            op_repr[f'requant_shift_head{h}'] = requant_shift[h].name
            name_list += [requant_shift[h].name]

            requant_add_data = np.array([
                op_repr['wq_requant_add'][h], op_repr['wk_requant_add'][h], op_repr['preattn_requant_add'][h],
                op_repr['wv_requant_add'][h], op_repr['postattn_requant_add'][h], op_repr['wo_requant_add'][h], 0, 0
            ])
            requant_add[h] = ctxt.constant_buffer_cls(name = f'{node_name}_requant_add_head{h}',
                                                      shape = requant_add_data.shape,
                                                      values = requant_add_data)
            ctxt.add(requant_add[h], 'global')
            requant_add[h]._type = pointer_class(int32_t)
            op_repr[f'requant_add_head{h}'] = requant_add[h].name
            name_list += [requant_add[h].name]

            quant_dict = {
                'eps_mult': op_repr[f'requant_mult_head{h}'],
                'right_shift': op_repr[f'requant_shift_head{h}'],
                'add': op_repr[f'requant_add_head{h}']
            }

            name_list += [
                ctxt.hoist_struct(quant_dict, f'{node_name}_quant_params_head{h}', MemPoolStructDataTypes.ita_quant_t)
            ]
            op_repr[f'quant_params_head{h}'] = f'{node_name}_quant_params_head{h}'

            op_repr['q_offset'] = (q._signed == 0) * int(q.n_levels // 2)
            op_repr['k_offset'] = (k._signed == 0) * int(k.n_levels // 2)
            op_repr['output_offset'] = 0
            if hasattr(data_out, "_signed") and hasattr(data_out, "n_levels"):
                op_repr['output_offset'] = -(data_out._signed == 0) * int(data_out.n_levels // 2)

        op_repr['data_in_array'] = f"{node_name}_data_in_array"
        op_repr['quant_params_array'] = f"{node_name}_quant_params_array"

        return ctxt, op_repr, name_list


mempool_parallel_template_1h = _1HSATemplate("""
// ITA M1HSA (Name: ${nodeName}, Op: ${nodeOp})
mempool_barrier(numThreads);
M1HSA_s8_ITA(
    ${q}, ${k}, ${data_in},
    ${S}, ${E}, ${P},
    &${quant_param},
    ${data_out},
    ${q_offset}, ${k_offset}, ${output_offset},
    core_id,
    numThreads
);
mempool_barrier(numThreads);
""")

mempool_parallel_template_2h = _MHSATemplate("""
// ITA M2HSA (Name: ${nodeName}, Op: ${nodeOp})
mempool_barrier(numThreads);

int8_t *${data_in_array}[] = { ${data_in_head0}, ${data_in_head1} };
ita_quant_t const *${quant_params_array}[] = { &${quant_params_head0}, &${quant_params_head1}};

M2HSA_s8_ITA(
    ${q}, ${k}, ${data_in_array},
    ${S}, ${E}, ${P},
    ${quant_params_array},
    ${data_out},
    ${q_offset}, ${k_offset}, ${output_offset},
    core_id,
    numThreads
);
mempool_barrier(numThreads);
""")

mempool_parallel_template_4h = _MHSATemplate("""
// ITA M4HSA (Name: ${nodeName}, Op: ${nodeOp})
mempool_barrier(numThreads);

int8_t *${data_in_array}[] = { ${data_in_head0}, ${data_in_head1}, ${data_in_head2}, ${data_in_head3} };
ita_quant_t const *${quant_params_array}[] = { &${quant_params_head0}, &${quant_params_head1}, &${quant_params_head2}, &${quant_params_head3}};

M4HSA_s8_ITA(
    ${q}, ${k}, ${data_in_array},
    ${S}, ${E}, ${P},
    ${quant_params_array},
    ${data_out},
    ${q_offset}, ${k_offset}, ${output_offset},
    core_id,
    numThreads
);
mempool_barrier(numThreads);
""")
