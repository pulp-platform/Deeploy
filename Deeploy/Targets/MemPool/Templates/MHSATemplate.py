# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import int8_t
from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation

# ITA Configuration
_SPLIT = 4
_ITA_S = 64
_ITA_E = 64
_ITA_P = 64


class _MHSATemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        name_list = []

        node_name = op_repr['nodeName']
        data_out = ctxt.lookup(op_repr['data_out'])

        wq_bias = ctxt.lookup(op_repr['wq_bias'])
        wk_bias = ctxt.lookup(op_repr['wk_bias'])
        wv_bias = ctxt.lookup(op_repr['wv_bias'])
        wo_bias = ctxt.lookup(op_repr['wo_bias'])
        wq_weight = ctxt.lookup(op_repr['wq_weight'])
        wk_weight = ctxt.lookup(op_repr['wk_weight'])
        wv_weight = ctxt.lookup(op_repr['wv_weight'])
        wo_weight = ctxt.lookup(op_repr['wo_weight'])
        q = ctxt.lookup(op_repr['q'])
        k = ctxt.lookup(op_repr['k'])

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

        pad_s = _ITA_S - s
        pad_e = _ITA_E - e
        pad_p = _ITA_P - p

        # Extract values and transform them to layout required by ITA
        wq_bias_ita = wq_bias.values.reshape(n, s, p)
        wq_bias_ita = np.pad(wq_bias_ita, ((0, 0), (0, pad_s), (0, pad_p)))
        wq_bias_ita = np.reshape(np.split(wq_bias_ita, _SPLIT, axis = 2), (n, _ITA_S, _ITA_P))

        wk_bias_ita = wk_bias.values.reshape(n, s, p)
        wk_bias_ita = np.pad(wk_bias_ita, ((0, 0), (0, pad_s), (0, pad_p)))
        wk_bias_ita = np.reshape(np.split(wk_bias_ita, _SPLIT, axis = 2), (n, _ITA_S, _ITA_P))

        wv_bias_ita = wv_bias.values.reshape(n, s, p)
        wv_bias_ita = np.pad(wv_bias_ita, ((0, 0), (0, pad_s), (0, pad_p)))
        wv_bias_ita = np.reshape(np.split(np.reshape(np.transpose(wv_bias_ita), (n, _ITA_P, _ITA_S)), _SPLIT, axis = 2),
                                 (n, _ITA_P, _ITA_S))

        wo_bias_ita = wo_bias.values.reshape(n, s, e)
        wo_bias_ita = np.pad(wo_bias_ita, ((0, 0), (0, pad_s), (0, pad_e)))
        wo_bias_ita = np.reshape(np.split(wo_bias_ita, _SPLIT, axis = 2), (n, _ITA_S, _ITA_E))

        wq_weight_ita = wq_weight.values.reshape(n, e, p)
        wq_weight_ita = np.pad(wq_weight_ita, ((0, 0), (0, pad_e), (0, pad_p)))
        wq_weight_ita = np.concatenate(
            [np.concatenate(np.split(np.transpose(wq_weight_ita[i]), _SPLIT, axis = 1)) for i in range(n)])
        wq_weight_ita = np.reshape(wq_weight_ita, (n, _ITA_P, _ITA_E))

        wk_weight_ita = wk_weight.values.reshape(n, e, p)
        wk_weight_ita = np.pad(wk_weight_ita, ((0, 0), (0, pad_e), (0, pad_p)))
        wk_weight_ita = np.concatenate([np.transpose(wk_weight_ita[i]) for i in range(n)])
        wk_weight_ita = np.reshape(wk_weight_ita, (n, _ITA_P, _ITA_E))

        wv_weight_ita = wv_weight.values.reshape(n, e, p)
        wv_weight_ita = np.pad(wv_weight_ita, ((0, 0), (0, pad_e), (0, pad_p)))
        wv_weight_ita = np.concatenate([np.transpose(wv_weight_ita[i]) for i in range(n)])
        wv_weight_ita = np.reshape(wv_weight_ita, (n, _ITA_P, _ITA_E))

        wo_weight_ita = wo_weight.values.reshape(n, p, e)
        wo_weight_ita = np.pad(wo_weight_ita, ((0, 0), (0, pad_p), (0, pad_e)))
        wo_weight_ita = np.concatenate([np.transpose(wo_weight_ita[i]) for i in range(n)])
        wo_weight_ita = np.reshape(wo_weight_ita, (n, _ITA_E, _ITA_P))

        # Create dummy array for key and values
        q_ita = np.zeros((1, _ITA_S, _ITA_E))
        k_ita = np.zeros((1, _ITA_S, _ITA_E))

        # Fuse all inputs together and store in L2
        data = np.stack([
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
            op_repr['wq_requant_mul'],
            op_repr['wk_requant_mul'],
            op_repr['preattn_requant_mul'],
            op_repr['wv_requant_mul'],
            op_repr['postattn_requant_mul'],
            op_repr['wo_requant_mul'],
            0,
            0,
        ])
        requant_mult = ctxt.constant_buffer_cls(name = f'{node_name}_requant_mult',
                                                shape = requant_mult_data.shape,
                                                values = requant_mult_data)
        ctxt.add(requant_mult, 'global')
        requant_mult._type = pointer_class(int8_t)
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
        requant_shift._type = pointer_class(int8_t)
        op_repr['requant_shift'] = requant_shift.name
        name_list += [requant_shift.name]

        requant_add_data = np.array([
            op_repr['wq_requant_add'],
            op_repr['wk_requant_add'],
            op_repr['preattn_requant_add'],
            op_repr['wv_requant_add'],
            op_repr['postattn_requant_add'],
            op_repr['wo_requant_add'],
            0,
            0,
        ])
        requant_add = ctxt.constant_buffer_cls(name = f'{node_name}_requant_add',
                                               shape = requant_add_data.shape,
                                               values = requant_add_data)
        ctxt.add(requant_add, 'global')
        requant_add._type = pointer_class(int8_t)
        op_repr['requant_add'] = requant_add.name
        name_list += [requant_add.name]

        op_repr['q_offset'] = (q._signed == 0) * int(q.n_levels // 2)
        op_repr['k_offset'] = (k._signed == 0) * int(k.n_levels // 2)
        op_repr['output_offset'] = 0
        if hasattr(data_out, "_signed") and hasattr(data_out, "n_levels"):
            op_repr['output_offset'] = -(data_out._signed == 0) * int(data_out.n_levels // 2)

        return ctxt, op_repr, name_list


mempool_parallel_template = _MHSATemplate("""
// ITA MHSA (Name: ${nodeName}, Op: ${nodeOp})
mempool_barrier(numThreads);

<%
    ctxt = locals()['pageargs']
    data_in_strings = ", ".join([ctxt[f"data_in_head{h}"] for h in range(heads)])
    requant_mult_strings = ", ".join([ctxt[f"requant_mult_head{h}"] for h in range(heads)])
    requant_shift_strings = ", ".join([ctxt[f"requant_shift_head{h}"] for h in range(heads)])
    requant_add_strings = ", ".join([ctxt[f"requant_add_head{h}"] for h in range(heads)])
%>
int8_t *data_in_array[] = { ${data_in_strings} };
uint8_t const *requant_mult_array[] = { ${requant_mult_strings} };
uint8_t const *requant_shift_array[] = { ${requant_shift_strings} };
int8_t const *requant_add_array[] = { ${requant_add_strings} };

MHSA_s8_ITA(
    ${q}, ${k}, data_in_array,
    ${S}, ${E},
    requant_mult_array,
    requant_shift_array,
    requant_add_array,
    ${data_out},
    ${q_offset}, ${k_offset}, ${output_offset},
    core_id,
    numThreads
);
mempool_barrier(numThreads);
""")
