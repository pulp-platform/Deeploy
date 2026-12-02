# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy

import numpy as np

from Deeploy.CommonExtensions.DataTypes import integer_data_types as DataTypes
from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer
from Deeploy.Targets.Generic.Templates import ReduceMeanTemplate, RequantShiftTemplate, TransposeTemplate

from . import ConvTemplate, GEMMTemplate


class _CLCATemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

        reduce_mean_template = ReduceMeanTemplate.reference_template
        conv_template = ConvTemplate.cmsis2d_8_template
        rqs_mm_template = GEMMTemplate.linear_8_template
        rqs_template = RequantShiftTemplate.reference_template
        transpose_template = TransposeTemplate.reference_template

        self.sub_templates["reduceMean"] = (reduce_mean_template, self.reduce_mean_generator)

        self.sub_templates["convQ"] = (conv_template, self.conv_q_generator)
        self.sub_templates["convV"] = (conv_template, self.conv_v_generator)
        self.sub_templates["convO"] = (conv_template, self.conv_o_generator)

        self.sub_templates["RQK"] = (rqs_template, self.rqs_k_generator)
        self.sub_templates["RQDelta"] = (rqs_template, self.rqs_delta_generator)

        self.sub_templates["PreTransposeV"] = (transpose_template, self.trans_q_generator)
        self.sub_templates["PostTransposeV"] = (transpose_template, self.trans_q_generator)

        self.sub_templates["TransposeQ"] = (transpose_template, self.trans_q_generator)
        self.sub_templates["TransposeO"] = (transpose_template, self.trans_o_generator)

        self.sub_templates["MMA"] = (rqs_mm_template, self.mma_generator)

    def mma_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        ctxt, op_repr = copy.deepcopy(ctxt), copy.deepcopy(op_repr)

        k = ctxt.lookup("K", _id = op_repr['id'])
        v = ctxt.lookup("V", _id = op_repr['id'])
        a = ctxt.lookup("A", _id = op_repr['id'])

        op_repr['A'] = k.name
        op_repr['B'] = v.name
        op_repr['data_out'] = a.name
        op_repr['C'] = op_repr['preattn_requant_add']

        op_repr['size'] = np.prod(k.shape) // op_repr['heads']
        op_repr['alpha'] = 1.0
        op_repr['beta'] = 1.0
        op_repr['transA'] = 0
        op_repr['transB'] = 1

        op_repr['mul'] = op_repr['preattn_requant_mul']
        op_repr['shift'] = op_repr['preattn_requant_div']
        op_repr['channels'] = 1

        return ctxt, op_repr

    def trans_q_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        q = ctxt.lookup("Q", _id = op_repr['id'])
        qt = ctxt.lookup("QT", _id = op_repr['id'])

        op_repr['data_in'] = q.name
        op_repr['data_in_type'] = q._type
        op_repr['data_in_shape'] = [1, op_repr['heads'], op_repr['dim_head'], op_repr['q_shape'][-1]]
        op_repr['data_out'] = qt.name
        op_repr['data_out_type'] = qt._type
        op_repr['data_out_shape'] = [1, op_repr['heads'], op_repr['q_shape'][-1], op_repr['dim_head']]
        op_repr['perm'] = [0, 1, 3, 2]

        return ctxt, op_repr

    def trans_o_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        o = ctxt.lookup("O", _id = op_repr['id'])
        ot = ctxt.lookup("OT", _id = op_repr['id'])

        op_repr['data_in'] = o.name
        op_repr['data_in_type'] = o._type
        op_repr['data_in_shape'] = [1, op_repr['heads'], op_repr['q_shape'][-1], op_repr['dim_head']]
        op_repr['data_out'] = ot.name
        op_repr['data_out_type'] = ot._type
        op_repr['data_out_shape'] = [1, op_repr['heads'], op_repr['dim_head'], op_repr['q_shape'][-1]]
        op_repr['perm'] = [0, 1, 3, 2]

        return ctxt, op_repr

    def rqs_delta_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        k = ctxt.lookup("K", _id = op_repr['id'])
        rk = ctxt.lookup("RK", _id = op_repr['id'])

        op_repr['data_in'] = k.name
        op_repr['data_in_type'] = k._type
        op_repr['data_out'] = rk.name
        op_repr['size'] = op_repr['input_size_KV']
        op_repr['mul'] = op_repr['kdiv_requant_mul']
        op_repr['add'] = op_repr['kdiv_requant_add']
        op_repr['log2D'] = op_repr['kdiv_requant_div']
        op_repr['channels'] = 1

        return ctxt, op_repr

    def rqs_k_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        v = ctxt.lookup("V", _id = op_repr['id'])
        k = ctxt.lookup("K", _id = op_repr['id'])

        op_repr['data_in'] = v.name
        op_repr['data_in_type'] = v._type
        op_repr['data_out'] = k.name
        op_repr['size'] = op_repr['input_size_KV']
        op_repr['mul'] = op_repr['wk_requant_mul']
        op_repr['add'] = op_repr['wk_requant_add']
        op_repr['log2D'] = op_repr['wk_requant_div']
        op_repr['channels'] = 1

        return ctxt, op_repr

    def conv_o_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        conv_ctxt, conv_rep = self.conv_generator(ctxt, op_repr)

        ot = ctxt.lookup("OT", _id = op_repr['id'])

        conv_rep['data_in'] = ot.name
        conv_rep['weight'] = conv_rep['wo_weight']
        conv_rep['add'] = conv_rep['wo_bias']
        conv_rep['dim_im_in_x'] = conv_rep['q_shape'][2]
        conv_rep['dim_im_out_x'] = conv_rep['q_shape'][2]
        conv_rep['mul'] = conv_rep['wo_requant_mul']
        conv_rep['shift'] = conv_rep['wo_requant_div']
        conv_rep['ch_im_in'] = conv_rep['dim_head'] * conv_rep['heads']
        conv_rep['ch_im_out'] = conv_rep['out_dim']

        return conv_ctxt, conv_rep

    def conv_v_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        conv_ctxt, conv_rep = self.conv_generator(ctxt, op_repr)

        v = ctxt.lookup("V", _id = op_repr['id'])

        conv_rep['data_in'] = conv_rep['k']
        conv_rep['weight'] = conv_rep['wk_weight']
        conv_rep['add'] = conv_rep['wk_bias']
        conv_rep['data_out'] = v.name
        conv_rep['dim_im_in_x'] = conv_rep['kv_shape'][2]
        conv_rep['dim_im_out_x'] = conv_rep['kv_shape'][2]
        conv_rep['mul'] = conv_rep['wv_requant_mul']
        conv_rep['shift'] = conv_rep['wv_requant_div']
        conv_rep['ch_im_in'] = conv_rep['kv_shape'][1]
        conv_rep['ch_im_out'] = conv_rep['dim_head'] * conv_rep['heads']

        return conv_ctxt, conv_rep

    def conv_q_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        conv_ctxt, conv_rep = self.conv_generator(ctxt, op_repr)

        q = ctxt.lookup("Q", _id = op_repr['id'])

        conv_rep['data_in'] = conv_rep['q']
        conv_rep['weight'] = conv_rep['wq_weight']
        conv_rep['add'] = conv_rep['wq_bias']
        conv_rep['data_out'] = q.name
        conv_rep['dim_im_in_x'] = conv_rep['q_shape'][2]
        conv_rep['dim_im_out_x'] = conv_rep['q_shape'][2]
        conv_rep['mul'] = conv_rep['wq_requant_mul']
        conv_rep['shift'] = conv_rep['wq_requant_div']
        conv_rep['ch_im_in'] = conv_rep['q_shape'][1]
        conv_rep['ch_im_out'] = conv_rep['dim_head'] * conv_rep['heads']

        return conv_ctxt, conv_rep

    def conv_generator(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        conv_rep = copy.deepcopy(op_repr)
        conv_ctxt = copy.deepcopy(ctxt)

        # Same for all convs
        conv_rep['dilation_x'] = 1
        conv_rep['dilation_y'] = 1
        conv_rep['padding_x'] = 0
        conv_rep['padding_y'] = 0
        conv_rep['stride_x'] = 1
        conv_rep['stride_y'] = 1
        conv_rep['dim_kernel_x'] = 1
        conv_rep['dim_kernel_y'] = 1
        conv_rep['dim_im_in_y'] = 1
        conv_rep['dim_im_out_y'] = 1

        return conv_ctxt, conv_rep

    def reduce_mean_generator(self, ctxt: NetworkContext,
                              op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        k = ctxt.lookup("K", _id = op_repr['id'])
        e = ctxt.lookup("E", _id = op_repr['id'])

        op_repr['data_in'] = k.name
        op_repr['data_in_type'] = k._type
        op_repr['data_out'] = e.name
        op_repr['data_out_type'] = e._type

        op_repr['data_in_shape'] = [1, op_repr['heads'], op_repr['dim_head'], op_repr['kv_shape'][-1]]
        op_repr['data_out_shape'] = [1, op_repr['heads'], op_repr['dim_head']]
        op_repr['size'] = op_repr['heads'] * op_repr['dim_head'] * op_repr['kv_shape'][2]
        op_repr['axisLength'] = op_repr['kv_shape'][-1]
        op_repr['axes'] = [3]

        return ctxt, op_repr

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        q = VariableBuffer("Q", [op_repr['heads'], op_repr['dim_head'], op_repr['q_shape'][-1]], 256)
        q._type = DataTypes.int8_t
        q._signed = False
        q._deploy = False

        qt = VariableBuffer("QT", [op_repr['heads'], op_repr['q_shape'][-1], op_repr['dim_head']], 256)
        qt._type = DataTypes.int8_t
        qt._signed = False
        qt._deploy = False

        k = VariableBuffer("K", [op_repr['heads'], op_repr['dim_head'], op_repr['kv_shape'][-1]], 256)
        k._type = DataTypes.int8_t
        k._signed = False
        k._deploy = False

        rk = VariableBuffer("RK", [op_repr['heads'], op_repr['dim_head'], op_repr['kv_shape'][-1]], 256)
        rk._type = DataTypes.int8_t
        rk._signed = True
        rk._deploy = False

        v = VariableBuffer("V", [op_repr['heads'], op_repr['dim_head'], op_repr['kv_shape'][-1]], 256)
        v._type = DataTypes.int8_t
        v._signed = True
        v._deploy = False

        vt = VariableBuffer("VT", [op_repr['heads'], op_repr['kv_shape'][-1], op_repr['dim_head']], 256)
        vt._type = DataTypes.int8_t
        vt._signed = True
        vt._deploy = False

        e = VariableBuffer("E", [op_repr['heads'], op_repr['dim_head'], 1], 256)
        e._type = DataTypes.int8_t
        e._signed = False
        e._deploy = False

        a = VariableBuffer("A", [op_repr['heads'], op_repr['dim_head'], op_repr['dim_head']], 256)
        a._type = DataTypes.int8_t
        a._signed = False
        a._deploy = False

        aa = VariableBuffer("AA", [op_repr['heads'], op_repr['dim_head'], op_repr['q_shape'][-1]], 2**32)
        aa._type = DataTypes.int32_t
        aa._signed = True
        aa._deploy = False

        b = VariableBuffer("B", [op_repr['heads'], op_repr['q_shape'][-1], 1], 2**32)
        b._type = DataTypes.int32_t
        b._signed = True
        b._deploy = False

        o = VariableBuffer("O", [1, op_repr['heads'], op_repr['q_shape'][-1], op_repr['dim_head']], 256)
        o._type = DataTypes.int8_t
        o._signed = True
        o._deploy = False

        ot = VariableBuffer("OT", [
            1,
            op_repr['heads'] * op_repr['dim_head'],
            op_repr['q_shape'][-1],
        ], 256)
        ot._type = DataTypes.int8_t
        ot._signed = True
        ot._deploy = False

        op_repr['id'] = op_repr['data_out']

        ctxt.add(q, 'internal', _id = op_repr['id'])
        op_repr['Q'] = q.name
        ctxt.add(qt, 'internal', _id = op_repr['id'])
        op_repr['QT'] = qt.name
        ctxt.add(k, 'internal', _id = op_repr['id'])
        op_repr['K'] = k.name
        ctxt.add(rk, 'internal', _id = op_repr['id'])
        op_repr['RK'] = rk.name
        ctxt.add(v, 'internal', _id = op_repr['id'])
        op_repr['V'] = v.name
        ctxt.add(vt, 'internal', _id = op_repr['id'])
        op_repr['VT'] = vt.name
        ctxt.add(e, 'internal', _id = op_repr['id'])
        op_repr['E'] = e.name
        ctxt.add(a, 'internal', _id = op_repr['id'])
        op_repr['A'] = a.name
        ctxt.add(aa, 'internal', _id = op_repr['id'])
        op_repr['AA'] = aa.name
        ctxt.add(b, 'internal', _id = op_repr['id'])
        op_repr['B'] = b.name
        ctxt.add(o, 'internal', _id = op_repr['id'])
        op_repr['O'] = o.name
        ctxt.add(ot, 'internal', _id = op_repr['id'])
        op_repr['OT'] = ot.name

        return ctxt, op_repr, []


reference_template = _CLCATemplate("""
<%
sizeV = heads*dim_head*kv_shape[2]
%>
// alloc V
int8_t* ${V} = deeploy_malloc(${sizeV});
am_util_stdio_printf("Alloc V at 0x\%x\\n", ${V});
// V <- k * WKV
${RENDER_convV}
//am_util_stdio_printf("Comp V\\n");
// alloc K
<%
sizeK = heads*dim_head*kv_shape[2]
%>
int8_t* ${K} = deeploy_malloc(${sizeK});
//am_util_stdio_printf("Alloc K at 0x\%x\\n", ${K});
// K <- RQ(V)
${RENDER_RQK}
// alloc A
<%
sizeA = heads*dim_head*dim_head
%>
// RK <- RQ(K)
int8_t* ${RK} = deeploy_malloc(${sizeK});
//am_util_stdio_printf("Alloc RK at 0x\%x\\n", ${RK});
${RENDER_RQDelta}
int8_t* ${A} = (int8_t*)deeploy_malloc(sizeof(int8_t) * ${sizeA});
//am_util_stdio_printf("Alloc A at 0x\%x\\n", ${A});
// A <- RQS(KT x V)
// Headwise MMA
int8_t* OG_${A} = ${A};
int8_t* OG_${RK} = ${RK};
int8_t* OG_${V} = ${V};
for (int head=0; head<${heads}; head++){
${RENDER_MMA}
${A} += ${dim_head}*${dim_head};
${RK} += ${kv_shape[-1]}*${dim_head};
${V} += ${kv_shape[-1]}*${dim_head};
}
${A} = OG_${A};
${RK} = OG_${RK};
${V} = OG_${V};
//am_util_stdio_printf("Comp A\\n");
free(${RK});
//am_util_stdio_printf("Free RK at 0x\%x\\n", ${RK});
// alloc E
<%
sizeE = heads*dim_head
%>
int8_t* ${E} = deeploy_malloc(${sizeE});
//am_util_stdio_printf("Alloc E at 0x\%x\\n", ${E});
// E <- mean(K)
${RENDER_reduceMean}
//am_util_stdio_printf("Comp E\\n");
// free K
free(${K});
//am_util_stdio_printf("Free K at 0x\%x\\n", ${K});
// free V
free(${V});
//am_util_stdio_printf("Free V at 0x\%x\\n", ${V});
// alloc Q
<%
sizeQ = heads*dim_head*q_shape[2]
%>
int8_t* ${Q} = deeploy_malloc(${sizeQ});
//am_util_stdio_printf("Alloc Q at 0x\%x\\n", ${Q});
// Q <- q * WQ
${RENDER_convQ}
// alloc QT
int8_t* ${QT} = deeploy_malloc(${sizeQ});
//am_util_stdio_printf("Alloc QT at 0x\%x\\n", ${QT});
// transpose Q -> QT
${RENDER_TransposeQ}
// free Q
free(${Q});
//am_util_stdio_printf("Free Q at 0x\%x\\n", ${Q});
// alloc AA
<%
sizeAA = heads*dim_head*dim_head
%>
int32_t* ${AA} = (int32_t*)deeploy_malloc((sizeof(int32_t)) * ${sizeAA});
//am_util_stdio_printf("Alloc AA at 0x\%x\\n", ${AA});
// AA <- Q x A
int32_t* OG_${AA} = ${AA};
int8_t* OG_${QT} = ${QT};
for (int head=0; head<${heads}; head++){
MatMul_s8_s8_s32(${QT}, ${A}, ${AA}, ${q_shape[-1]}, ${dim_head}, ${dim_head});
${QT} += ${q_shape[-1]} * ${dim_head};
${A} += ${dim_head} * ${dim_head};
${AA} += ${q_shape[-1]} * ${dim_head};
}
${AA} = OG_${AA};
${A} = OG_${A};
${QT} = OG_${QT};
//am_util_stdio_printf("Comp AA\\n");
// free A
free(${A});
//am_util_stdio_printf("Free A at 0x\%x\\n", ${A});
  //am_util_delay_ms(5);
// alloc B
<%
sizeB = heads*dim_head
%>
int32_t* ${B} = (int32_t*)deeploy_malloc((sizeof(int32_t)) * ${sizeB});
//am_util_stdio_printf("Alloc B at 0x\%x\\n", ${B});
  //am_util_delay_ms(5);
// B <- Q x E
int8_t* OG_${E} = ${E};
int32_t* OG_${B} = ${B};
for (int head=0; head<${heads}; head++){
MatMul_s8_s8_s32(${QT}, ${E}, ${B}, ${q_shape[-1]}, ${dim_head}, 1);
${QT} += ${q_shape[-1]} * ${dim_head};
${E} += ${dim_head};
${B} += ${q_shape[-1]};
}
${E} = OG_${E};
${B} = OG_${B};
${QT} = OG_${QT};
//am_util_stdio_printf("QT: 0x%x \\n", ${QT});
//am_util_stdio_printf("Comp B \\n");
  //am_util_delay_ms(5);
// free o
free(${QT});
//am_util_stdio_printf("Free QT at 0x\%x\\n", ${QT});
  //am_util_delay_ms(5);
// free E
free(${E});
//am_util_stdio_printf("Free E at 0x\%x\\n", ${E});
  //am_util_delay_ms(5);
// alloc _o
<%
sizeO = sizeQ
%>
int8_t* ${O} = deeploy_malloc(${sizeO});
//am_util_stdio_printf("Alloc O at 0x\%x\\n", ${O});
RQDivKernel_s32_s8(${AA}, ${B}, ${sizeAA}, ${sizeB}, ${O}, ${Delta}, ${eps}, ${eta}, *${postattn_requant_mul}, *${postattn_requant_add}, *${postattn_requant_div});
//am_util_stdio_printf("Comp O\\n");
  //am_util_delay_ms(5);
// free AA
free(${AA});
//am_util_stdio_printf("Free AA at 0x\%x\\n", ${AA});
  //am_util_delay_ms(5);
// free B
free(${B});
//am_util_stdio_printf("Free B at 0x\%x\\n", ${B});
  //am_util_delay_ms(5);

// alloc OT
int8_t* ${OT} = deeploy_malloc(${sizeQ});
//am_util_stdio_printf("Alloc OT at 0x\%x\\n", ${OT});
  //am_util_delay_ms(5);
// transpose O -> OT
${RENDER_TransposeO}
// free O
free(${O});
//am_util_stdio_printf("Free O at 0x\%x\\n", ${O});
  //am_util_delay_ms(5);
// data_out <- o * WO
${RENDER_convO}
//am_util_stdio_printf("Comp Output \\n");
  //am_util_delay_ms(5);
// free o
free(${OT});
am_util_stdio_printf("Free OT at 0x\%x\\n", ${OT});
am_util_delay_ms(15);

""")
