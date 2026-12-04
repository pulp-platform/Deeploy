# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class PULPGEMMTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Extract signedness information of input, weights and output
        signed_w = ctxt.lookup(op_repr['B'])._type.referenced_type.type_min < 0
        signed_i = ctxt.lookup(op_repr['A'])._type.referenced_type.type_min < 0
        signed_o = ctxt.lookup(op_repr['data_out'])._type.referenced_type.type_min < 0
        op_repr['weight_signed'] = signed_w
        op_repr['input_signed'] = signed_i
        op_repr['output_signed'] = signed_o

        return ctxt, op_repr, []


pulp_gemm_8_template = PULPGEMMTemplate("""
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if weight_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>
// PULP NN GEMM
int8_t* ref_${data_out}_${A} = ${A};
int8_t* ref_${data_out}_${B} = ${B};
int8_t* ref_${data_out}_${data_out} = ${data_out};
for(int i=0;i<${batch};i++){
for(int j=0;j<${M};j++){
// LMACAN: In some edge cases sporadic errors happen if this loop is not added.
// We believe this is due to missing bubbles in the pipeline that break operator forwarding.
// Breaking test:
//   `python deeployRunner_tiled_siracusa.py -t=Tests/Models/Transformer --defaultMemLevel=L3 --doublebuffer --l1=30000`
#pragma unroll 1
for(int k=0;k<3;k++){
  asm volatile("nop" ::);
}
pulp_nn_linear${signatureString}(ref_${data_out}_${A}, NULL, ref_${data_out}_${data_out}, ref_${data_out}_${B}, ${mul}, ${C}, 1, ${log2D}, ${N}, ${O}, 1, 1);
ref_${data_out}_${A} += ${N};
ref_${data_out}_${data_out} += ${O};
}
% if W_batched:
ref_${data_out}_${B} += ${N} * ${O};
% endif
}
""")


class _MatMulTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        c = ctxt.lookup(op_repr['data_out'])

        op_repr['A_offset'] = 0
        op_repr['B_offset'] = 0
        op_repr['C_offset'] = 0

        if hasattr(a, "n_levels"):
            op_repr['A_offset'] = (a._type.referenced_type.type_min == 0) * int(a.n_levels / 2)
        if hasattr(b, "n_levels"):
            op_repr['B_offset'] = (b._type.referenced_type.type_min == 0) * int(b.n_levels / 2)
        if hasattr(c, "n_levels"):
            op_repr['C_offset'] = -(c._type.referenced_type.type_min == 0) * int(c.n_levels / 2)

        return ctxt, op_repr, []


pulp_mm_8_template = _MatMulTemplate("""
// MatMul (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${A_type.type_name} ref_${data_out}_${A} = ${A};
    ${B_type.type_name} ref_${data_out}_${B} = ${B};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for(uint32_t i=0;i<${batch};i++){
        MatMul_s${A_type.referenced_type.type_width}_s${B_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}(
            ref_${data_out}_${A},
            ref_${data_out}_${B},
            ref_${data_out}_${data_out},
            ${M},
            ${N},
            ${O},
            0, 0, ${C_offset}
        );

        ref_${data_out}_${A} += ${M} * ${N};
        ref_${data_out}_${B} += ${N} * ${O};
        ref_${data_out}_${data_out} += ${M} * ${O};
    }
END_SINGLE_CORE
""")
