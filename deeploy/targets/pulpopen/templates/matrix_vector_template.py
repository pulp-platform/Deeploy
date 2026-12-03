# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _PULPMatrixVectorTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        signed_w = ctxt.lookup(op_repr['B'])._type.referenced_type.type_min < 0
        signed_i = ctxt.lookup(op_repr['A'])._type.referenced_type.type_min < 0
        signed_o = ctxt.lookup(op_repr['data_out'])._type.referenced_type.type_min < 0
        op_repr['weight_signed'] = signed_w
        op_repr['input_signed'] = signed_i
        op_repr['output_signed'] = signed_o

        return ctxt, op_repr, []


reference_template = _PULPMatrixVectorTemplate("""
// MatrixVec (Name: ${nodeName}, Op: ${nodeOp})

int8_t ${nodeName}_core_id = pi_core_id();
int8_t ${nodeName}_log2Core = log2(NUM_CORES);
int16_t ${nodeName}_chunk = (${int(batch)} >> ${nodeName}_log2Core) + ((${int(batch)} & (NUM_CORES-1))!=0);
int16_t ${nodeName}_chunk_start = MIN(${nodeName}_chunk*${nodeName}_core_id, ${int(batch)});
int16_t ${nodeName}_chunk_stop = MIN(${nodeName}_chunk_start + ${nodeName}_chunk, ${int(batch)} + 1);

int8_t* ref_${nodeName}_${A} = ${A} + (${nodeName}_chunk_start * ${M}*${N});
% if W_batched:
int8_t* ref_${nodeName}_${B} = ${B} + (${nodeName}_chunk_start * ${O}*${N});
% else:
int8_t* ref_${nodeName}_${B} = ${B};
% endif

int8_t* ref_${nodeName}_${data_out} = ${data_out} + (${nodeName}_chunk_start * ${O}*${M});

for (uint32_t i=${nodeName}_chunk_start;i<${nodeName}_chunk_stop;i++){
     gemv_s8_s8_plp(ref_${nodeName}_${A}, NULL, ref_${nodeName}_${data_out}, ref_${nodeName}_${B}, ${mul}, ${C}, 1, ${log2D}, ${N}, ${O}, 1, 1);
     ref_${nodeName}_${A} += (${M}*${N});
     ref_${nodeName}_${data_out} += (${O}*${M});

% if W_batched:
     ref_${nodeName}_${B} += ${N} * ${O};
% endif

}
""")
