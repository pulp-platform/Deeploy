# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NetworkContext, NodeTemplate, OperatorRepresentation


class MatMulTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        c = ctxt.lookup(op_repr['data_out'])
        op_repr['A_offset'] = (not a._signed) * int(a.n_levels / 2)
        op_repr['B_offset'] = (not b._signed) * int(b.n_levels / 2)
        op_repr['C_offset'] = -(not c._signed) * int(c.n_levels / 2)

        return ctxt, op_repr, []


reference_template = MatMulTemplate("""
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
            ${A_offset}, ${B_offset}, ${C_offset}
        );

        ref_${data_out}_${A} += ${M} * ${N};
        ref_${data_out}_${B} += ${N} * ${O};
        ref_${data_out}_${data_out} += ${M} * ${O};
    }
END_SINGLE_CORE
""")
