# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _GemmTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        c = ctxt.lookup(op_repr['C'])
        y = ctxt.lookup(op_repr['data_out'])

        op_repr['A_offset'] = 0
        op_repr['B_offset'] = 0
        op_repr['C_offset'] = 0
        op_repr['Y_offset'] = 0

        if hasattr(a, "_signed") and hasattr(a, "n_levels"):
            op_repr['A_offset'] = (a._signed == 0) * int(a.n_levels / 2)
        if hasattr(b, "_signed") and hasattr(b, "n_levels"):
            op_repr['B_offset'] = (b._signed == 0) * int(b.n_levels / 2)
        if hasattr(c, "_signed") and hasattr(c, "n_levels"):
            op_repr['C_offset'] = -(c._signed == 0) * int(c.n_levels / 2)
        if hasattr(y, "_signed") and hasattr(y, "n_levels"):
            op_repr['Y_offset'] = -(y._signed == 0) * int(y.n_levels / 2)

        return ctxt, op_repr, []


reference_template = _GemmTemplate("""
// GEMM (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${A_type.type_name} ref_${data_out}_${A} = ${A};
    ${B_type.type_name} ref_${data_out}_${B} = ${B};
    ${C_type.type_name} ref_${data_out}_${C} = ${C};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for(uint32_t i=0;i<${batch};i++){
        Gemm_s${A_type.referenced_type.type_width}_s${B_type.referenced_type.type_width}_s${C_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}(
            ref_${data_out}_${A},
            ref_${data_out}_${B},
            ref_${data_out}_${C},
            ref_${data_out}_${data_out},
            ${M},
            ${N},
            ${O},
            ${alpha},
            ${beta},
            ${transA},
            ${transB},
            ${A_offset},
            ${B_offset},
            ${C_offset},
            ${Y_offset}
        );

        ref_${data_out}_${A} += ${M} * ${N};
        ref_${data_out}_${B} += ${N} * ${O};
        ref_${data_out}_${C} += ${M} * ${O};
        ref_${data_out}_${data_out} += ${M} * ${O};
    }
END_SINGLE_CORE
""")
