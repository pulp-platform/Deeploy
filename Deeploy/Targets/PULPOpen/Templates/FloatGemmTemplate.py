# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import float32_t
from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation


class PULPFloatGEMMTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        hasC = op_repr.get('C') is not None
        if op_repr['alpha'] != 1 or (hasC and op_repr['beta'] != 1):
            raise ValueError(f"Float GEMM {op_repr['nodeName']} supports only alpha = 1 and beta = 1, "
                             f"got alpha = {op_repr['alpha']}, beta = {op_repr['beta']}")

        if 'C' not in op_repr or op_repr['C'] is None:
            # No bias case - set C to NULL and provide a default type
            op_repr['C'] = None
            op_repr['C_type'] = pointer_class(float32_t)  # Default to fp32 type
            op_repr['C_batched'] = False

        return ctxt, op_repr, []


reference_template = PULPFloatGEMMTemplate("""
// GEMM (Name: ${nodeName}, Op: ${nodeOp})
${A_type.type_name} ref_${data_out}_${A} = ${A};
${B_type.type_name} ref_${data_out}_${B} = ${B};
% if C is not None:
${C_type.type_name} ref_${data_out}_${C} = ${C};
% else:
${C_type.type_name} ref_${data_out}_C = NULL;
% endif
${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

for(uint32_t i=0; i<${batch}; i++){
    % if C is not None:
    PULP_Gemm_fp${A_type.referenced_type.type_width}_fp${B_type.referenced_type.type_width}_fp${C_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}(
        ref_${data_out}_${A},
        ref_${data_out}_${B},
        ref_${data_out}_${C},
        ref_${data_out}_${data_out},
        ${M},
        ${N},
        ${O},
        ${transA},
        ${transB}
    );
    % else:
    PULP_Gemm_fp${A_type.referenced_type.type_width}_fp${B_type.referenced_type.type_width}_fp${C_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}(
        ref_${data_out}_${A},
        ref_${data_out}_${B},
        NULL,
        ref_${data_out}_${data_out},
        ${M},
        ${N},
        ${O},
        ${transA},
        ${transB}
    );
    % endif
    % if A_batched:
    ref_${data_out}_${A} += ${M} * ${N};
    % endif

    % if B_batched:
    ref_${data_out}_${B} += ${N} * ${O};
    % endif

    % if C is not None and C_batched:
    ref_${data_out}_${C} += ${M} * ${O};
    % endif

    ref_${data_out}_${data_out} += ${M} * ${O};
}
""")
