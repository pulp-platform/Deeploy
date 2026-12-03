# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// GEMM (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${A_type.type_name} ref_${data_out}_${A} = ${A};
    ${B_type.type_name} ref_${data_out}_${B} = ${B};
    ${C_type.type_name} ref_${data_out}_${C} = ${C};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for(uint32_t i=0; i<${batch}; i++){
        Gemm_fp${A_type.referenced_type.type_width}_fp${B_type.referenced_type.type_width}_fp${C_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}(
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
            ${transB}
        );

        % if A_batched:
        ref_${data_out}_${A} += ${M} * ${N};
        % endif

        % if B_batched:
        ref_${data_out}_${B} += ${N} * ${O};
        % endif

        % if C_batched:
        ref_${data_out}_${C} += ${M} * ${O};
        % endif

        ref_${data_out}_${data_out} += ${M} * ${O};
    }
END_SINGLE_CORE
""")