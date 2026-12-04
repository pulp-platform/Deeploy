# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// Matmul with row parallelism (Name: ${nodeName}, Op: ${nodeOp})

for(uint32_t b=0; b<${batch}; b++) {
    % if A_batched:
    ${A_type.type_name} batch_A = ${A} + b * ${M} * ${N};
    % else:
    ${A_type.type_name} batch_A = ${A};
    % endif

    % if B_batched:
    ${B_type.type_name} batch_B = ${B} + b * ${N} * ${O};
    % else:
    ${B_type.type_name} batch_B = ${B};
    % endif

    ${data_out_type.type_name} batch_out = ${data_out} + b * ${M} * ${O};

    PULP_MatMul_fp32_fp32_fp32_unroll1x7(
        batch_A,
        batch_B,
        batch_out,
        ${M},
        ${N},
        ${O}
    );
}
""")