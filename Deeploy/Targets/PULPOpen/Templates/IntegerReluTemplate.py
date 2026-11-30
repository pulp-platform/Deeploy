# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import NodeTemplate

referenceTemplate = NodeTemplate("""
// Relu (Name: ${nodeName}, Op: ${nodeOp})
int32_t ${nodeName}_chunk = (${size} >> LOG2(NUM_CORES)) + ((${size} & (NUM_CORES - 1)) != 0);
int32_t ${nodeName}_start = MIN(${nodeName}_chunk * (int32_t)pi_core_id(), ${size});
int32_t ${nodeName}_end = MIN(${nodeName}_start + ${nodeName}_chunk, ${size});
for (int32_t i = ${nodeName}_start; i < ${nodeName}_end; i++) {
    ${data_out}[i] = MAX(${data_in}[i], 0);
}
""")
