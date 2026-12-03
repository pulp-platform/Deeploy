# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// Float Layernorm (Name: ${nodeName}, Op: ${nodeOp})
PULP_Layernorm_fp${data_in_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}(
    ${data_in},
    ${data_out},
    ${weight},
    ${bias},
    ${size},
    ${lastDimLength},
    ${epsilon}
);
""")

reference_grad_template = NodeTemplate("""
// FloatLayernormGrad Parallel (Name: ${nodeName}, Op: ${nodeOp})

int8_t ${nodeName}_core_id = pi_core_id();
int8_t ${nodeName}_log2Core = log2(NUM_CORES);

int32_t ${nodeName}_seq_length = ${size} / ${lastDimLength};
int32_t ${nodeName}_chunk = (${nodeName}_seq_length >> ${nodeName}_log2Core) +
                          ((${nodeName}_seq_length & (NUM_CORES-1)) != 0);
int32_t ${nodeName}_start = MIN(${nodeName}_chunk * ${nodeName}_core_id, ${nodeName}_seq_length);
int32_t ${nodeName}_end = MIN(${nodeName}_start + ${nodeName}_chunk, ${nodeName}_seq_length);

int32_t ${nodeName}_elem_start = ${nodeName}_start * ${lastDimLength};
int32_t ${nodeName}_elem_end = ${nodeName}_end * ${lastDimLength};
int32_t ${nodeName}_elem_count = ${nodeName}_elem_end - ${nodeName}_elem_start;

const float${grad_in_type.referenced_type.type_width}_t* ${nodeName}_grad_in_ptr = ${grad_in} + ${nodeName}_elem_start;
const float${data_in_type.referenced_type.type_width}_t* ${nodeName}_data_in_ptr = ${data_in} + ${nodeName}_elem_start;
float${grad_out_type.referenced_type.type_width}_t* ${nodeName}_grad_out_ptr = ${grad_out} + ${nodeName}_elem_start;

if (${nodeName}_elem_count > 0) {
  LayernormGrad_fp${grad_in_type.referenced_type.type_width}_fp${grad_out_type.referenced_type.type_width}(
      ${nodeName}_grad_in_ptr,     // Upstream gradient (dy)
      ${nodeName}_data_in_ptr,     // Original input (x)
      ${nodeName}_grad_out_ptr,    // Output gradient (dx)
      ${weight},                   // Input Scale parameter
      ${bias},                     // Input Bias parameter
      ${epsilon},                  // Epsilon for numerical stability
      ${nodeName}_elem_count,      // Number of elements to process
      ${lastDimLength}             // Size of the feature dimension
  );
}
""")