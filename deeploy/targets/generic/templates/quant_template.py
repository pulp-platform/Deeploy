# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate


class _QuantTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)


reference_template = _QuantTemplate("""
// Quantization (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE

    for (uint32_t i=0; i<${size}; i++) {
        // quantization formula
        float32_t input_val = ${data_in}[i];
        float32_t scaled_val = input_val * ${scale};  // Multiply instead of divide
        float32_t shifted_val = scaled_val + ${zero_point};

        // Round to nearest integer
        int32_t quantized = (int32_t)(shifted_val + 0.5f * (shifted_val >= 0 ? 1 : -1));

        // Clamp the value
        if (quantized < ${min_val}) quantized = ${min_val};
        if (quantized > ${max_val}) quantized = ${max_val};

        // Assign directly with explicit cast
        ${data_out}[i] = (${data_out_type.referenced_type.type_name})quantized;

    }
END_SINGLE_CORE
""")
