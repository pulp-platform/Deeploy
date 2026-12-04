# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate


class _DequantTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)


reference_template = _DequantTemplate("""
// Dequantization (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE

    for (uint32_t i=0; i<${size}; i++) {
        int32_t quantized = (int32_t)${data_in}[i];
        float32_t shifted_val = quantized - ${zero_point};
        float32_t dequantized = shifted_val * ${scale};

        ${data_out}[i] = (${data_out_type.referenced_type.type_name})dequantized;
    }

END_SINGLE_CORE
""")
