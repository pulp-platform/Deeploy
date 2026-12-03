# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// Softmax (Name: ${nodeName}, Op: ${nodeOp})
PULP_Softmax_fp${data_in_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}(
    ${data_in},
    ${data_out},
    ${size},
    ${lastDimLength}
);
""")

reference_gradient_template = NodeTemplate("""
// Softmax Gradient (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE SoftmaxGrad_fp32_fp32_fp32(${upstream_grad}, ${softmax_output}, ${softmax_grad}, ${size}, ${lastDimLength});
""")