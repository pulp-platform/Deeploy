# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// FloatLayernorm (Name: ${nodeName}, Op: ${nodeOp})

SINGLE_CORE Layernorm_fp${data_in_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}(${data_in}, ${data_out}, ${weight}, ${bias}, ${epsilon}, ${size}, ${lastDimLength});
""")