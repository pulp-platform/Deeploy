# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// Division (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE Div_fp${A_type.referenced_type.type_width}_fp${B_type.referenced_type.type_width}_fp${C_type.referenced_type.type_width}(${A}, ${B}, ${C}, ${size});
""")
