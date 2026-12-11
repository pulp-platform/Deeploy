# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// RQIntegerDiv (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE RQDiv_s${A_type.referenced_type.type_width}_s${C_type.referenced_type.type_width}(${A}, ${B}, ${sizeA}, ${sizeB}, ${nomStep}, ${denomStep}, ${C}, ${Delta}, ${eps}, ${eta}, *${requant_mul}, *${requant_add}, *${requant_div});
""")
