# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""
// Integer Division (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE Div_s${A_type.referenced_type.type_width}_s${B_type.referenced_type.type_width}(${A}, ${B}, ${sizeA}, ${sizeB}, ${nomStep}, ${denomStep}, ${C}, ${Delta}, ${eps}, ${eta});
""")
