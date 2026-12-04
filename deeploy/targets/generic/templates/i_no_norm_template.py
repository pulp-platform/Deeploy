# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate


class _iNoNormTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)


reference_template = _iNoNormTemplate("""
// iNoNorm (Name: ${nodeName}, Op: ${nodeOp})
SnitchiNoNorm_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}(${data_in}, ${data_out}, ${weights}, ${bias}, ${size}, ${mul}, ${log2D});
""")
