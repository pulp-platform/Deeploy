# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.reference.templates import ReshapeTemplate


class _ReshapeTemplate(ReshapeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)


reference_template = _ReshapeTemplate("""
// Reshape (Name: ${nodeName}, Op: ${nodeOp})
${data_out} = ${data_in};
""")
