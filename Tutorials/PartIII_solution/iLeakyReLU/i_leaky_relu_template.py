# ----------------------------------------------------------------------
# File: i_leaky_relu_template.py
#
# SoCDAML Part III - TA reference solution.
# Mako template that emits the call to the PULP iLeakyReLU C kernel.
#
# Drop this file into:
#   deeploy/targets/pulpopen/templates/i_leaky_relu_template.py
# ----------------------------------------------------------------------
# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate


class _iLeakyReLUTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)


reference_template = _iLeakyReLUTemplate("""
// iLeakyReLU (Name: ${nodeName}, Op: ${nodeOp})
PULPiLeakyReLU_i8_i8(${data_in}, ${data_out}, ${size}, ${mul}, ${shift});
""")
