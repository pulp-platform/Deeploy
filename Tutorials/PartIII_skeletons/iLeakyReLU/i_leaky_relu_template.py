# ----------------------------------------------------------------------
# File: i_leaky_relu_template.py  (SoCDAML Part III - Step 4 skeleton)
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


# TODO(student): fill in the Mako template body so it emits a single
# call to your C kernel:
#
#     PULPiLeakyReLU_i8_i8(<data_in>, <data_out>, <size>, <mul>, <shift>);
#
# All five `${...}` substitutions correspond to keys you populated in
# the parser (or that Deeploy fills automatically for tensor names).
reference_template = _iLeakyReLUTemplate("""
// iLeakyReLU (Name: ${nodeName}, Op: ${nodeOp})
// TODO(student): emit the kernel call here.
""")
