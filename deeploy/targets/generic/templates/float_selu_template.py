# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
from deeploy.targets.generic.templates.float_unary_template import _FloatUnaryTemplate

reference_template = _FloatUnaryTemplate("""
// SELU (Name: ${nodeName}, Op: ${nodeOp})
Selu_fp${type_width}_fp${type_width}(${data_in}, ${data_out}, ${size}, ${alpha}, ${gamma});
""")
