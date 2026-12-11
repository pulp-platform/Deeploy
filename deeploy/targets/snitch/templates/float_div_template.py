# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate(r"""
Div_fp32(${A}, ${B}, ${C}, ${size}, ${1 if is_scalar else 0});
""")
