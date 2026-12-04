# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

# Multi-core Softmax: all compute cores enter, kernel parallelizes across batch dimension.
# Framework adds snrt_is_compute_core() guard and barriers via SnitchCoreFilterPass/SnitchSynchCoresPass.
float_softmax_template_str = r"""
Softmax_fp32(${data_in}, ${data_out}, ${size}, ${lastDimLength});
"""

float_softmax_template = NodeTemplate(float_softmax_template_str)
