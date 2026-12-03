# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class FloatRMSNormTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr["data_in"])
        input_shape = list(data_in.shape)

        op_repr["inputSize"] = int(np.prod(input_shape))
        op_repr["lastDimLength"] = op_repr["NormalizedAxesSize"]

        return ctxt, op_repr, []


float_rms_norm_template_str = r"""
RMSNorm_fp32(${data_in}, ${weight}, ${data_out}, ${inputSize}, ${lastDimLength}, ${eps});
"""

reference_template = FloatRMSNormTemplate(float_rms_norm_template_str)

# SSR + FREP variant: sum-of-squares reduction streams via SSR + FREP register
# accumulate (no DM2 write stream); scale/output stays a normal-store loop.
# Requires operands in TCDM/L1 (tiled flow).
float_rms_norm_ssr_template_str = r"""
RMSNorm_fp32_ssr_frep(${data_in}, ${weight}, ${data_out}, ${inputSize}, ${lastDimLength}, ${eps});
"""

ssr_frep_template = FloatRMSNormTemplate(float_rms_norm_ssr_template_str)
