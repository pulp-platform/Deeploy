# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class FloatHardSwishTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr["data_in"])
        op_repr["size"] = int(np.prod(data_in.shape))

        return ctxt, op_repr, []


float_hard_swish_template_str = r"""
HardSwish_fp32(${data_in}, ${data_out}, ${size});
"""

reference_template = FloatHardSwishTemplate(float_hard_swish_template_str)
