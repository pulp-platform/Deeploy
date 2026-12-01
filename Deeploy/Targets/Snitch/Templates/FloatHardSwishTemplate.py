# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation


class FloatHardSwishTemplate(NodeTemplate):

    def __init__(self, templateStr):
        super().__init__(templateStr)

    def alignToContext(self, ctxt: NetworkContext,
                       operatorRepresentation: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(operatorRepresentation["data_in"])
        operatorRepresentation["size"] = int(np.prod(data_in.shape))

        return ctxt, operatorRepresentation, []


FloatHardSwishTemplateStr = r"""
HardSwish_fp32(${data_in}, ${data_out}, ${size});
"""

referenceTemplate = FloatHardSwishTemplate(FloatHardSwishTemplateStr)
