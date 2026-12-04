# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _FloatUnaryTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        op_repr['size'] = int(np.prod(data_in.shape))
        op_repr['type_width'] = data_in._type.referenced_type.type_width
        return ctxt, op_repr, []
