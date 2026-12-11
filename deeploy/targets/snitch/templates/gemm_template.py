# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class SnitchGemmTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        if isinstance(op_repr['alpha'], float):
            assert op_repr['alpha'].is_integer(), f"Parameter alpha is not an integer: {op_repr['alpha']}"
            op_repr['alpha'] = int(np.asarray(op_repr['alpha']).item())
        if isinstance(op_repr['beta'], float):
            assert op_repr['beta'].is_integer(), f"Parameter beta is not an integer: {op_repr['beta']}"
            op_repr['beta'] = int(np.asarray(op_repr['beta']).item())

        if op_repr['transB']:
            op_repr['kernelName'] = "Gemm_s8_transB_row_parallel"
        else:
            op_repr['kernelName'] = "Gemm_s8_row_parallel"

        return ctxt, op_repr, []


snitch_gemm_template_str = r"""
${kernelName}(${A}, ${B}, ${C}, ${data_out}, ${M}, ${N}, ${O}, ${alpha}, ${beta});
"""

snitch_gemm_template = SnitchGemmTemplate(snitch_gemm_template_str)
