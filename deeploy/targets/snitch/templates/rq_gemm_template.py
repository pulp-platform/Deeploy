# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class SnitchRqGemmTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        if isinstance(op_repr['alpha'], float):
            assert op_repr['alpha'].is_integer()
            op_repr['alpha'] = int(np.asarray(op_repr['alpha']).item())
        if isinstance(op_repr['beta'], float):
            assert op_repr['beta'].is_integer()
            op_repr['beta'] = int(np.asarray(op_repr['beta']).item())

        #LMACAN: WARNING: Assumes rounding is expected
        add = ctxt.lookup(op_repr['add'])
        add.values += 2**(op_repr['log2D'] - 1)

        if op_repr['transB']:
            op_repr['kernelName'] = 'RQGemm_s8_transB_row_parallel_unrolled'
        else:
            op_repr['kernelName'] = 'RQGemm_s8_row_parallel_unrolled'

        return ctxt, op_repr, []


snitch_rq_gemm_template_str = r"""
${kernelName}(${A}, ${B}, ${C}, ${data_out}, ${M}, ${N}, ${O}, ${alpha}, ${beta}, ${mul}, ${add}, ${log2D});
"""

snitch_rq_gemm_template = SnitchRqGemmTemplate(snitch_rq_gemm_template_str)
