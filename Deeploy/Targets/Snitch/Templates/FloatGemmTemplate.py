# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, List, Tuple

from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation


class SnitchFloatGemmTemplate(NodeTemplate):

    def alignToContext(self, ctxt: NetworkContext,
                       operatorRepresentation: OperatorRepresentation) -> Tuple[NetworkContext, Dict, List[str]]:
        if operatorRepresentation['alpha'] != 1 or operatorRepresentation['beta'] not in (0, 1):
            raise ValueError(f"Float GEMM {operatorRepresentation['nodeName']} supports only alpha = 1 and beta = 0 "
                             f"or 1, got alpha = {operatorRepresentation['alpha']}, "
                             f"beta = {operatorRepresentation['beta']}")
        return ctxt, operatorRepresentation, []


referenceTemplate = SnitchFloatGemmTemplate("""
uint32_t compute_num = snrt_cluster_compute_core_num();

% if transB:
gemm_fp32_transB_opt(${M} / compute_num, ${O}, ${N}, ${A}, ${N} * compute_num, ${B}, ${N}, ${C}, ${O} * compute_num, ${data_out}, ${int(beta != 0)}, 1 );
% else:
gemm_fp32_opt(${M} / compute_num, ${O}, ${N}, ${A}, ${N} * compute_num, ${B}, ${O}, ${C}, ${O} * compute_num, ${data_out}, ${int(beta != 0)}, 1 );
%endif
""")
