# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class SnitchFloatGemmTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        if op_repr['alpha'] != 1 or op_repr['beta'] not in (0, 1):
            raise ValueError(f"Float GEMM {op_repr['nodeName']} supports only alpha = 1 and beta = 0 "
                             f"or 1, got alpha = {op_repr['alpha']}, "
                             f"beta = {op_repr['beta']}")
        return ctxt, op_repr, []


reference_template = SnitchFloatGemmTemplate("""
uint32_t compute_num = snrt_cluster_compute_core_num();

% if transB:
gemm_fp32_transB_opt(${M} / compute_num, ${O}, ${N}, ${A}, ${N} * compute_num, ${B}, ${N}, ${C}, ${O} * compute_num, ${data_out}, ${int(beta != 0)}, 1 );
% else:
gemm_fp32_opt(${M} / compute_num, ${O}, ${N}, ${A}, ${N} * compute_num, ${B}, ${O}, ${C}, ${O} * compute_num, ${data_out}, ${int(beta != 0)}, 1 );
%endif
""")
