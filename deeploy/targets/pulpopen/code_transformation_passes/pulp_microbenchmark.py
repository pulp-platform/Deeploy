# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from deeploy.deeploy_types import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    NodeTemplate, _no_verbosity


class PULPMicrobenchmark(CodeTransformationPass):

    _pre_template = NodeTemplate("""
    perf_stats_t ${op}_perf_start, ${op}_perf_end, ${op}_perf_total;
    if (pi_core_id() == 0) {
        perf_bench_init();
        perf_bench_start();
        perf_bench_read(&${op}_perf_start);
    }
    """)

    _post_template = NodeTemplate("""
    if (pi_core_id() == 0) {
        perf_bench_stop();
        perf_bench_read(&${op}_perf_end);
        perf_bench_diff(&${op}_perf_total, &${op}_perf_end, &${op}_perf_start);
        perf_bench_print("${op}", &${op}_perf_total);
    }
    """)

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:

        if not verbose.microbenchmark_profiling:
            return ctxt, execution_block

        execution_block.add_left(self._pre_template, {"op": name})
        execution_block.add_right(self._post_template, {"op": name})
        return ctxt, execution_block
