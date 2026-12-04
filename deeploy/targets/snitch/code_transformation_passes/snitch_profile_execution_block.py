# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from deeploy.deeploy_types import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    NodeTemplate, _no_verbosity

_dump_cycle_cnt_template = NodeTemplate("""
        snrt_cluster_hw_barrier();
        if (snrt_is_dm_core()) {
            #if !defined(BANSHEE_SIMULATION) && !defined(GVSOC_SIMULATION)
                DUMP(getCycles());
            #else
                printf("${position} of ${nodeName} block at cycle %d \\n", getCycles());
            #endif
        }
""")


class SnitchProfileExecutionBlockPass(CodeTransformationPass):

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        execution_block.add_left(_dump_cycle_cnt_template, {"position": "Start", "nodeName": name})
        execution_block.add_right(_dump_cycle_cnt_template, {"position": "End", "nodeName": name})
        return ctxt, execution_block
