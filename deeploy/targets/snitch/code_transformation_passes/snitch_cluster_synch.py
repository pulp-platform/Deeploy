# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NO_VERBOSITY, CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, NodeTemplate

_synch_template = NodeTemplate("""
        snrt_cluster_hw_barrier();
""")


class SnitchSynchCoresPass(CodeTransformationPass):

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = NO_VERBOSITY) -> tuple[NetworkContext, ExecutionBlock]:
        execution_block.add_left(_synch_template, {})
        execution_block.add_right(_synch_template, {})
        return ctxt, execution_block
