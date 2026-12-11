# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NO_VERBOSITY, CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, NodeTemplate

_synch_template = NodeTemplate("""
        pi_cl_team_barrier();
        """)


class PULPSynchCoresPass(CodeTransformationPass):

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = NO_VERBOSITY) -> tuple[NetworkContext, ExecutionBlock]:
        execution_block.add_right(_synch_template, {})
        return ctxt, execution_block
