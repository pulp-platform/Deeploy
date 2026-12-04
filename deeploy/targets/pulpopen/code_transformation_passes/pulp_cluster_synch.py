# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from deeploy.deeploy_types import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    NodeTemplate, _no_verbosity

_synch_template = NodeTemplate("""
        pi_cl_team_barrier();
        """)


class PULPSynchCoresPass(CodeTransformationPass):

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        execution_block.add_right(_synch_template, {})
        return ctxt, execution_block
