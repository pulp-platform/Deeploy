# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.common.code_transformation_passes.cycle_measurement import ProfilingCodeGeneration
from deeploy.deeploy_types import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    _no_verbosity


class PULPProfileUntiled(CodeTransformationPass):

    def __init__(self):
        self.profile_untiled = ProfilingCodeGeneration()

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:

        if verbose.untiled_profiling:
            ctxt, execution_block = self.profile_untiled.apply(ctxt, execution_block, name)

        return ctxt, execution_block
