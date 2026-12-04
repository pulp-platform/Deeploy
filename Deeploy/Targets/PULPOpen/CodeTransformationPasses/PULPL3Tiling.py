# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, _no_verbosity
from Deeploy.TilingExtension.AsyncDma import AsyncDma
from Deeploy.TilingExtension.CodeTransformationPasses.DoubleBufferingTilingCodeGeneration import \
    DoubleBufferingTilingCodeGeneration, ProfilingDoubleBufferingTilingMixIn
from Deeploy.TilingExtension.CodeTransformationPasses.SingleBufferingTilingCodeGeneration import \
    ProfilingSingleBufferingTilingMixIn, SingleBufferingTilingCodeGeneration


class PULPL3TilingGenerationSB(SingleBufferingTilingCodeGeneration):
    pass


class ProfilingPULPL3TilingGenerationSB(SingleBufferingTilingCodeGeneration, ProfilingSingleBufferingTilingMixIn):
    pass


class PULPL3TilingGenerationDB(DoubleBufferingTilingCodeGeneration):
    pass


class ProfilingPULPL3TilingGenerationDB(DoubleBufferingTilingCodeGeneration, ProfilingDoubleBufferingTilingMixIn):
    pass


class PULPL3Tiling(CodeTransformationPass):

    def __init__(self, external_memory: str, local_memory: str, dma: AsyncDma):
        self.sb = PULPL3TilingGenerationSB(external_memory, local_memory, dma)
        self.db = PULPL3TilingGenerationDB(external_memory, local_memory, dma)
        self.profiling_sb = ProfilingPULPL3TilingGenerationSB(external_memory, local_memory, dma)
        self.profiling_db = ProfilingPULPL3TilingGenerationDB(external_memory, local_memory, dma)

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:

        if verbose.tiling_profiling:
            ctxt, execution_block = self.profiling_sb.apply(ctxt, execution_block, name)
            ctxt, execution_block = self.profiling_db.apply(ctxt, execution_block, name)
        else:
            ctxt, execution_block = self.sb.apply(ctxt, execution_block, name)
            ctxt, execution_block = self.db.apply(ctxt, execution_block, name)

        return ctxt, execution_block
