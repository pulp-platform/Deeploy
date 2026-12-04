# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from Deeploy.DeeployTypes import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    NodeTemplate, _no_verbosity
from Deeploy.TilingExtension.AsyncDma import AsyncDma
from Deeploy.TilingExtension.CodeTransformationPasses.DoubleBufferingTilingCodeGeneration import \
    DoubleBufferingTilingCodeGeneration, ProfilingDoubleBufferingTilingMixIn
from Deeploy.TilingExtension.CodeTransformationPasses.SingleBufferingTilingCodeGeneration import \
    ProfilingSingleBufferingTilingMixIn, SingleBufferingTilingCodeGeneration


class SnitchClusterTilingSB(SingleBufferingTilingCodeGeneration):
    pass


class SnitchClusterTilingDB(DoubleBufferingTilingCodeGeneration):
    pass


class ProfilingSnitchClusterTilingSB(SingleBufferingTilingCodeGeneration, ProfilingSingleBufferingTilingMixIn):
    _print_cycle_difference = NodeTemplate(r"""
    printf("%s%u][Core %d] %s%u%s", ${prefixStr}, ${profileIdxVar}, snrt_global_core_idx(), "${flavorStr}", \
    ${measurementsEnd}[${profileIdxVar}] - ${measurementsStart}[${profileIdxVar}], ${suffixStr});
    """)


class ProfilingSnitchClusterTilingDB(DoubleBufferingTilingCodeGeneration, ProfilingDoubleBufferingTilingMixIn):
    _print_cycle_difference = NodeTemplate(r"""
    printf("%s%u][Core %d] %s%u%s", ${prefixStr}, ${profileIdxVar}, snrt_global_core_idx(), "${flavorStr}", \
    ${measurementsEnd}[${profileIdxVar}] - ${measurementsStart}[${profileIdxVar}], ${suffixStr});
    """)


class SnitchClusterTiling(CodeTransformationPass):

    def __init__(self, external_memory: str, local_memory: str, dma: AsyncDma):
        self.sb = SnitchClusterTilingSB(external_memory, local_memory, dma)
        self.profiling_sb = ProfilingSnitchClusterTilingSB(external_memory, local_memory, dma)

        self.db = SnitchClusterTilingDB(external_memory, local_memory, dma)
        self.profiling_db = ProfilingSnitchClusterTilingDB(external_memory, local_memory, dma)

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
