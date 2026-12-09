# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.tiling.async_dma import AsyncDma, BlockingDmaFromAsyncDmaAdapter, DirectionWaitingStrategy, DmaDirection, \
    DmaFuture, PerTensorWaitingStrategy
from deeploy.tiling.codegen.double_buffering import DoubleBufferingTilingCodeGeneration, \
    ProfilingDoubleBufferingTilingMixIn
from deeploy.tiling.codegen.single_buffering import ProfilingSingleBufferingTilingMixIn, \
    SingleBufferingTilingCodeGeneration
from deeploy.tiling.codegen.variable_replacement import TilingVariableReplacement, TilingVariableReplacementUpdate
from deeploy.tiling.constraints.base import TileConstraint
from deeploy.tiling.constraints.memory import MemoryConstraint, NodeMemoryConstraint, PatternMemoryConstraints, \
    TensorMemoryConstraint
from deeploy.tiling.constraints.untiled import UntiledTileConstraint
from deeploy.tiling.memory_scheduler import MemoryBlock
from deeploy.tiling.schedule import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, VariableReplacementScheme, \
    calculate_flat_offset_in_bytes, permute_hyper_rectangle
from deeploy.tiling.tiler import MemoryMap, Tiler, TilerDeployerWrapper, TilingSolution, tiling_ready_node_bindings
from deeploy.tiling.tiler_model import PerformanceHint, TilerModel

__all__ = [
    "AbsoluteHyperRectangle",
    "AsyncDma",
    "BlockingDmaFromAsyncDmaAdapter",
    "DirectionWaitingStrategy",
    "DmaDirection",
    "DmaFuture",
    "DoubleBufferingTilingCodeGeneration",
    "HyperRectangle",
    "MemoryBlock",
    "MemoryConstraint",
    "MemoryMap",
    "NodeMemoryConstraint",
    "PatternMemoryConstraints",
    "PerTensorWaitingStrategy",
    "PerformanceHint",
    "ProfilingDoubleBufferingTilingMixIn",
    "ProfilingSingleBufferingTilingMixIn",
    "SingleBufferingTilingCodeGeneration",
    "TensorMemoryConstraint",
    "TileConstraint",
    "Tiler",
    "TilerDeployerWrapper",
    "TilerModel",
    "TilingSchedule",
    "TilingSolution",
    "TilingVariableReplacement",
    "TilingVariableReplacementUpdate",
    "UntiledTileConstraint",
    "VariableReplacementScheme",
    "calculate_flat_offset_in_bytes",
    "permute_hyper_rectangle",
    "tiling_ready_node_bindings",
]
