# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.tiling.async_dma import AsyncDma, BlockingDmaFromAsyncDmaAdapter, DirectionWaitingStrategy, DmaDirection, \
    DmaFuture, PerTensorWaitingStrategy
from deeploy.tiling.code_transformation_passes.double_buffering_tiling_code_generation import \
    DoubleBufferingTilingCodeGeneration, ProfilingDoubleBufferingTilingMixIn
from deeploy.tiling.code_transformation_passes.single_buffering_tiling_code_generation import \
    ProfilingSingleBufferingTilingMixIn, SingleBufferingTilingCodeGeneration
from deeploy.tiling.code_transformation_passes.tiling_variable_replacement import TilingVariableReplacement, \
    TilingVariableReplacementUpdate
from deeploy.tiling.memory_constraints import MemoryConstraint, NodeMemoryConstraint, PatternMemoryConstraints, \
    TensorMemoryConstraint
from deeploy.tiling.memory_scheduler import MemoryBlock
from deeploy.tiling.tile_constraint import TileConstraint
from deeploy.tiling.tiler_extension import MemoryMap, Tiler, TilerDeployerWrapper, TilingSolution, \
    tiling_ready_node_bindings
from deeploy.tiling.tiler_model import PerformanceHint, TilerModel
from deeploy.tiling.tiling_codegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme, calculate_flat_offset_in_bytes, permute_hyper_rectangle
from deeploy.tiling.untiled_tile_constraint import UntiledTileConstraint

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
