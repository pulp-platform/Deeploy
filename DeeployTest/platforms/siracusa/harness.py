# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Siracusa, also with Neureka."""

import argparse
import copy

from test_utils.platform_mapping import HarnessPlatform

from deeploy import NetworkDeployer, NetworkOptimizationPass
from deeploy.engines import EngineColoringDeployerWrapper
from deeploy.memory_hierarchy import MemoryHierarchy, MemoryLevel
from deeploy.targets.neureka.deployer import NeurekaDeployer
from deeploy.targets.neureka.optimization_passes.memory_level_annotation_passes import AnnotateNeurekaWeightMemoryLevel
from deeploy.targets.neureka.platform import NeurekaPlatform, neureka_optimizer
from deeploy.targets.pulpopen.deployer import PULPDeployer
from deeploy.targets.pulpopen.platform import MemoryPULPPlatform, MemoryPULPPlatformWrapper, PULPClusterEngine, \
    PULPPlatform, pulp_mapping, pulp_optimizer


def _make_mock_platform() -> PULPPlatform:
    return PULPPlatform(engines = [PULPClusterEngine("MockPulpCluster", mapping = copy.copy(pulp_mapping))])


def _set_cores(platform: PULPPlatform, cores: int) -> None:
    for engine in platform.engines:
        if isinstance(engine, PULPClusterEngine):
            engine.n_cores = cores


def _add_runner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--cores', type = int, default = 8, help = 'Number of cores\n')


_WEIGHT_MEMORY = "WeightMemory_SRAM"


def _make_neureka_deployer(*args, **kwargs) -> EngineColoringDeployerWrapper:
    return EngineColoringDeployerWrapper(NeurekaDeployer(*args, **kwargs))


def _add_neureka_tiling_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--neureka-wmem',
                        dest = "neureka_wmem",
                        action = "store_true",
                        default = False,
                        help = 'Adds weight memory and neureka engine color\n')
    parser.add_argument('--enableStrides',
                        dest = "enable_strides",
                        action = "store_true",
                        default = False,
                        help = 'Adds EXPERIMENTAL support for strided convolutions on N-EUREKA\n')


def _neureka_memory_levels(args: argparse.Namespace) -> list[MemoryLevel]:
    if not args.neureka_wmem:
        return []
    return [MemoryLevel(name = _WEIGHT_MEMORY, neighbour_names = [], size = 4 * 1024 * 1024)]


def _prepare_neureka_tiling(deployer: NetworkDeployer, memory_hierarchy: MemoryHierarchy,
                            args: argparse.Namespace) -> list[NetworkOptimizationPass]:
    if args.enable_strides:
        deployer.platform.engines[0].enable_strides = True
    if not args.neureka_wmem:
        return []
    return [
        AnnotateNeurekaWeightMemoryLevel(neureka_engine_name = deployer.platform.engines[0].name,
                                         weight_memory_level = memory_hierarchy.memory_levels[_WEIGHT_MEMORY])
    ]


def _add_neureka_runner_args(parser: argparse.ArgumentParser) -> None:
    _add_runner_args(parser)
    parser.add_argument('--neureka-wmem', action = 'store_true', help = 'Enable Neureka weight memory\n')


def _neureka_runner_gen_args(args: argparse.Namespace) -> list[str]:
    return ["--neureka-wmem"] if args.neureka_wmem else []


# Neureka first: a NeurekaPlatform is also a PULPPlatform.
PLATFORMS = (
    HarnessPlatform(names = ("Siracusa_w_neureka",),
                    platform_types = (NeurekaPlatform,),
                    make_platform = NeurekaPlatform,
                    make_deployer = _make_neureka_deployer,
                    default_optimizer = neureka_optimizer,
                    default_channels_first = False,
                    sign_prop = False,
                    runner_simulator = "gvsoc",
                    wrap_memory = MemoryPULPPlatformWrapper,
                    set_cores = _set_cores,
                    supports_profiling = True,
                    network_core_args = False,
                    add_tiling_args = _add_neureka_tiling_args,
                    extra_memory_levels = _neureka_memory_levels,
                    prepare_tiling = _prepare_neureka_tiling,
                    runner_untiled = False,
                    runner_tiled = True,
                    add_runner_args = _add_neureka_runner_args,
                    runner_gen_args = _neureka_runner_gen_args),
    HarnessPlatform(names = ("Siracusa", "PULPOpen"),
                    platform_types = (PULPPlatform, MemoryPULPPlatform, MemoryPULPPlatformWrapper),
                    make_platform = PULPPlatform,
                    make_deployer = PULPDeployer,
                    default_optimizer = pulp_optimizer,
                    default_channels_first = False,
                    sign_prop = False,
                    runner_simulator = "gvsoc",
                    wrap_memory = MemoryPULPPlatformWrapper,
                    make_mock_platform = _make_mock_platform,
                    set_cores = _set_cores,
                    supports_profiling = True,
                    network_core_args = False,
                    runner_tiled = True,
                    add_runner_args = _add_runner_args),
)
