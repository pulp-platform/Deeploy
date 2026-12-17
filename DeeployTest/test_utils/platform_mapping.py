# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import ModuleType

import onnx_graphsurgeon as gs
import platforms

from deeploy import DeploymentPlatform, NetworkDeployer, NetworkOptimizationPass, TopologyOptimizer
from deeploy.data_types import Pointer
from deeploy.memory_hierarchy import MemoryHierarchy, MemoryLevel, MemoryPlatform, MemoryPlatformWrapper


@dataclass(frozen = True)
class HarnessPlatform:
    """How the test harness deploys a network on one platform.

    Parameters
    ----------
    names : tuple[str, ...]
        Names the platform goes by on the command line.
    platform_types : tuple[type, ...]
        Platform classes, including memory-aware ones, that belong to
        this platform.
    make_platform : Callable[[], DeploymentPlatform]
        Builds a default platform instance.
    make_deployer : Callable[..., NetworkDeployer]
        Builds the deployer for a platform instance.
    default_optimizer : TopologyOptimizer
        Lowering optimizer used when the caller gives none.
    default_channels_first : bool
        Data layout used when the caller gives none.
    sign_prop : bool
        Whether the deployer propagates signedness, so that the
        inputs' offsets are passed on to it.
    runner_simulator : str
        Simulator ``deeploy_runner.py`` uses when ``-s`` is not given.
    wrap_memory : Callable[..., MemoryPlatformWrapper]
        Makes a platform instance memory-aware.
    emulate_cmsis_requant : bool
        Whether the golden outputs follow CMSIS requantization, which
        the platform then emulates.
    make_mock_platform : Callable[[], DeploymentPlatform] or None
        Builds the platform of the memory-level test's mock deployer.
        Only platforms with one run the state and memory-level tests.
    set_cores : Callable[[DeploymentPlatform, int], None] or None
        Sets the number of cores the network runs on.
    supports_profiling : bool
        Whether untiled networks can be profiled.
    network_core_args : bool
        Whether ``RunNetwork`` and ``InitNetwork`` take the core id and
        the number of threads.
    file_scope_buffers : bool
        Whether ``Network.c`` declares the intermediate buffers at file
        scope, where all cores share them, rather than in
        ``RunNetwork``.
    add_tiling_args : Callable[[argparse.ArgumentParser], None] or None
        Adds the platform's options to the tiled generator.
    extra_memory_levels : Callable[..., list[MemoryLevel]] or None
        Returns the memory levels the platform's options add to the
        tiled generator's memory hierarchy.
    prepare_tiling : Callable[..., list] or None
        Applies the platform's options to the tiled deployer, given its
        memory hierarchy, and returns the memory-level annotation
        passes they add.
    generator : ModuleType or None
        Generates the network instead of ``generateNetwork`` or
        ``testMVP``, through the same ``parse_args`` and ``main``.
    build_targets : tuple[str, ...]
        CMake targets to build besides the test binary.
    host_verbose_flag : str or None
        Flag that makes the host binary verbose in verbose runs.
    runner_untiled : bool
        Whether ``deeploy_runner.py`` runs networks untiled.
    runner_tiled : bool
        Whether ``deeploy_runner.py`` runs networks tiled. A platform
        that only runs tiled does so without ``--tiled``.
    add_runner_args : Callable[[argparse.ArgumentParser], None] or None
        Adds the platform's options to ``deeploy_runner.py``.
    runner_cmake_args : Callable[[argparse.Namespace], list[str]] or None
        Returns the CMake arguments the runner's options set.
    runner_gen_args : Callable[[argparse.Namespace], list[str]] or None
        Returns the generator arguments the runner's options set.
    """
    names: tuple[str, ...]
    platform_types: tuple[type, ...]
    make_platform: Callable[[], DeploymentPlatform]
    make_deployer: Callable[..., NetworkDeployer]
    default_optimizer: TopologyOptimizer
    default_channels_first: bool
    sign_prop: bool
    runner_simulator: str
    wrap_memory: Callable[..., MemoryPlatformWrapper] = MemoryPlatformWrapper
    emulate_cmsis_requant: bool = True
    make_mock_platform: Callable[[], DeploymentPlatform] | None = None
    set_cores: Callable[[DeploymentPlatform, int], None] | None = None
    supports_profiling: bool = False
    network_core_args: bool = True
    file_scope_buffers: bool = False
    add_tiling_args: Callable[[argparse.ArgumentParser], None] | None = None
    extra_memory_levels: Callable[[argparse.Namespace], list[MemoryLevel]] | None = None
    prepare_tiling: Callable[[NetworkDeployer, MemoryHierarchy, argparse.Namespace],
                             list[NetworkOptimizationPass]] | None = None
    generator: ModuleType | None = None
    build_targets: tuple[str, ...] = ()
    host_verbose_flag: str | None = None
    runner_untiled: bool = True
    runner_tiled: bool = False
    add_runner_args: Callable[[argparse.ArgumentParser], None] | None = None
    runner_cmake_args: Callable[[argparse.Namespace], list[str]] | None = None
    runner_gen_args: Callable[[argparse.Namespace], list[str]] | None = None


def _harness_platforms(package: ModuleType) -> tuple[HarnessPlatform, ...]:
    return importlib.import_module(f"{package.__name__}.harness").PLATFORMS


def _available_harness_platforms() -> Iterator[HarnessPlatform]:
    for package in platforms.PACKAGES:
        try:
            yield from _harness_platforms(package)
        except ModuleNotFoundError:
            continue


def get_harness_platform(name: str) -> HarnessPlatform:
    """Return the platform called ``name`` on the command line."""
    for entry in _harness_platforms(platforms.package_for(name)):
        if name in entry.names:
            return entry
    raise RuntimeError(f"Deployment platform {name} is not implemented")


def find_harness_platform(platform: DeploymentPlatform) -> HarnessPlatform | None:
    """Return the platform ``platform`` is an instance of, or None.

    Platforms whose dependencies are not installed are skipped.
    """
    for entry in _available_harness_platforms():
        if isinstance(platform, entry.platform_types):
            return entry
    return None


def internal_test_platforms() -> list[str]:
    """Return the platforms the state and memory-level tests run on."""
    return [entry.names[0] for entry in _available_harness_platforms() if entry.make_mock_platform is not None]


def default_scheduler(graph: gs.Graph):
    return graph.nodes


def map_platform(platform_name: str) -> tuple[DeploymentPlatform, bool]:
    entry = get_harness_platform(platform_name)
    return entry.make_platform(), entry.sign_prop


def setup_memory_platform(platform: DeploymentPlatform, memory_hierarchy: MemoryHierarchy,
                          default_target_memory_level: MemoryLevel) -> MemoryPlatform | MemoryPlatformWrapper:
    entry = find_harness_platform(platform)
    wrap_memory = MemoryPlatformWrapper if entry is None else entry.wrap_memory
    return wrap_memory(platform, memory_hierarchy, default_target_memory_level)


def map_deployer(platform: DeploymentPlatform,
                 graph: gs.Graph,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer | None = None,
                 scheduler: Callable | None = None,
                 name: str | None = None,
                 default_channels_first: bool | None = None,
                 deeploy_state_dir: str | None = None,
                 input_offsets: dict[str, int] | None = None) -> NetworkDeployer:

    entry = find_harness_platform(platform)
    if entry is None:
        raise RuntimeError(f"Deployer for platform {platform} is not implemented")

    if lowering_optimizer is None:
        lowering_optimizer = entry.default_optimizer

    if default_channels_first is None:
        default_channels_first = entry.default_channels_first

    return entry.make_deployer(graph,
                               platform,
                               input_types,
                               lowering_optimizer,
                               default_scheduler if scheduler is None else scheduler,
                               name = "DeeployNetwork" if name is None else name,
                               default_channels_first = default_channels_first,
                               deeploy_state_dir = "deeployStates" if deeploy_state_dir is None else deeploy_state_dir,
                               input_offsets = input_offsets if entry.sign_prop else None)
