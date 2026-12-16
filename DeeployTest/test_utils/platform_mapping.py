# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import importlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import ModuleType

import onnx_graphsurgeon as gs
import platforms

from deeploy import DeploymentPlatform, NetworkDeployer, TopologyOptimizer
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
    wrap_memory : Callable[..., MemoryPlatformWrapper]
        Makes a platform instance memory-aware.
    emulate_cmsis_requant : bool
        Whether the golden outputs follow CMSIS requantization, which
        the platform then emulates.
    make_mock_platform : Callable[[], DeploymentPlatform] or None
        Builds the platform of the memory-level test's mock deployer.
        Only platforms with one run the state and memory-level tests.
    """
    names: tuple[str, ...]
    platform_types: tuple[type, ...]
    make_platform: Callable[[], DeploymentPlatform]
    make_deployer: Callable[..., NetworkDeployer]
    default_optimizer: TopologyOptimizer
    default_channels_first: bool
    sign_prop: bool
    wrap_memory: Callable[..., MemoryPlatformWrapper] = MemoryPlatformWrapper
    emulate_cmsis_requant: bool = True
    make_mock_platform: Callable[[], DeploymentPlatform] | None = None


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
