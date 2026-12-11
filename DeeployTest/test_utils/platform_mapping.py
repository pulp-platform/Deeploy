# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass

import onnx_graphsurgeon as gs

from deeploy import DeploymentPlatform, NetworkDeployer, TopologyOptimizer
from deeploy.data_types import Pointer
from deeploy.memory_hierarchy import MemoryHierarchy, MemoryLevel, MemoryPlatform, MemoryPlatformWrapper
from deeploy.targets.chimera.deployer import ChimeraDeployer
from deeploy.targets.chimera.platform import ChimeraPlatform, chimera_optimizer
from deeploy.targets.cortexm.deployer import CMSISDeployer
from deeploy.targets.cortexm.platform import CMSISPlatform, cmsis_optimizer
from deeploy.targets.gap9.deployer import GAP9Deployer
from deeploy.targets.gap9.platform import GAP9Platform, MemoryGAP9Platform, MemoryGAP9PlatformWrapper
from deeploy.targets.generic.deployer import GenericDeployer
from deeploy.targets.generic.platform import GenericPlatform, generic_optimizer
from deeploy.targets.mempool.deployer import MemPoolDeployer
from deeploy.targets.mempool.platform import MemPoolPlatform, mempool_optimizer
from deeploy.targets.neureka.deployer import NeurekaDeployer
from deeploy.targets.neureka.platform import MemoryNeurekaPlatform, MemoryNeurekaPlatformWrapper, NeurekaPlatform, \
    neureka_optimizer
from deeploy.targets.pulpopen.deployer import PULPDeployer
from deeploy.targets.pulpopen.platform import MemoryPULPPlatform, MemoryPULPPlatformWrapper, PULPPlatform, \
    pulp_optimizer
from deeploy.targets.snitch.deployer import SnitchDeployer
from deeploy.targets.snitch.platform import SnitchPlatform, snitch_optimizer
from deeploy.targets.softhier.deployer import SoftHierDeployer
from deeploy.targets.softhier.platform import SoftHierPlatform, softhier_optimizer
from deeploy.targets.xheep.deployer import XHeepDeployer
from deeploy.targets.xheep.platform import XHeepPlatform, xheep_optimizer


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


_PLATFORMS = (
    HarnessPlatform(names = ("QEMU-ARM", "Apollo3", "Apollo4"),
                    platform_types = (CMSISPlatform,),
                    make_platform = CMSISPlatform,
                    make_deployer = CMSISDeployer,
                    default_optimizer = cmsis_optimizer,
                    default_channels_first = False,
                    sign_prop = True,
                    emulate_cmsis_requant = False),
    HarnessPlatform(names = ("MemPool",),
                    platform_types = (MemPoolPlatform,),
                    make_platform = MemPoolPlatform,
                    make_deployer = MemPoolDeployer,
                    default_optimizer = mempool_optimizer,
                    default_channels_first = True,
                    sign_prop = True),
    HarnessPlatform(names = ("SoftHier",),
                    platform_types = (SoftHierPlatform,),
                    make_platform = SoftHierPlatform,
                    make_deployer = SoftHierDeployer,
                    default_optimizer = softhier_optimizer,
                    default_channels_first = True,
                    sign_prop = True),
    HarnessPlatform(names = ("Generic",),
                    platform_types = (GenericPlatform,),
                    make_platform = GenericPlatform,
                    make_deployer = GenericDeployer,
                    default_optimizer = generic_optimizer,
                    default_channels_first = True,
                    sign_prop = True),
    HarnessPlatform(names = ("Xheep",),
                    platform_types = (XHeepPlatform,),
                    make_platform = XHeepPlatform,
                    make_deployer = XHeepDeployer,
                    default_optimizer = xheep_optimizer,
                    default_channels_first = True,
                    sign_prop = True),
    HarnessPlatform(names = ("Siracusa_w_neureka",),
                    platform_types = (NeurekaPlatform, MemoryNeurekaPlatform, MemoryNeurekaPlatformWrapper),
                    make_platform = NeurekaPlatform,
                    make_deployer = NeurekaDeployer,
                    default_optimizer = neureka_optimizer,
                    default_channels_first = False,
                    sign_prop = False,
                    wrap_memory = MemoryPULPPlatformWrapper),
    HarnessPlatform(names = ("GAP9",),
                    platform_types = (GAP9Platform, MemoryGAP9Platform, MemoryGAP9PlatformWrapper),
                    make_platform = GAP9Platform,
                    make_deployer = GAP9Deployer,
                    default_optimizer = pulp_optimizer,
                    default_channels_first = False,
                    sign_prop = False,
                    wrap_memory = MemoryGAP9PlatformWrapper),
    HarnessPlatform(names = ("Siracusa", "PULPOpen"),
                    platform_types = (PULPPlatform, MemoryPULPPlatform, MemoryPULPPlatformWrapper),
                    make_platform = PULPPlatform,
                    make_deployer = PULPDeployer,
                    default_optimizer = pulp_optimizer,
                    default_channels_first = False,
                    sign_prop = False,
                    wrap_memory = MemoryPULPPlatformWrapper),
    HarnessPlatform(names = ("Snitch",),
                    platform_types = (SnitchPlatform,),
                    make_platform = SnitchPlatform,
                    make_deployer = SnitchDeployer,
                    default_optimizer = snitch_optimizer,
                    default_channels_first = False,
                    sign_prop = False),
    HarnessPlatform(names = ("Chimera",),
                    platform_types = (ChimeraPlatform,),
                    make_platform = ChimeraPlatform,
                    make_deployer = ChimeraDeployer,
                    default_optimizer = chimera_optimizer,
                    default_channels_first = False,
                    sign_prop = False),
)


def _xdna2_platform() -> HarnessPlatform:
    from deeploy.targets.xdna2.deployer import XDNA2Deployer
    from deeploy.targets.xdna2.platform import MemoryXDNA2Platform, MemoryXDNA2PlatformWrapper, XDNA2Platform, \
        xdna2_optimizer
    return HarnessPlatform(names = ("XDNA2",),
                           platform_types = (XDNA2Platform, MemoryXDNA2Platform, MemoryXDNA2PlatformWrapper),
                           make_platform = XDNA2Platform,
                           make_deployer = XDNA2Deployer,
                           default_optimizer = xdna2_optimizer,
                           default_channels_first = False,
                           sign_prop = False)


def get_harness_platform(name: str) -> HarnessPlatform:
    """Return the platform called ``name`` on the command line."""
    for entry in _PLATFORMS:
        if name in entry.names:
            return entry
    if name == "XDNA2":
        return _xdna2_platform()
    raise RuntimeError(f"Deployment platform {name} is not implemented")


def find_harness_platform(platform: DeploymentPlatform) -> HarnessPlatform | None:
    """Return the platform ``platform`` is an instance of, or None."""
    for entry in _PLATFORMS:
        if isinstance(platform, entry.platform_types):
            return entry
    try:
        entry = _xdna2_platform()
    except ImportError:
        return None
    return entry if isinstance(platform, entry.platform_types) else None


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
