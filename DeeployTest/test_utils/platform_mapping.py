# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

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

_SIGNPROP_PLATFORMS = ["Apollo3", "Apollo4", "QEMU-ARM", "Generic", "MemPool", "SoftHier", "Xheep"]
_NONSIGNPROP_PLATFORMS = ["Siracusa", "Siracusa_w_neureka", "PULPOpen", "Snitch", "Chimera", "GAP9", "XDNA2"]
_PLATFORMS = _SIGNPROP_PLATFORMS + _NONSIGNPROP_PLATFORMS


def default_scheduler(graph: gs.Graph):
    return graph.nodes


def map_platform(platform_name: str) -> tuple[DeploymentPlatform, bool]:

    assert platform_name in _PLATFORMS,\
        "Platform's signprop preference is unknown! Add it in platformMapping.py."

    if platform_name in _SIGNPROP_PLATFORMS:
        sign_prop = True
    else:
        sign_prop = False

    if platform_name == "Apollo3" or platform_name == "Apollo4" or platform_name == "QEMU-ARM":
        platform = CMSISPlatform()

    elif platform_name == "MemPool":
        platform = MemPoolPlatform()

    elif platform_name == "Generic":
        platform = GenericPlatform()

    elif platform_name == "Siracusa" or platform_name == "PULPOpen":
        platform = PULPPlatform()

    elif platform_name == "GAP9":
        platform = GAP9Platform()

    elif platform_name == "Siracusa_w_neureka":
        platform = NeurekaPlatform()

    elif platform_name == "Snitch":
        platform = SnitchPlatform()

    elif platform_name == "SoftHier":
        platform = SoftHierPlatform()

    elif platform_name == "Chimera":
        platform = ChimeraPlatform()

    elif platform_name == "XDNA2":
        from deeploy.targets.xdna2.platform import XDNA2Platform
        platform = XDNA2Platform()

    elif platform_name == "Xheep":
        platform = XHeepPlatform()

    else:
        raise RuntimeError(f"Deployment platform {platform_name} is not implemented")

    return platform, sign_prop


def setup_memory_platform(platform: DeploymentPlatform, memory_hierarchy: MemoryHierarchy,
                          default_target_memory_level: MemoryLevel) -> MemoryPlatform | MemoryPlatformWrapper:
    if isinstance(platform, PULPPlatform):
        return MemoryPULPPlatformWrapper(platform, memory_hierarchy, default_target_memory_level)
    elif isinstance(platform, NeurekaPlatform):
        weight_memory_level = memory_hierarchy.memory_levels["WeightMemory_SRAM"] \
            if "WeightMemory_SRAM" in memory_hierarchy.memory_levels else None
        return MemoryNeurekaPlatformWrapper(platform, memory_hierarchy, default_target_memory_level,
                                            weight_memory_level)
    if isinstance(platform, GAP9Platform):
        return MemoryGAP9PlatformWrapper(platform, memory_hierarchy, default_target_memory_level)
    else:
        return MemoryPlatformWrapper(platform, memory_hierarchy, default_target_memory_level)


def map_deployer(platform: DeploymentPlatform,
                 graph: gs.Graph,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer | None = None,
                 scheduler: Callable | None = None,
                 name: str | None = None,
                 default_channels_first: bool | None = None,
                 deeploy_state_dir: str | None = None,
                 input_offsets: dict[str, int] | None = None) -> NetworkDeployer:

    if scheduler is None:
        scheduler = default_scheduler

    if deeploy_state_dir is None:
        deeploy_state_dir = "deeployStates"

    if name is None:
        name = "DeeployNetwork"

    if isinstance(platform, CMSISPlatform):

        if lowering_optimizer is None:
            lowering_optimizer = cmsis_optimizer

        if default_channels_first is None:
            default_channels_first = False

        deployer = CMSISDeployer(graph,
                                 platform,
                                 input_types,
                                 lowering_optimizer,
                                 scheduler,
                                 name = name,
                                 default_channels_first = default_channels_first,
                                 deeploy_state_dir = deeploy_state_dir,
                                 input_offsets = input_offsets)

    elif isinstance(platform, MemPoolPlatform):

        if lowering_optimizer is None:
            lowering_optimizer = mempool_optimizer

        if default_channels_first is None:
            default_channels_first = True

        deployer = MemPoolDeployer(graph,
                                   platform,
                                   input_types,
                                   lowering_optimizer,
                                   scheduler,
                                   name = name,
                                   default_channels_first = default_channels_first,
                                   deeploy_state_dir = deeploy_state_dir,
                                   input_offsets = input_offsets)

    elif isinstance(platform, SoftHierPlatform):

        if lowering_optimizer is None:
            lowering_optimizer = softhier_optimizer

        if default_channels_first is None:
            default_channels_first = True

        deployer = SoftHierDeployer(graph,
                                    platform,
                                    input_types,
                                    lowering_optimizer,
                                    scheduler,
                                    name = name,
                                    default_channels_first = default_channels_first,
                                    deeploy_state_dir = deeploy_state_dir,
                                    input_offsets = input_offsets)

    elif isinstance(platform, (GenericPlatform)):

        if lowering_optimizer is None:
            lowering_optimizer = generic_optimizer

        if default_channels_first is None:
            default_channels_first = True

        deployer = GenericDeployer(graph,
                                   platform,
                                   input_types,
                                   lowering_optimizer,
                                   scheduler,
                                   name = name,
                                   default_channels_first = default_channels_first,
                                   deeploy_state_dir = deeploy_state_dir,
                                   input_offsets = input_offsets)

    elif isinstance(platform, XHeepPlatform):

        if lowering_optimizer is None:
            lowering_optimizer = xheep_optimizer

        if default_channels_first is None:
            default_channels_first = True

        deployer = XHeepDeployer(graph,
                                 platform,
                                 input_types,
                                 lowering_optimizer,
                                 scheduler,
                                 name = name,
                                 default_channels_first = default_channels_first,
                                 deeploy_state_dir = deeploy_state_dir,
                                 input_offsets = input_offsets)

    elif isinstance(platform, (NeurekaPlatform, MemoryNeurekaPlatform, MemoryNeurekaPlatformWrapper)):

        if lowering_optimizer is None:
            lowering_optimizer = neureka_optimizer

        if default_channels_first is None:
            default_channels_first = False

        deployer = NeurekaDeployer(graph,
                                   platform,
                                   input_types,
                                   lowering_optimizer,
                                   scheduler,
                                   name = name,
                                   default_channels_first = default_channels_first,
                                   deeploy_state_dir = deeploy_state_dir)

    elif isinstance(platform, (GAP9Platform, MemoryGAP9Platform, MemoryGAP9PlatformWrapper)):

        if lowering_optimizer is None:
            lowering_optimizer = pulp_optimizer

        if default_channels_first is None:
            default_channels_first = False

        deployer = GAP9Deployer(graph,
                                platform,
                                input_types,
                                lowering_optimizer,
                                scheduler,
                                name = name,
                                default_channels_first = default_channels_first,
                                deeploy_state_dir = deeploy_state_dir)

    elif isinstance(platform, (PULPPlatform, MemoryPULPPlatform, MemoryPULPPlatformWrapper)):

        if lowering_optimizer is None:
            lowering_optimizer = pulp_optimizer

        if default_channels_first is None:
            default_channels_first = False

        deployer = PULPDeployer(graph,
                                platform,
                                input_types,
                                lowering_optimizer,
                                scheduler,
                                name = name,
                                default_channels_first = default_channels_first,
                                deeploy_state_dir = deeploy_state_dir)

    elif isinstance(platform, (SnitchPlatform)):
        if lowering_optimizer is None:
            lowering_optimizer = snitch_optimizer

        if default_channels_first is None:
            default_channels_first = False

        deployer = SnitchDeployer(graph,
                                  platform,
                                  input_types,
                                  lowering_optimizer,
                                  scheduler,
                                  name = name,
                                  default_channels_first = default_channels_first,
                                  deeploy_state_dir = deeploy_state_dir)

    elif isinstance(platform, (ChimeraPlatform)):
        if lowering_optimizer is None:
            lowering_optimizer = chimera_optimizer

        if default_channels_first is None:
            default_channels_first = False

        deployer = ChimeraDeployer(graph,
                                   platform,
                                   input_types,
                                   lowering_optimizer,
                                   scheduler,
                                   name = name,
                                   default_channels_first = default_channels_first,
                                   deeploy_state_dir = deeploy_state_dir)

    else:
        # Lazy-import XDNA2 to avoid requiring mlir-aie on non-XDNA2 platforms
        try:
            from deeploy.targets.xdna2.deployer import XDNA2Deployer
            from deeploy.targets.xdna2.platform import MemoryXDNA2Platform, MemoryXDNA2PlatformWrapper, XDNA2Platform, \
                xdna2_optimizer
        except ImportError:
            raise RuntimeError(f"Deployer for platform {platform} is not implemented")

        if not isinstance(platform, (XDNA2Platform, MemoryXDNA2Platform, MemoryXDNA2PlatformWrapper)):
            raise RuntimeError(f"Deployer for platform {platform} is not implemented")

        if lowering_optimizer is None:
            lowering_optimizer = xdna2_optimizer

        if default_channels_first is None:
            default_channels_first = False

        deployer = XDNA2Deployer(graph,
                                 platform,
                                 input_types,
                                 lowering_optimizer,
                                 scheduler,
                                 name = name,
                                 default_channels_first = default_channels_first,
                                 deeploy_state_dir = deeploy_state_dir)

    return deployer
