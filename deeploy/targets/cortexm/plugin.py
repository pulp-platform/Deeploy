# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Cortex-M (CMSIS-NN on QEMU) as a Deeploy platform plugin.

Registered as ``QEMU-ARM`` in the ``deeploy.platforms`` entry points.
"""

from pathlib import Path

from deeploy.plugins import PlatformPlugin
from deeploy.targets.cortexm.deployer import CMSISDeployer
from deeploy.targets.cortexm.platform import CMSISPlatform, cmsis_optimizer

# CMake files stay at the repository root until the files move together.
_CMAKE_DIR = Path(__file__).resolve().parents[3] / "cmake" / "cmsis"


def _make_deployer(*, graph, platform, input_types, lowering_optimizer, scheduler, name, default_channels_first,
                   deeploy_state_dir, input_offsets) -> CMSISDeployer:
    return CMSISDeployer(graph,
                         platform,
                         input_types,
                         lowering_optimizer,
                         scheduler,
                         name = name,
                         default_channels_first = default_channels_first,
                         deeploy_state_dir = deeploy_state_dir,
                         input_offsets = input_offsets)


PLATFORM = PlatformPlugin(name = "QEMU-ARM",
                          platform_types = (CMSISPlatform,),
                          make_platform = CMSISPlatform,
                          make_deployer = _make_deployer,
                          default_optimizer = cmsis_optimizer,
                          default_channels_first = False,
                          sign_prop = True,
                          emulate_cmsis_requant = False,
                          cmake_dir = _CMAKE_DIR)
