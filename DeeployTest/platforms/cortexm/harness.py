# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Cortex-M."""

import copy

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.cortexm.deployer import CMSISDeployer
from deeploy.targets.cortexm.platform import CMSISEngine, CMSISPlatform, cmsis_mapping, cmsis_optimizer


def _make_mock_platform() -> CMSISPlatform:
    return CMSISPlatform(engines = [CMSISEngine("MockCmsis", mapping = copy.copy(cmsis_mapping))])


PLATFORMS = (HarnessPlatform(names = ("QEMU-ARM", "Apollo3", "Apollo4"),
                             platform_types = (CMSISPlatform,),
                             make_platform = CMSISPlatform,
                             make_deployer = CMSISDeployer,
                             default_optimizer = cmsis_optimizer,
                             default_channels_first = False,
                             sign_prop = True,
                             runner_simulator = "qemu",
                             emulate_cmsis_requant = False,
                             make_mock_platform = _make_mock_platform),)
