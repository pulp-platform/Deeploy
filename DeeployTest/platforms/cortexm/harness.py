# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Cortex-M."""

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.cortexm.deployer import CMSISDeployer
from deeploy.targets.cortexm.platform import CMSISPlatform, cmsis_optimizer

PLATFORMS = (HarnessPlatform(names = ("QEMU-ARM", "Apollo3", "Apollo4"),
                             platform_types = (CMSISPlatform,),
                             make_platform = CMSISPlatform,
                             make_deployer = CMSISDeployer,
                             default_optimizer = cmsis_optimizer,
                             default_channels_first = False,
                             sign_prop = True,
                             emulate_cmsis_requant = False),)
