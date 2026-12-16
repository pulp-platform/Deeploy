# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Snitch."""

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.snitch.deployer import SnitchDeployer
from deeploy.targets.snitch.platform import SnitchPlatform, snitch_optimizer

PLATFORMS = (HarnessPlatform(names = ("Snitch",),
                             platform_types = (SnitchPlatform,),
                             make_platform = SnitchPlatform,
                             make_deployer = SnitchDeployer,
                             default_optimizer = snitch_optimizer,
                             default_channels_first = False,
                             sign_prop = False,
                             file_scope_buffers = True),)
