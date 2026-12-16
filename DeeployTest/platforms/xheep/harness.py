# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on X-HEEP."""

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.xheep.deployer import XHeepDeployer
from deeploy.targets.xheep.platform import XHeepPlatform, xheep_optimizer

PLATFORMS = (HarnessPlatform(names = ("Xheep",),
                             platform_types = (XHeepPlatform,),
                             make_platform = XHeepPlatform,
                             make_deployer = XHeepDeployer,
                             default_optimizer = xheep_optimizer,
                             default_channels_first = True,
                             sign_prop = True),)
