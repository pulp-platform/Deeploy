# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Generic."""

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.generic.deployer import GenericDeployer
from deeploy.targets.generic.platform import GenericPlatform, generic_optimizer

PLATFORMS = (HarnessPlatform(names = ("Generic",),
                             platform_types = (GenericPlatform,),
                             make_platform = GenericPlatform,
                             make_deployer = GenericDeployer,
                             default_optimizer = generic_optimizer,
                             default_channels_first = True,
                             sign_prop = True),)
