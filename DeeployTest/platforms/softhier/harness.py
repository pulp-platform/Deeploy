# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on SoftHier."""

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.softhier.deployer import SoftHierDeployer
from deeploy.targets.softhier.platform import SoftHierPlatform, softhier_optimizer

PLATFORMS = (HarnessPlatform(names = ("SoftHier",),
                             platform_types = (SoftHierPlatform,),
                             make_platform = SoftHierPlatform,
                             make_deployer = SoftHierDeployer,
                             default_optimizer = softhier_optimizer,
                             default_channels_first = True,
                             sign_prop = True,
                             runner_simulator = "gvsoc"),)
