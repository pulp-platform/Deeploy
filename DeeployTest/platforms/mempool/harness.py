# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on MemPool."""

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.mempool.deployer import MemPoolDeployer
from deeploy.targets.mempool.platform import MemPoolPlatform, mempool_optimizer

PLATFORMS = (HarnessPlatform(names = ("MemPool",),
                             platform_types = (MemPoolPlatform,),
                             make_platform = MemPoolPlatform,
                             make_deployer = MemPoolDeployer,
                             default_optimizer = mempool_optimizer,
                             default_channels_first = True,
                             sign_prop = True),)
