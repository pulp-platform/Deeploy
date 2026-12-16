# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on MemPool."""

import copy

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.mempool.deployer import MemPoolDeployer
from deeploy.targets.mempool.platform import MemPoolEngine, MemPoolPlatform, mempool_mapping, mempool_optimizer


def _make_mock_platform() -> MemPoolPlatform:
    return MemPoolPlatform(engines = [MemPoolEngine("MockMemPool", mapping = copy.copy(mempool_mapping))])


PLATFORMS = (HarnessPlatform(names = ("MemPool",),
                             platform_types = (MemPoolPlatform,),
                             make_platform = MemPoolPlatform,
                             make_deployer = MemPoolDeployer,
                             default_optimizer = mempool_optimizer,
                             default_channels_first = True,
                             sign_prop = True,
                             make_mock_platform = _make_mock_platform,
                             file_scope_buffers = True),)
