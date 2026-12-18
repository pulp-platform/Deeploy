# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on MemPool."""

import argparse
import copy

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.mempool.deployer import MemPoolDeployer
from deeploy.targets.mempool.platform import MemPoolEngine, MemPoolPlatform, mempool_mapping, mempool_optimizer


def _make_mock_platform() -> MemPoolPlatform:
    return MemPoolPlatform(engines = [MemPoolEngine("MockMemPool", mapping = copy.copy(mempool_mapping))])


def _add_runner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--num-threads',
                        type = int,
                        default = 16,
                        dest = 'num_threads',
                        help = 'Number of active cores\n')


def _runner_cmake_args(args: argparse.Namespace) -> list[str]:
    return [f"-Dnum_threads={args.num_threads}"]


PLATFORMS = (HarnessPlatform(names = ("MemPool",),
                             platform_types = (MemPoolPlatform,),
                             make_platform = MemPoolPlatform,
                             make_deployer = MemPoolDeployer,
                             default_optimizer = mempool_optimizer,
                             default_channels_first = True,
                             sign_prop = True,
                             runner_simulator = "banshee",
                             make_mock_platform = _make_mock_platform,
                             file_scope_buffers = True,
                             add_runner_args = _add_runner_args,
                             runner_cmake_args = _runner_cmake_args),)
