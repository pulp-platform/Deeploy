# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Snitch."""

import argparse

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.snitch.deployer import SnitchDeployer
from deeploy.targets.snitch.platform import SnitchPlatform, snitch_optimizer


def _add_runner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--num-cores', type = int, default = 8, dest = 'cores', help = 'Number of cores\n')


PLATFORMS = (HarnessPlatform(names = ("Snitch",),
                             platform_types = (SnitchPlatform,),
                             make_platform = SnitchPlatform,
                             make_deployer = SnitchDeployer,
                             default_optimizer = snitch_optimizer,
                             default_channels_first = False,
                             sign_prop = False,
                             runner_simulator = "gvsoc",
                             file_scope_buffers = True,
                             runner_tiled = True,
                             add_runner_args = _add_runner_args),)
