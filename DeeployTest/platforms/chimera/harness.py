# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Chimera."""

import argparse

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.chimera.deployer import ChimeraDeployer
from deeploy.targets.chimera.platform import ChimeraPlatform, chimera_optimizer


def _add_runner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--cores', type = int, default = 8, help = 'Number of cores\n')


PLATFORMS = (HarnessPlatform(names = ("Chimera",),
                             platform_types = (ChimeraPlatform,),
                             make_platform = ChimeraPlatform,
                             make_deployer = ChimeraDeployer,
                             default_optimizer = chimera_optimizer,
                             default_channels_first = False,
                             sign_prop = False,
                             runner_simulator = "gvsoc",
                             add_runner_args = _add_runner_args),)
