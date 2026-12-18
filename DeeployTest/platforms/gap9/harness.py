# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on GAP9."""

import argparse

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.gap9.deployer import GAP9Deployer
from deeploy.targets.gap9.platform import GAP9ClusterEngine, GAP9Platform, MemoryGAP9Platform, MemoryGAP9PlatformWrapper
from deeploy.targets.pulpopen.platform import pulp_optimizer


def _set_cores(platform: GAP9Platform, cores: int) -> None:
    for engine in platform.engines:
        if isinstance(engine, GAP9ClusterEngine):
            engine.n_cores = cores


def _add_runner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--cores', type = int, default = 8, help = 'Number of cores\n')
    parser.add_argument('--powerMeasurement',
                        action = 'store_true',
                        default = False,
                        help = 'Enable GPIO toggling around the inference window for external '
                        'power measurement (e.g. PPK2). Only meaningful with -s board.\n')


def _runner_cmake_args(args: argparse.Namespace) -> list[str]:
    cmake_args = ["-DPOWER_MEASUREMENT=ON"] if args.powerMeasurement else []
    return [*cmake_args, f"-DSIMULATOR={args.simulator}"]


PLATFORMS = (HarnessPlatform(names = ("GAP9",),
                             platform_types = (GAP9Platform, MemoryGAP9Platform, MemoryGAP9PlatformWrapper),
                             make_platform = GAP9Platform,
                             make_deployer = GAP9Deployer,
                             default_optimizer = pulp_optimizer,
                             default_channels_first = False,
                             sign_prop = False,
                             runner_simulator = "gvsoc",
                             wrap_memory = MemoryGAP9PlatformWrapper,
                             set_cores = _set_cores,
                             build_targets = ("image",),
                             runner_tiled = True,
                             add_runner_args = _add_runner_args,
                             runner_cmake_args = _runner_cmake_args),)
