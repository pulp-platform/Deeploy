# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on XDNA2."""

from platforms.xdna2 import generate_network
from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.xdna2.deployer import XDNA2Deployer
from deeploy.targets.xdna2.platform import MemoryXDNA2Platform, MemoryXDNA2PlatformWrapper, XDNA2Platform, \
    xdna2_optimizer

PLATFORMS = (HarnessPlatform(names = ("XDNA2",),
                             platform_types = (XDNA2Platform, MemoryXDNA2Platform, MemoryXDNA2PlatformWrapper),
                             make_platform = XDNA2Platform,
                             make_deployer = XDNA2Deployer,
                             default_optimizer = xdna2_optimizer,
                             default_channels_first = False,
                             sign_prop = False,
                             runner_simulator = "host",
                             generator = generate_network,
                             host_verbose_flag = "-v",
                             runner_untiled = False,
                             runner_tiled = True),)
