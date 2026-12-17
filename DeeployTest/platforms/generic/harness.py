# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Generic."""

import copy

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.generic.deployer import GenericDeployer
from deeploy.targets.generic.platform import GenericEngine, GenericPlatform, generic_mapping, generic_optimizer


def _make_mock_platform() -> GenericPlatform:
    return GenericPlatform(engines = [GenericEngine("MockGeneric", mapping = copy.copy(generic_mapping))])


PLATFORMS = (HarnessPlatform(names = ("Generic",),
                             platform_types = (GenericPlatform,),
                             make_platform = GenericPlatform,
                             make_deployer = GenericDeployer,
                             default_optimizer = generic_optimizer,
                             default_channels_first = True,
                             sign_prop = True,
                             runner_simulator = "host",
                             make_mock_platform = _make_mock_platform),)
