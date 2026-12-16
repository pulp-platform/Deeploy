# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""How the test harness deploys on Siracusa, also with Neureka."""

import copy

from test_utils.platform_mapping import HarnessPlatform

from deeploy.targets.neureka.deployer import NeurekaDeployer
from deeploy.targets.neureka.platform import NeurekaPlatform, neureka_optimizer
from deeploy.targets.pulpopen.deployer import PULPDeployer
from deeploy.targets.pulpopen.platform import MemoryPULPPlatform, MemoryPULPPlatformWrapper, PULPClusterEngine, \
    PULPPlatform, pulp_mapping, pulp_optimizer


def _make_mock_platform() -> PULPPlatform:
    return PULPPlatform(engines = [PULPClusterEngine("MockPulpCluster", mapping = copy.copy(pulp_mapping))])


# Neureka first: a NeurekaPlatform is also a PULPPlatform.
PLATFORMS = (
    HarnessPlatform(names = ("Siracusa_w_neureka",),
                    platform_types = (NeurekaPlatform,),
                    make_platform = NeurekaPlatform,
                    make_deployer = NeurekaDeployer,
                    default_optimizer = neureka_optimizer,
                    default_channels_first = False,
                    sign_prop = False,
                    wrap_memory = MemoryPULPPlatformWrapper),
    HarnessPlatform(names = ("Siracusa", "PULPOpen"),
                    platform_types = (PULPPlatform, MemoryPULPPlatform, MemoryPULPPlatformWrapper),
                    make_platform = PULPPlatform,
                    make_deployer = PULPDeployer,
                    default_optimizer = pulp_optimizer,
                    default_channels_first = False,
                    sign_prop = False,
                    wrap_memory = MemoryPULPPlatformWrapper,
                    make_mock_platform = _make_mock_platform),
)
