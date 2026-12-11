# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Platform tests.

Each suite in the ``SUITES`` of a ``test_<platform>_config.py``
becomes one test function here, e.g. ``test_gap9_models``.
"""

import pytest
import test_chimera_config
import test_cortexm_config
import test_gap9_config
import test_gap9_tiled_config
import test_generic_config
import test_mempool_config
import test_siracusa_config
import test_siracusa_neureka_tiled_config
import test_siracusa_tiled_config
import test_snitch_config
import test_snitch_tiled_config
import test_softhier_config
import test_xdna2_config
import test_xheep_config
from test_utils.platform_suites import PlatformSuite
from test_utils.pytest_runner import create_test_config, run_and_assert_test

_CONFIGS = [
    test_generic_config,
    test_cortexm_config,
    test_mempool_config,
    test_siracusa_config,
    test_siracusa_tiled_config,
    test_chimera_config,
    test_softhier_config,
    test_snitch_config,
    test_snitch_tiled_config,
    test_siracusa_neureka_tiled_config,
    test_gap9_config,
    test_gap9_tiled_config,
    test_xdna2_config,
    test_xheep_config,
]


def _make_test(suite: PlatformSuite):

    @pytest.mark.parametrize(("test_name", "l1"), suite.params())
    def test(test_name, l1, deeploy_test_dir, toolchain, toolchain_dir, cmake_args, skipgen, skipsim,
             profile_untiled) -> None:
        config = create_test_config(
            test_dir = f"Tests/{test_name}",
            platform = suite.platform,
            simulator = suite.simulator,
            deeploy_test_dir = deeploy_test_dir,
            toolchain = toolchain,
            toolchain_dir = suite.toolchain_dir or toolchain_dir,
            cmake_args = cmake_args + list(suite.cmake_args),
            tiling = suite.tiled,
            cores = suite.cores,
            l1 = l1,
            l2 = suite.l2,
            default_mem_level = suite.mem_level or "L2",
            double_buffer = suite.double_buffer,
            profile_untiled = profile_untiled,
            gen_args = list(suite.gen_args),
        )
        run_and_assert_test(test_name, config, skipgen, skipsim)

    for marker in suite.markers:
        test = getattr(pytest.mark, marker)(test)
    return test


for _suite in (suite for config in _CONFIGS for suite in config.SUITES):
    globals()[_suite.name] = _make_test(_suite)
