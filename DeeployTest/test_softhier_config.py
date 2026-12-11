# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Test configuration for SoftHier platform."""

from test_utils.platform_suites import PlatformSuite

# SoftHier platform uses gvsoc simulator

KERNEL_TESTS = [
    "Kernels/Integer/Add/Regular",
]

MODEL_TESTS = []

SUITES = [
    PlatformSuite("softhier",
                  "kernels",
                  "SoftHier",
                  "gvsoc",
                  KERNEL_TESTS,
                  cmake_args = (f"num_clusters={DEFAULT_NUM_CLUSTERS}",)),
]
