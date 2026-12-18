# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Test configuration for Chimera platform."""

from test_utils.platform_suites import PlatformSuite

# Chimera platform uses gvsoc simulator
# Currently only Adder test is in CI

KERNEL_TESTS = [
    "Kernels/Integer/Add/Regular",
]

MODEL_TESTS = []

SUITES = [
    PlatformSuite("chimera", "kernels", "Chimera", "gvsoc", KERNEL_TESTS),
]
