# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from test_utils.platform_suites import PlatformSuite

# Test list for the XHEEP platform.
# Each entry is a relative path under DeeployTest/Tests/.

KERNEL_TESTS = [
    "Kernels/FP32/Add/Regular",
    "Kernels/Integer/Add/Regular",
]

SUITES = [
    PlatformSuite("xheep", "kernels", "Xheep", "verilator", KERNEL_TESTS, toolchain_dir = "/app/install/riscv"),
]
