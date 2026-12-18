# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from test_utils.platform_suites import PlatformSuite

# Test list for the XDNA2 platform.
# Each entry is a relative path under DeeployTest/Tests/.

KERNEL_TESTS = [
    "Kernels/BF16/Add/Regular",
]

SUITES = [
    PlatformSuite("xdna2", "kernels", "XDNA2", "host", KERNEL_TESTS),
]
