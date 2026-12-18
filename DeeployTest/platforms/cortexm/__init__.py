# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Cortex-M platform tests, run on QEMU-ARM."""

from .suites import SUITES

NAMES = ("QEMU-ARM", "Apollo3", "Apollo4")
MARKERS = {"cortexm": "mark test as a Cortex-M (QEMU-ARM) platform test"}
