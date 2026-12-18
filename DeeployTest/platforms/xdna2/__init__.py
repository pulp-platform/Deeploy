# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""XDNA2 platform tests.

``generate_network`` replaces ``test_utils.generator_cli`` for XDNA2.
"""

from .suites import SUITES

NAMES = ("XDNA2",)
MARKERS = {"xdna2": "mark test as an XDNA2 (AIE2p) platform test"}
