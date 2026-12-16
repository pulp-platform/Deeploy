# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""GAP9 platform tests."""

from . import suites, suites_tiled

SUITES = [*suites.SUITES, *suites_tiled.SUITES]
NAMES = ("GAP9",)
MARKERS = {
    "gap9": "mark test as a GAP9 platform test",
    "gap9_tiled": "mark test as a GAP9 platform test (tiled)",
}
