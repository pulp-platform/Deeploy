# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Snitch platform tests."""

from . import suites, suites_tiled

SUITES = [*suites.SUITES, *suites_tiled.SUITES]
NAMES = ("Snitch",)
MARKERS = {
    "snitch": "mark test as a Snitch platform test",
    "snitch_tiled": "mark test as a Snitch platform test (tiled)",
}
