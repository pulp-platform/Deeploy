# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Siracusa platform tests, with and without Neureka.

PULP-Open builds use the same test app.
"""

from . import suites, suites_neureka_tiled, suites_tiled

SUITES = [*suites.SUITES, *suites_tiled.SUITES, *suites_neureka_tiled.SUITES]
NAMES = ("Siracusa", "PULPOpen", "Siracusa_w_neureka")
MARKERS = {
    "siracusa": "mark test as a Siracusa platform test (untiled)",
    "siracusa_tiled": "mark test as a Siracusa platform test (tiled)",
    "siracusa_neureka_tiled": "mark test as a Siracusa + Neureka platform test (tiled)",
    "wmem": "mark test as using Neureka weight memory",
}
