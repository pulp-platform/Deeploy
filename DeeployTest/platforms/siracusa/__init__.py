# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Siracusa platform tests, with and without Neureka.

PULP-Open builds use the same test app.
"""

from . import suites, suites_neureka_tiled, suites_tiled

SUITES = [*suites.SUITES, *suites_tiled.SUITES, *suites_neureka_tiled.SUITES]
