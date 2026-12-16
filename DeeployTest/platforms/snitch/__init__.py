# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Snitch platform tests."""

from . import suites, suites_tiled

SUITES = [*suites.SUITES, *suites_tiled.SUITES]
