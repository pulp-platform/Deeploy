#!/usr/bin/env python
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Deeploy runner for Chimera platform."""

import sys

from test_utils.deeploy_runner import main

if __name__ == "__main__":

    # Define parser setup callback to add Chimera-specific arguments
    def setup_parser(parser):
        parser.add_argument('--cores', type = int, default = 8, help = 'Number of cores (default: 8)\n')

    sys.exit(
        main(default_platform = "Chimera",
             default_simulator = "gvsoc",
             tiling_enabled = False,
             parser_setup_callback = setup_parser))
