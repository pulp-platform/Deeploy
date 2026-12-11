#!/usr/bin/env python
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Deeploy runner for SoftHier platform."""

import sys

from test_utils.deeploy_runner import main

if __name__ == "__main__":
    sys.exit(main(default_platform = "SoftHier", default_simulator = "gvsoc", tiling_enabled = False))
