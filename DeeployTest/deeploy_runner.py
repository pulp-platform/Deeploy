# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Generate, build and run one test on the platform given with -p."""

import sys

from test_utils.runner_cli import main

if __name__ == "__main__":
    sys.exit(main())
