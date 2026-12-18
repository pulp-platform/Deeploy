# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Generate the C code of one test on the platform given with -p."""

from test_utils.generator_cli import main, parse_args
from test_utils.testRunner import install_logger

if __name__ == "__main__":
    args = parse_args()
    install_logger(args.verbose)
    main(args)
