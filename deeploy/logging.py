# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

# Setup logging
import logging
from enum import Enum

import coloredlogs

__all__ = [
    "DEFAULT_FMT",
    "DEFAULT_LOGGER",
    "DETAILED_FILE_LOG_FORMAT",
    "FAILURE_MARK",
    "SUCCESS_MARK",
]


class AnsiColorCode(Enum):
    ligth_blue = "\033[94m"
    green = "\033[92m"
    yellow = "\033[93m"
    red = "\033[91m"
    magenta = "\033[95m"
    reset = "\033[0m"

    def __str__(self) -> str:
        return self.value


def color(msg: str, color: AnsiColorCode) -> str:
    return f"{color}{msg}{AnsiColorCode.reset}"


SUCCESS_MARK = color("✔", AnsiColorCode.green)
FAILURE_MARK = color("✘", AnsiColorCode.red)

CONSOLE_LOG_FORMAT = "[%(name)s] %(message)s"
FILE_LOG_FORMAT = "[%(name)s] [%(module)-15s] %(message)s"
DETAILED_FILE_LOG_FORMAT = "[%(levelname)s] [%(name)s] [%(pathname)s:%(lineno)d] %(message)s"

DEFAULT_LOGGER = logging.getLogger("Deeploy")
DEFAULT_FMT = CONSOLE_LOG_FORMAT

# Install default logging if not already installed
if not DEFAULT_LOGGER.handlers:
    coloredlogs.install(level = 'INFO', logger = DEFAULT_LOGGER, fmt = DEFAULT_FMT)
