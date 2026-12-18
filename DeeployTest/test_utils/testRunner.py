# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import re

import coloredlogs

from deeploy.logging import DEFAULT_FMT
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.logging import DETAILED_FILE_LOG_FORMAT


# Source: https://stackoverflow.com/a/38662876
def escape_ansi(line):
    ansi_escape = re.compile(r'(?:\x1B[@-_]|[\x80-\x9F])[0-?]*[ -/]*[@-~]')
    return ansi_escape.sub('', line)


def get_paths(path_test: str, gendir_name: str) -> tuple[str, str]:

    dir_test = os.path.normpath(path_test)
    dir_abs = os.path.abspath(dir_test)
    test_name = dir_abs.split(os.sep)[-1]
    # Check if path is inside in some child folder of the script location

    # Get the absolute path of the script location
    script_path = os.path.realpath(__file__)

    # Get absolute path path to folder of the script location parent directory
    script_dir = os.path.dirname(os.path.dirname(script_path))

    # Check if the path is inside the script location
    if script_dir in dir_abs:
        dir_gen = os.path.join(script_dir, gendir_name, dir_test)
        dir_gen = os.path.normpath(dir_gen)
    else:
        dir_gen = os.path.join(script_dir, gendir_name, test_name)
        dir_gen = os.path.normpath(dir_gen)

        print(f"Path is not inside the script location. Using gendir path {dir_gen}")

    return dir_gen, dir_test, test_name


def install_logger(verbose: int) -> None:
    """Install the Deeploy console logger at the level ``-v`` sets."""
    if verbose > 2:
        coloredlogs.install(level = 'DEBUG', logger = log, fmt = DETAILED_FILE_LOG_FORMAT)
    elif verbose > 1:
        coloredlogs.install(level = 'DEBUG', logger = log, fmt = DEFAULT_FMT)
    elif verbose > 0:
        coloredlogs.install(level = 'INFO', logger = log, fmt = DEFAULT_FMT)
    else:
        coloredlogs.install(level = 'WARNING', logger = log, fmt = DEFAULT_FMT)


class _ArgumentDefaultMetavarTypeFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.MetavarTypeHelpFormatter):

    def __init__(self, prog: str, indent_increment: int = 2, max_help_position: int = 100, width = None) -> None:
        super().__init__(prog, indent_increment, max_help_position, width)


class TestGeneratorArgumentParser(argparse.ArgumentParser):

    def __init__(self, tiling_arguments: bool = False, description = None):

        formatter = _ArgumentDefaultMetavarTypeFormatter

        if description is None:
            super().__init__(description = "Test Utility.", formatter_class = formatter)
        else:
            super().__init__(description = description, formatter_class = formatter)

        self.tiling_arguments = tiling_arguments

        self.add_argument('-t',
                          metavar = '<dir>',
                          dest = 'dir',
                          type = str,
                          required = True,
                          help = 'Set the regression test\n')
        self.add_argument('-p',
                          metavar = '<platform>',
                          dest = 'platform',
                          type = str,
                          required = True,
                          help = 'Choose the target Platform\n')
        self.add_argument('-d',
                          metavar = '<dir>',
                          dest = 'dumpdir',
                          type = str,
                          default = './TestFiles',
                          help = 'Set the output dump folder\n')
        self.add_argument('-v', action = 'count', dest = 'verbose', default = 0, help = 'Increase verbosity level\n')

        # Tiling-related arguments (for XDNA2 and other tiled platforms)
        if self.tiling_arguments:
            self.add_argument('--l1',
                              metavar = '<size>',
                              dest = 'l1',
                              type = int,
                              default = None,
                              help = 'Set L1 memory size in bytes (enables tiling if specified).\n')
            self.add_argument('--l3',
                              metavar = '<size>',
                              dest = 'l3',
                              type = int,
                              default = None,
                              help = 'Set L3 memory size in bytes.\n')
            self.add_argument('--defaultMemLevel',
                              metavar = '<level>',
                              dest = 'defaultMemLevel',
                              type = str,
                              default = "L3",
                              help = 'Set default memory level (default: L3)\n')
