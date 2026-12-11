# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import codecs
import os
import sys
from pathlib import Path

import coloredlogs

from deeploy.logging import DEFAULT_FMT
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.logging import DETAILED_FILE_LOG_FORMAT

from .core import DeeployTestConfig, run_complete_test
from .pytest_runner import create_test_config


def cmake_str(arg_str):
    return "-D" + codecs.decode(str(arg_str), 'unicode_escape')


class _ArgumentDefaultMetavarTypeFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.MetavarTypeHelpFormatter):

    def __init__(self, prog: str, indent_increment: int = 2, max_help_position: int = 100, width = None) -> None:
        super().__init__(prog, indent_increment, max_help_position, width)


class DeeployRunnerArgumentParser(argparse.ArgumentParser):

    def __init__(self,
                 tiling_arguments: bool,
                 description: str | None = None,
                 platform_required: bool = True,
                 allow_extra_args: bool = False):
        formatter = _ArgumentDefaultMetavarTypeFormatter

        if description is None:
            super().__init__(description = "Deeploy Code Generation and Test Utility.", formatter_class = formatter)
        else:
            super().__init__(description = description, formatter_class = formatter)

        self.allow_extra_args = allow_extra_args

        self.tiling_arguments = tiling_arguments

        self.add_argument('-t',
                          metavar = '<dir>',
                          dest = 'dir',
                          type = str,
                          required = True,
                          help = 'Test directory (e.g., Tests/Kernels/Integer/Add/Regular)\n')
        self.add_argument('-p',
                          metavar = '<platform>',
                          dest = 'platform',
                          type = str,
                          required = platform_required,
                          default = None,
                          help = 'Target platform (e.g., Generic, QEMU-ARM, Siracusa, Snitch)\n')
        self.add_argument('-s',
                          metavar = '<simulator>',
                          dest = 'simulator',
                          type = str,
                          default = None,
                          help = 'Simulator to use: gvsoc, banshee, qemu, vsim, host, none — '
                          'or "board" to flash and run on the physical target (GAP9 only)\n')
        self.add_argument('-v', action = 'count', dest = 'verbose', default = 0, help = 'Increase verbosity level\n')
        self.add_argument('-D',
                          dest = 'cmake',
                          action = 'extend',
                          nargs = "*",
                          type = cmake_str,
                          help = "Create or update a cmake cache entry\n")
        self.add_argument('--debug',
                          dest = 'debug',
                          action = 'store_true',
                          default = False,
                          help = 'Enable debugging mode\n')
        self.add_argument('--skipgen',
                          dest = 'skipgen',
                          action = 'store_true',
                          default = False,
                          help = 'Skip network generation (reuse existing generated code)\n')
        self.add_argument('--skipsim',
                          dest = 'skipsim',
                          action = 'store_true',
                          default = False,
                          help = 'Skip simulation (build only)\n')
        self.add_argument('--profileUntiled',
                          '--profile-untiled',
                          dest = 'profile_untiled',
                          action = 'store_true',
                          default = False,
                          help = 'Enable untiled profiling (Siracusa only)\n')
        self.add_argument('--profileMicrobenchmark',
                          '--profile-microbenchmark',
                          dest = 'profileMicrobenchmark',
                          action = 'store_true',
                          default = False,
                          help = 'Wrap each layer with PULP perf-counter microbenchmark\n')
        self.add_argument('--toolchain',
                          metavar = '<LLVM|GCC>',
                          dest = 'toolchain',
                          type = str,
                          default = "LLVM",
                          help = 'Compiler toolchain\n')
        self.add_argument('--toolchain-install-dir',
                          metavar = '<dir>',
                          dest = 'toolchain_install_dir',
                          type = str,
                          default = os.environ.get('LLVM_INSTALL_DIR'),
                          help = 'Toolchain installation directory\n')
        self.add_argument('--input-type-map',
                          nargs = '*',
                          default = [],
                          type = str,
                          help = '(Optional) mapping of input names to data types. '
                          'Example: --input-type-map input_0=int8_t input_1=float32_t\n')
        self.add_argument('--input-offset-map',
                          nargs = '*',
                          default = [],
                          type = str,
                          help = '(Optional) mapping of input names to offsets. '
                          'Example: --input-offset-map input_0=0 input_1=128\n')

        if self.tiling_arguments:
            self.add_argument('--defaultMemLevel',
                              metavar = '<level>',
                              dest = 'defaultMemLevel',
                              type = str,
                              default = "L2",
                              help = 'Default memory level (L2 or L3)\n')
            self.add_argument('--doublebuffer', action = 'store_true', help = 'Enable double buffering\n')
            self.add_argument('--l1',
                              metavar = '<size>',
                              dest = 'l1',
                              type = int,
                              default = 64000,
                              help = 'L1 size in bytes\n')
            self.add_argument('--l2',
                              metavar = '<size>',
                              dest = 'l2',
                              type = int,
                              default = 1024000,
                              help = 'L2 size in bytes\n')
            self.add_argument('--l3',
                              metavar = '<size>',
                              dest = 'l3',
                              type = int,
                              default = None,
                              help = 'L3 size in bytes\n')
            self.add_argument('--randomizedMemoryScheduler',
                              action = "store_true",
                              help = 'Enable randomized memory scheduler\n')
            self.add_argument('--profileTiling', action = 'store_true', help = 'Enable tiling profiling\n')
            self.add_argument('--memAllocStrategy',
                              metavar = '<strategy>',
                              dest = 'memAllocStrategy',
                              type = str,
                              default = "MiniMalloc",
                              help = 'Memory allocation strategy: TetrisRandom, TetrisCo-Opt, MiniMalloc\n')
            self.add_argument('--searchStrategy',
                              metavar = '<strategy>',
                              dest = 'search_strategy',
                              type = str,
                              default = "random-max",
                              help = 'CP solver search strategy: random-max, max, min\n')
            self.add_argument('--plotMemAlloc',
                              action = 'store_true',
                              help = 'Plot memory allocation and save in deeployState folder\n')

        self.args = None

    def parse_args(self, args = None, namespace = None) -> argparse.Namespace:

        self.args = super().parse_args(args, namespace)

        if self.args.verbose > 2:
            coloredlogs.install(level = 'DEBUG', logger = log, fmt = DETAILED_FILE_LOG_FORMAT)
        elif self.args.verbose > 1:
            coloredlogs.install(level = 'DEBUG', logger = log, fmt = DEFAULT_FMT)
        elif self.args.verbose > 0:
            coloredlogs.install(level = 'INFO', logger = log, fmt = DEFAULT_FMT)
        else:
            coloredlogs.install(level = 'WARNING', logger = log, fmt = DEFAULT_FMT)

        return self.args


def create_config_from_args(args: argparse.Namespace,
                            platform: str,
                            simulator: str,
                            tiling: bool,
                            platform_specific_cmake_args: list | None = None) -> DeeployTestConfig:

    gen_args = []
    if args.input_type_map:
        gen_args += ["--input-type-map", *args.input_type_map]
    if args.input_offset_map:
        gen_args += ["--input-offset-map", *args.input_offset_map]
    if getattr(args, 'neureka_wmem', False):
        gen_args.append("--neureka-wmem")

    tiling_args = {}
    if tiling:
        tiling_args = dict(l1 = args.l1,
                           l2 = args.l2,
                           l3 = args.l3,
                           default_mem_level = args.defaultMemLevel,
                           double_buffer = args.doublebuffer,
                           mem_alloc_strategy = args.memAllocStrategy,
                           search_strategy = args.search_strategy,
                           profile_tiling = args.profileTiling,
                           plot_mem_alloc = args.plotMemAlloc,
                           randomized_mem_scheduler = args.randomizedMemoryScheduler)

    return create_test_config(test_dir = args.dir,
                              platform = platform,
                              simulator = simulator,
                              deeploy_test_dir = str(Path(__file__).resolve().parent.parent),
                              toolchain = args.toolchain,
                              toolchain_dir = args.toolchain_install_dir,
                              cmake_args = [*(args.cmake or []), *(platform_specific_cmake_args or [])],
                              tiling = tiling,
                              cores = getattr(args, 'cores', getattr(args, 'num_cores', None)),
                              profile_untiled = args.profile_untiled,
                              profile_microbenchmark = args.profileMicrobenchmark,
                              gen_args = gen_args,
                              verbose = args.verbose,
                              debug = args.debug,
                              **tiling_args)


def print_colored_result(result, test_name: str):

    green = '\033[92m'
    red = '\033[91m'
    reset = '\033[0m'

    if result.success and result.error_count == 0:
        print(f"\n{green}✓ Test {test_name} PASSED - No errors found{reset}")
        if result.runtime_cycles is not None:
            print(f"{green}  Runtime: {result.runtime_cycles} cycles{reset}")
    else:
        print(f"\n{red}✗ Test {test_name} FAILED - {result.error_count} errors out of {result.total_count}{reset}")
        if result.runtime_cycles is not None:
            print(f"{red}  Runtime: {result.runtime_cycles} cycles{reset}")


def print_configuration(config: DeeployTestConfig):

    cyan = '\033[96m'
    bold = '\033[1m'
    reset = '\033[0m'

    print(f"\n{bold}{cyan}═══════════════════════════════════════════════════════════════{reset}")
    print(f"{bold}{cyan}                    Deeploy Test Configuration                 {reset}")
    print(f"{bold}{cyan}═══════════════════════════════════════════════════════════════{reset}\n")

    print(f"{bold}Test Configuration:{reset}")
    print(f"  Test Name           : {config.test_name}")
    print(f"  Test Directory      : {config.test_dir}")
    print(f"  Generation Directory: {config.gen_dir}")
    print(f"  Build Directory     : {config.build_dir}")

    print(f"\n{bold}Platform Configuration:{reset}")
    print(f"  Platform            : {config.platform}")
    print(f"  Simulator           : {config.simulator}")
    print(f"  Tiling Enabled      : {'Yes' if config.tiling else 'No'}")

    print(f"\n{bold}Build Configuration:{reset}")
    print(f"  Toolchain           : {config.toolchain}")
    if config.toolchain_install_dir:
        print(f"  Toolchain Directory : {config.toolchain_install_dir}")
    if config.cmake_args:
        print(f"  CMake Arguments     : {' '.join(config.cmake_args)}")

    print(f"\n{bold}Runtime Configuration:{reset}")
    print(f"  Verbosity Level     : {config.verbose}")
    print(f"  Debug Mode          : {'Enabled' if config.debug else 'Disabled'}")
    if config.gen_args:
        print(f"  Generation Arguments: {' '.join(config.gen_args)}")

    print(f"\n{bold}{cyan}═══════════════════════════════════════════════════════════════{reset}\n")


def main(default_platform: str | None = None,
         default_simulator: str | None = None,
         tiling_enabled: bool = False,
         platform_specific_cmake_args: list | None = None,
         parsed_args: argparse.Namespace | None = None,
         parser_setup_callback = None):
    """
    Main entry point for Deeploy test runners.

    Args:
        default_platform: Default platform if not specified via -p
        default_simulator: Default simulator if not specified via -s
        tiling_enabled: Whether tiling is enabled
        platform_specific_cmake_args: Additional CMake arguments for platform-specific configurations
        parsed_args: Pre-parsed arguments (if None, will parse from sys.argv)
        parser_setup_callback: Optional callback to configure parser before parsing (receives parser as arg)
    """

    if parsed_args is None:
        # Make -p optional if default_platform is provided
        parser = DeeployRunnerArgumentParser(tiling_arguments = tiling_enabled,
                                             platform_required = (default_platform is None))

        # Allow platform-specific runners to add their own arguments
        if parser_setup_callback:
            parser_setup_callback(parser)

        args = parser.parse_args()
    else:
        args = parsed_args

    platform_map = {
        "generic": "Generic",
        "qemu-arm": "QEMU-ARM",
        "mempool": "MemPool",
        "siracusa": "Siracusa",
        "siracusa_w_neureka": "Siracusa_w_neureka",
        "snitch": "Snitch",
        "chimera": "Chimera",
        "softhier": "SoftHier",
        "xdna2": "XDNA2",
        "xheep": "Xheep"
    }

    if args.platform:
        platform = platform_map.get(args.platform.lower(), args.platform)
    else:
        platform = default_platform

    # Validate platform if default is provided
    if default_platform and args.platform:
        normalized_specified = platform_map.get(args.platform.lower(), args.platform)
        if normalized_specified != default_platform:
            red = '\033[91m'
            bold = '\033[1m'
            reset = '\033[0m'
            print(f"\n{red}{bold}ERROR: Platform mismatch!{reset}", file = sys.stderr)
            print(f"{red}This runner is designed for the '{default_platform}' platform.{reset}", file = sys.stderr)
            print(f"{red}You specified platform: '{args.platform}' (normalized to '{normalized_specified}'){reset}\n",
                  file = sys.stderr)
            print(f"Please use one of the following options:", file = sys.stderr)
            print(f"  1. Remove the '-p {args.platform}' argument to use the default platform", file = sys.stderr)
            print(f"  2. Use the correct platform-specific runner script for '{normalized_specified}'",
                  file = sys.stderr)
            sys.exit(1)

    simulator = args.simulator if args.simulator else default_simulator

    if platform is None:
        print("Error: Platform must be specified with -p or provided as default", file = sys.stderr)
        sys.exit(1)

    if simulator is None:
        simulator_map = {
            "Generic": "host",
            "QEMU-ARM": "qemu",
            "MemPool": "banshee",
            "Siracusa": "gvsoc",
            "Siracusa_w_neureka": "gvsoc",
            "Snitch": "gvsoc",
            "Chimera": "gvsoc",
            "SoftHier": "gvsoc",
        }
        simulator = simulator_map.get(platform, "host")
        log.info(f"No simulator specified, using default for {platform}: {simulator}")

    # Extract platform-specific CMake args from parsed args if available
    if platform_specific_cmake_args is None:
        platform_specific_cmake_args = []
    # Check for platform-specific arguments in args object and build CMake args
    if hasattr(args, 'num_threads'):
        platform_specific_cmake_args.append(f"-Dnum_threads={args.num_threads}")

    if hasattr(args, 'powerMeasurement') and args.powerMeasurement:
        platform_specific_cmake_args.append("-DPOWER_MEASUREMENT=ON")

    if platform == 'GAP9':
        platform_specific_cmake_args.append("-D SIMULATOR=" + simulator)

    config = create_config_from_args(args, platform, simulator, tiling_enabled, platform_specific_cmake_args)

    print_configuration(config)

    try:
        result = run_complete_test(config, skipgen = args.skipgen, skipsim = args.skipsim)

        print_colored_result(result, config.test_name)

        return 0 if result.success else 1

    except Exception as e:
        red = '\033[91m'
        reset = '\033[0m'
        print(f"\n{red}✗ Test {config.test_name} FAILED with exception: {e}{reset}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
