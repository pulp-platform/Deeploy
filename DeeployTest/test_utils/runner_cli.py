# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import codecs
import os
from pathlib import Path

import coloredlogs
import platforms

from deeploy.logging import DEFAULT_FMT
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.logging import DETAILED_FILE_LOG_FORMAT

from .core import DeeployTestConfig, run_complete_test
from .platform_mapping import get_harness_platform
from .pytest_runner import create_test_config

_PLATFORM_NAMES = {name.lower(): name for package in platforms.PACKAGES for name in package.NAMES}


def cmake_str(arg_str):
    return "-D" + codecs.decode(str(arg_str), 'unicode_escape')


def _platform_name(name: str) -> str:
    return _PLATFORM_NAMES.get(name.lower(), name)


class _ArgumentDefaultMetavarTypeFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.MetavarTypeHelpFormatter):

    def __init__(self, prog: str, indent_increment: int = 2, max_help_position: int = 100, width = None) -> None:
        super().__init__(prog, indent_increment, max_help_position, width)


class DeeployRunnerArgumentParser(argparse.ArgumentParser):

    def __init__(self, tiling_arguments: bool, description: str | None = None, allow_extra_args: bool = False):
        if description is None:
            description = "Deeploy Code Generation and Test Utility."
        super().__init__(description = description, formatter_class = _ArgumentDefaultMetavarTypeFormatter)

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
                          type = _platform_name,
                          choices = tuple(_PLATFORM_NAMES.values()),
                          required = True,
                          default = None,
                          help = f"Target platform: {', '.join(_PLATFORM_NAMES.values())}. "
                          "With -h, also lists the platform's options\n")
        self.add_argument('--tiled',
                          dest = 'tiled',
                          action = 'store_true',
                          default = False,
                          help = 'Tile the network; platforms that only run tiled always do\n')
        self.add_argument('-s',
                          metavar = '<simulator>',
                          dest = 'simulator',
                          type = str,
                          default = None,
                          help = 'Simulator to use: gvsoc, banshee, qemu, vsim, host, none — '
                          'or "board" to flash and run on the physical target, where supported\n')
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
                          help = 'Enable untiled profiling, on platforms that support it\n')
        self.add_argument('--profileMicrobenchmark',
                          '--profile-microbenchmark',
                          dest = 'profileMicrobenchmark',
                          action = 'store_true',
                          default = False,
                          help = 'Wrap each layer with a perf-counter microbenchmark, on platforms that support it\n')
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
                            platform_specific_cmake_args: list | None = None,
                            platform_specific_gen_args: list | None = None) -> DeeployTestConfig:

    gen_args = []
    if args.input_type_map:
        gen_args += ["--input-type-map", *args.input_type_map]
    if args.input_offset_map:
        gen_args += ["--input-offset-map", *args.input_offset_map]
    gen_args += platform_specific_gen_args or []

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
                              cores = getattr(args, 'cores', None),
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


def main() -> int:
    """Run the test given with ``-t`` on the platform given with ``-p``.

    The platform's harness entry gives the default simulator, whether
    the network is tiled, and the platform's own options.
    """
    pre_parser = argparse.ArgumentParser(add_help = False)
    pre_parser.add_argument('-p', dest = 'platform', type = _platform_name)
    pre_parser.add_argument('--tiled', action = 'store_true')
    known, _ = pre_parser.parse_known_args()

    entry = get_harness_platform(known.platform) if known.platform in _PLATFORM_NAMES.values() else None
    tiled = known.tiled or (entry is not None and not entry.runner_untiled)

    parser = DeeployRunnerArgumentParser(tiling_arguments = tiled)
    if entry is not None:
        if tiled and not entry.runner_tiled:
            parser.error(f"platform {known.platform} does not run tiled")
        parser.set_defaults(simulator = entry.runner_simulator)
        if entry.add_runner_args is not None:
            entry.add_runner_args(parser)

    args = parser.parse_args()

    cmake_args = entry.runner_cmake_args(args) if entry.runner_cmake_args is not None else []
    gen_args = entry.runner_gen_args(args) if entry.runner_gen_args is not None else []
    config = create_config_from_args(args, args.platform, args.simulator, tiled, cmake_args, gen_args)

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
