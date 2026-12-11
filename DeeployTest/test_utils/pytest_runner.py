# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
from typing import Literal

from .core import DeeployTestConfig, build_binary, configure_cmake, get_test_paths, run_complete_test, run_simulation

__all__ = [
    'get_worker_id',
    'create_test_config',
    'run_and_assert_test',
    'build_binary',
    'configure_cmake',
    'run_simulation',
]


def get_worker_id() -> str:
    """
    Get the pytest-xdist worker ID for parallel test execution.

    Returns:
        Worker ID string (e.g., 'gw0', 'gw1', 'master' for non-parallel)
    """
    return os.environ.get("PYTEST_XDIST_WORKER", "master")


def create_test_config(
    test_dir: str,
    platform: str,
    simulator: Literal['gvsoc', 'banshee', 'qemu', 'vsim', 'vsim.gui', 'verilator', 'host', 'board', 'none'],
    deeploy_test_dir: str,
    toolchain: str,
    toolchain_dir: str | None,
    cmake_args: list[str],
    tiling: bool = False,
    cores: int | None = None,
    l1: int | None = None,
    l2: int = 1024000,
    l3: int | None = None,
    default_mem_level: str = "L2",
    double_buffer: bool = False,
    mem_alloc_strategy: str = "MiniMalloc",
    search_strategy: str = "random-max",
    profile_tiling: bool = False,
    profile_microbenchmark: bool = False,
    plot_mem_alloc: bool = False,
    randomized_mem_scheduler: bool = False,
    profile_untiled: bool = False,
    gen_args: list[str] | None = None,
    verbose: int = 0,
    debug: bool = False,
) -> DeeployTestConfig:

    gen_dir, test_dir_abs, test_name_clean = get_test_paths(test_dir, platform, base_dir = deeploy_test_dir)

    worker_id = get_worker_id()

    if worker_id == "master":
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / "build_master")
    else:
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / f"build_{worker_id}")
        # Parametrizations of the same test (e.g. different L1 sizes) share the same gen_dir. Under
        # pytest-xdist they can run concurrently on different workers, and one worker regenerating
        # Network.c while another compiles/objdumps it corrupts the build. Isolate gen_dir per worker.
        gen_root = Path(deeploy_test_dir) / f"TEST_{platform.upper()}"
        gen_dir = str(gen_root / f"gen_{worker_id}" / Path(gen_dir).relative_to(gen_root))

    cmake_args_list = list(cmake_args) if cmake_args else []
    if cores is not None:
        cmake_args_list.append(f"NUM_CORES={cores}")

    gen_args_list = list(gen_args) if gen_args else []

    if cores is not None and platform in ["Siracusa", "Siracusa_w_neureka", "GAP9"]:
        gen_args_list.append(f"--cores={cores}")

    if tiling:
        if l1 is not None:
            gen_args_list.append(f"--l1={l1}")
        if l2 != 1024000:
            gen_args_list.append(f"--l2={l2}")
        if l3 is not None:
            gen_args_list.append(f"--l3={l3}")
        if default_mem_level != "L2":
            gen_args_list.append(f"--defaultMemLevel={default_mem_level}")
        if double_buffer:
            gen_args_list.append("--doublebuffer")
        if mem_alloc_strategy != "MiniMalloc":
            gen_args_list.append(f"--memAllocStrategy={mem_alloc_strategy}")
        if search_strategy != "random-max":
            gen_args_list.append(f"--searchStrategy={search_strategy}")
        if profile_tiling:
            gen_args_list.append("--profileTiling")
        if plot_mem_alloc:
            gen_args_list.append("--plotMemAlloc")
        if randomized_mem_scheduler:
            gen_args_list.append("--randomizedMemoryScheduler")

    if profile_untiled and not tiling:
        gen_args_list.append("--profileUntiled")
    if profile_microbenchmark:
        gen_args_list.append("--profileMicrobenchmark")

    config = DeeployTestConfig(
        test_name = test_name_clean,
        test_dir = test_dir_abs,
        platform = platform,
        simulator = simulator,
        tiling = tiling,
        gen_dir = gen_dir,
        build_dir = build_dir,
        toolchain = toolchain,
        toolchain_install_dir = toolchain_dir,
        cmake_args = cmake_args_list,
        gen_args = gen_args_list,
        verbose = verbose,
        debug = debug,
    )

    return config


def run_and_assert_test(test_name: str, config: DeeployTestConfig, skipgen: bool, skipsim: bool) -> None:
    """
    Shared helper function to run a test and assert its results.

    Raises:
        AssertionError: If test fails or has errors
    """
    result = run_complete_test(config, skipgen = skipgen, skipsim = skipsim)

    assert result.success, (f"Test {test_name} failed with {result.error_count} errors out of {result.total_count}\n"
                            f"Output:\n{result.stdout}")

    if result.error_count >= 0:
        assert result.error_count == 0, (f"Found {result.error_count} errors out of {result.total_count} tests")
