# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Generating several networks in one Python process must not leak state between them.

Each case generates a sequence of networks in a single process and compares the code of every network with the code
generated for it alone, in a process of its own.
"""

import multiprocessing
import runpy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.deeploy_internal

DEEPLOY_TEST_DIR = Path(__file__).parents[2]

TILED = "generate_network.py"

# A network is a test directory and the arguments of the generation script.
Network = tuple[str, list[str]]


def _siracusa_tiled(test: str, l1: int) -> Network:
    return test, ["-p", "Siracusa", "--tiled", f"--l1={l1}", "--defaultMemLevel=L2"]


# Sequence to networks to generate in a row
SEQUENCES = {
    "Siracusa-tiled-Mul": (TILED, [
        _siracusa_tiled("Kernels/Integer/Mul/ScalarConst", 1000),
        _siracusa_tiled("Kernels/FP32/Mul/ScalarA", 1000),
    ]),
    "Siracusa-tiled-Pad": (TILED, [
        _siracusa_tiled("Kernels/Integer/Pad/PaddingTail_2D", 1470),
        _siracusa_tiled("Kernels/FP32/Pad2D/PaddingTail", 5900),
    ]),
}


def _generate(script: str, network: Network, dumpdir: str) -> dict[str, str]:
    """Run a generation script in this process and return the C files it generated, keyed by file name."""
    test, script_args = network
    sys.path.insert(0, str(DEEPLOY_TEST_DIR))
    sys.argv = [script, "-t", str(DEEPLOY_TEST_DIR / "Tests" / test), "-d", dumpdir, *script_args]
    try:
        runpy.run_path(str(DEEPLOY_TEST_DIR / script), run_name = "__main__")
    except SystemExit as exit:
        assert not exit.code, f"{script} exited with {exit.code} for {test}"
    return {path.name: path.read_text() for path in sorted(Path(dumpdir).glob("*.[ch]"))}


def _fresh_process() -> ProcessPoolExecutor:
    """A single worker with a new interpreter, which has none of the state of this process."""
    return ProcessPoolExecutor(max_workers = 1, mp_context = multiprocessing.get_context("spawn"))


@pytest.mark.parametrize("script, networks", SEQUENCES.values(), ids = SEQUENCES.keys())
def test_networks_generated_in_one_process_are_isolated(script, networks, tmp_path):
    with _fresh_process() as process:
        # Submitted one at a time, so the same worker generates the networks in a row.
        shared = [
            process.submit(_generate, script, network, str(tmp_path / f"shared_{i}")).result()
            for i, network in enumerate(networks)
        ]

    for i, network in enumerate(networks):
        with _fresh_process() as process:
            alone = process.submit(_generate, script, network, str(tmp_path / f"alone_{i}")).result()

        assert alone, f"No code was generated for {network[0]}"
        earlier = [test for test, _ in networks[:i]]
        for name, code in alone.items():
            assert shared[i][name] == code, f"{name} of {network[0]} changes when it is generated after {earlier}"
