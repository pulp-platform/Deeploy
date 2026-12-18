# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Platform test suites.

A suite is a group of tests that run on one platform with one
configuration, e.g. Siracusa's tiled kernels in L2 with single
buffering. Each platform lists its suites in the ``SUITES`` of its
``platforms/<platform>`` package; ``test_platforms.py`` turns every
suite into one test function.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import pytest


@dataclass(frozen = True)
class PlatformSuite:
    """Tests that share a platform and a configuration.

    Parameters
    ----------
    marker : str
        Platform marker, e.g. ``"siracusa_tiled"``.
    kind : str
        ``"kernels"`` or ``"models"``.
    platform : str
        Platform name for code generation and CMake.
    simulator : str
        Simulator that runs the test binary.
    tests : Sequence[str] or Mapping[str, Sequence[int]]
        Untiled suites: test names. Tiled suites: each test name
        with the L1 sizes to test it with.
    cores : int, optional
        Number of cores.
    cmake_args : tuple of str
        CMake arguments added to those given with ``--cmake-args``.
    toolchain_dir : str, optional
        Replaces the ``--toolchain-install-dir`` option.
    mem_level : str, optional
        Default memory level of a tiled suite (``"L2"`` or
        ``"L3"``); None for an untiled suite.
    double_buffer : bool
        Tiled suites: use double buffering.
    l2 : int
        Tiled suites: L2 size in bytes.
    variant : str, optional
        Extra marker, also appended to the test and config names,
        e.g. ``"wmem"``.
    gen_args : tuple of str
        Extra arguments for code generation.
    """

    marker: str
    kind: str
    platform: str
    simulator: Literal['gvsoc', 'banshee', 'qemu', 'vsim', 'vsim.gui', 'verilator', 'host', 'board', 'none']
    tests: Sequence[str] | Mapping[str, Sequence[int]]
    cores: int | None = None
    cmake_args: tuple[str, ...] = ()
    toolchain_dir: str | None = None
    mem_level: str | None = None
    double_buffer: bool = False
    l2: int = 1024000
    variant: str | None = None
    gen_args: tuple[str, ...] = ()

    @property
    def tiled(self) -> bool:
        return self.mem_level is not None

    @property
    def _tiling_tags(self) -> list[str]:
        if not self.tiled:
            return []
        return [self.mem_level, "doublebuffer" if self.double_buffer else "singlebuffer"]

    @property
    def markers(self) -> list[str]:
        markers = [self.marker, self.kind, *(tag.lower() for tag in self._tiling_tags)]
        if self.variant:
            markers.append(self.variant)
        return markers

    @property
    def name(self) -> str:
        """Test function name, e.g. ``test_gap9_models``."""
        return "test_" + "_".join(self.markers)

    def params(self) -> list:
        """Return one ``pytest.param(test_name, l1)`` per test."""
        if not self.tiled:
            return [pytest.param(test, None, id = test) for test in self.tests]
        config = "-".join([*self._tiling_tags, *([self.variant] if self.variant else [])])
        return [
            pytest.param(test, l1, id = f"{test}-{l1}-{config}")
            for test, l1_sizes in self.tests.items()
            for l1 in l1_sizes
        ]
