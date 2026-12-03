# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Test manifests that platform plugins register for the test harness.

A platform declares its tests in the ``deeploy.platform_tests``
entry-point group, under the same name as its ``deeploy.platforms``
entry point. The value points to plain data:

.. code-block:: python

    TESTS = {
        "marker": "cortexm",       # pytest marker of the platform
        "simulator": "qemu",       # simulator passed to the runner
        "kernel_tests": [...],     # paths below DeeployTest/Tests
        "model_tests": [...],
    }

The manifest is kept out of :mod:`deeploy.plugins`, so the compiler's
plugin API carries no test-suite data.
"""

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import entry_points

ENTRY_POINT_GROUP = "deeploy.platform_tests"


@dataclass(frozen = True)
class PlatformTests:
    """The validated test manifest of one platform."""

    platform: str
    marker: str
    simulator: str
    kernel_tests: tuple[str, ...] = ()
    model_tests: tuple[str, ...] = ()


def _parse(platform: str, data: object) -> PlatformTests:
    if not isinstance(data, dict):
        raise TypeError(f"Test manifest of '{platform}' is not a dict")
    unknown = set(data) - {"marker", "simulator", "kernel_tests", "model_tests"}
    if unknown:
        raise ValueError(f"Test manifest of '{platform}' has unknown keys {sorted(unknown)}")
    return PlatformTests(platform = platform,
                         marker = data["marker"],
                         simulator = data["simulator"],
                         kernel_tests = tuple(data.get("kernel_tests", ())),
                         model_tests = tuple(data.get("model_tests", ())))


@lru_cache(maxsize = None)
def platform_tests() -> tuple[PlatformTests, ...]:
    """The test manifests of all installed platforms, sorted by name."""
    eps = sorted(entry_points(group = ENTRY_POINT_GROUP), key = lambda ep: ep.name)
    return tuple(_parse(ep.name, ep.load()) for ep in eps)
