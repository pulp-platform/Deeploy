# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Description of a platform for the test harness.

A platform describes itself with a :class:`PlatformPlugin`, so the
harness builds its platform and deployer without naming its classes.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from deeploy.ir.deployment import DeploymentPlatform, NetworkDeployer
from deeploy.ir.optimizers import TopologyOptimizer

__all__ = ["PlatformPlugin"]

DeployerFactory = Callable[..., NetworkDeployer]
"""Builds the platform's deployer.

Called with the keyword arguments ``graph``, ``platform``,
``input_types``, ``lowering_optimizer``, ``scheduler``, ``name``,
``default_channels_first``, ``deeploy_state_dir`` and
``input_offsets``.
"""


@dataclass(frozen = True)
class PlatformPlugin:
    """What the test harness needs to know about a platform.

    Parameters
    ----------
    name : str
        Platform name used on the command line (e.g. ``QEMU-ARM``).
    platform_types : tuple[type[DeploymentPlatform], ...]
        Platform classes (including memory-aware wrappers) this
        plugin handles.
    make_platform : Callable[[], DeploymentPlatform]
        Builds a default platform instance.
    make_deployer : DeployerFactory
        Builds the deployer for a platform instance.
    default_optimizer : TopologyOptimizer
        Lowering optimizer used when the caller gives none.
    default_channels_first : bool
        Data layout used when the caller gives none.
    sign_prop : bool
        Whether the platform's deployer propagates signedness (input
        offsets).
    emulate_cmsis_requant : bool
        Whether tests must emulate CMSIS requantization to match the
        golden outputs. False only for platforms that implement it
        natively.
    cmake_dir : Path | None
        Directory holding the platform's ``platform.cmake``, which the
        top-level ``CMakeLists.txt`` includes to set the toolchain,
        call ``project()`` and add the platform's libraries. It may set
        ``DEEPLOY_PLATFORM_TEST_DIR`` to the test application.
    """

    name: str
    platform_types: tuple[type[DeploymentPlatform], ...]
    make_platform: Callable[[], DeploymentPlatform]
    make_deployer: DeployerFactory
    default_optimizer: TopologyOptimizer
    default_channels_first: bool
    sign_prop: bool
    emulate_cmsis_requant: bool = True
    cmake_dir: Path | None = None

    def handles(self, platform: DeploymentPlatform) -> bool:
        """Return whether ``platform`` is one of this plugin's types."""
        return isinstance(platform, self.platform_types)
