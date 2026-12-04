# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Discovery of Deeploy platform plugins.

A platform advertises itself through the ``deeploy.platforms``
entry-point group. The entry-point name is the platform name used on
the command line (e.g. ``QEMU-ARM``) and its value points to a
:class:`PlatformPlugin`:

.. code-block:: toml

    [project.entry-points."deeploy.platforms"]
    QEMU-ARM = "deeploy.targets.cortexm.plugin:PLATFORM"

Only the selected platform is imported. Core never names a platform.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path

from deeploy.deeploy_types import DeploymentPlatform, NetworkDeployer, TopologyOptimizer

API_VERSION = 1
ENTRY_POINT_GROUP = "deeploy.platforms"

DeployerFactory = Callable[..., NetworkDeployer]
"""Builds the platform's deployer.

Called with the keyword arguments ``graph``, ``platform``,
``input_types``, ``lowering_optimizer``, ``scheduler``, ``name``,
``default_channels_first``, ``deeploy_state_dir`` and
``input_offsets``.
"""


@dataclass(frozen = True)
class PlatformPlugin:
    """What core and the test harness need to know about a platform.

    Parameters
    ----------
    name : str
        Platform name, equal to the entry-point name.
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
    api_version : int
        Plugin API version the platform was written against.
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
    api_version: int = API_VERSION

    def handles(self, platform: DeploymentPlatform) -> bool:
        """Return whether ``platform`` is one of this plugin's types."""
        return isinstance(platform, self.platform_types)


def _entry_points() -> dict[str, EntryPoint]:
    return {ep.name: ep for ep in entry_points(group = ENTRY_POINT_GROUP)}


def _load(entry_point: EntryPoint) -> PlatformPlugin:
    plugin = entry_point.load()
    if not isinstance(plugin, PlatformPlugin):
        raise TypeError(f"Entry point '{entry_point.name}' ({entry_point.value}) is not a PlatformPlugin")
    if plugin.name != entry_point.name:
        raise ValueError(f"Entry point '{entry_point.name}' points to plugin named '{plugin.name}'")
    if plugin.api_version != API_VERSION:
        raise RuntimeError(f"Platform '{plugin.name}' targets plugin API v{plugin.api_version}, "
                           f"this Deeploy provides v{API_VERSION}")
    return plugin


def available_platforms() -> tuple[str, ...]:
    """Names of the installed platform plugins; none is imported."""
    return tuple(sorted(_entry_points()))


@lru_cache(maxsize = None)
def get_platform_plugin(name: str) -> PlatformPlugin | None:
    """Load the plugin registered under ``name``, or None if none is."""
    entry_point = _entry_points().get(name)
    return None if entry_point is None else _load(entry_point)


def find_platform_plugin(platform: DeploymentPlatform) -> PlatformPlugin | None:
    """Return the plugin that handles ``platform``, or None.

    Loads every installed plugin.
    """
    for name in available_platforms():
        plugin = get_platform_plugin(name)
        if plugin.handles(platform):
            return plugin
    return None
