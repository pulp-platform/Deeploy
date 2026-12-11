# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Platforms that describe themselves with a PlatformPlugin.

The harness looks these platforms up here instead of naming their
classes. This is the only harness module that imports them.
"""

from deeploy import DeploymentPlatform
from deeploy.plugins import PlatformPlugin
from deeploy.targets.cortexm.plugin import PLATFORM as CORTEXM

_PLUGINS = {plugin.name: plugin for plugin in (CORTEXM,)}


def get_platform_plugin(name: str) -> PlatformPlugin | None:
    """Return the plugin named ``name``, or None."""
    return _PLUGINS.get(name)


def find_platform_plugin(platform: DeploymentPlatform) -> PlatformPlugin | None:
    """Return the plugin that handles ``platform``, or None."""
    return next((plugin for plugin in _PLUGINS.values() if plugin.handles(platform)), None)
