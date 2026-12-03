# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for platform plugin discovery (deeploy.plugins)."""

import sys
import types
from importlib.metadata import EntryPoint

import pytest

from deeploy import plugins
from deeploy.deeploy_types import DeploymentPlatform, NetworkDeployer

pytestmark = pytest.mark.deeploy_internal

_MODULE = "_deeploy_test_fake_plugins"


class _FakePlatform(DeploymentPlatform):

    def __init__(self):
        pass


def _unused_deployer(**kwargs) -> NetworkDeployer:
    """Never called: these tests check discovery, not deployment."""
    raise AssertionError("discovery tests must not build a deployer")


def _make_plugin(name: str, api_version: int = plugins.API_VERSION) -> plugins.PlatformPlugin:
    return plugins.PlatformPlugin(name = name,
                                  platform_types = (_FakePlatform,),
                                  make_platform = _FakePlatform,
                                  make_deployer = _unused_deployer,
                                  default_optimizer = None,
                                  default_channels_first = False,
                                  sign_prop = True,
                                  api_version = api_version)


@pytest.fixture
def fake_entry_points(monkeypatch):
    """Install fake plugin objects and point the entry points at them.

    A real platform declares ``"package.module:ATTR"`` in its
    ``pyproject.toml``; ``EntryPoint.load()`` imports that module and
    returns the attribute. Here the module is built in memory, so the
    real loading path runs without installing any package. monkeypatch
    undoes every change when the test ends.
    """
    # One object per case the loader must handle.
    module = types.ModuleType(_MODULE)
    module.GOOD = _make_plugin("good")  # valid: loads
    # API version mismatch: RuntimeError
    module.OLD = _make_plugin("old", api_version = plugins.API_VERSION + 1)
    # registered as "misnamed" but named "other": ValueError
    module.MISNAMED = _make_plugin("other")
    module.NOT_A_PLUGIN = object()  # not a PlatformPlugin: TypeError
    # Imports of _MODULE now find the fake module, not one on disk.
    monkeypatch.setitem(sys.modules, _MODULE, module)

    # What an installed platform's pyproject.toml would declare: entry-point name -> "module:attribute".
    eps = [
        EntryPoint("good", f"{_MODULE}:GOOD", plugins.ENTRY_POINT_GROUP),
        EntryPoint("old", f"{_MODULE}:OLD", plugins.ENTRY_POINT_GROUP),
        EntryPoint("misnamed", f"{_MODULE}:MISNAMED", plugins.ENTRY_POINT_GROUP),
        EntryPoint("broken", f"{_MODULE}:NOT_A_PLUGIN", plugins.ENTRY_POINT_GROUP),
    ]
    # deeploy.plugins sees only these four, not the platforms installed in the environment
    monkeypatch.setattr(plugins, "entry_points", lambda group: [ep for ep in eps if ep.group == group])
    # get_platform_plugin caches its results: start and end each test with an empty cache.
    plugins.get_platform_plugin.cache_clear()
    yield module
    plugins.get_platform_plugin.cache_clear()


def test_available_platforms(fake_entry_points):
    assert plugins.available_platforms() == ("broken", "good", "misnamed", "old")


def test_get_platform_plugin(fake_entry_points):
    assert plugins.get_platform_plugin("good") is fake_entry_points.GOOD
    assert plugins.get_platform_plugin("missing") is None


def test_rejects_api_version_mismatch(fake_entry_points):
    with pytest.raises(RuntimeError, match = "plugin API"):
        plugins.get_platform_plugin("old")


def test_rejects_name_mismatch(fake_entry_points):
    with pytest.raises(ValueError, match = "named 'other'"):
        plugins.get_platform_plugin("misnamed")


def test_rejects_non_plugin(fake_entry_points):
    with pytest.raises(TypeError, match = "not a PlatformPlugin"):
        plugins.get_platform_plugin("broken")


def test_handles():
    plugin = _make_plugin("good")
    assert plugin.handles(_FakePlatform())
    assert not plugin.handles(object())
