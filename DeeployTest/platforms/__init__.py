# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Platform test files.

One subpackage per test platform. Its ``__init__`` lists the
platform's suites, markers and command-line names; its ``harness``
module tells the test harness how to deploy on the platform; ``app``
is its C test app.
"""

import importlib
import pkgutil
from pathlib import Path
from types import ModuleType

PACKAGES = [
    importlib.import_module(f"{__name__}.{module.name}") for module in pkgutil.iter_modules(__path__) if module.ispkg
]
SUITES = [suite for package in PACKAGES for suite in package.SUITES]
MARKERS = {marker: text for package in PACKAGES for marker, text in package.MARKERS.items()}


def package_for(name: str) -> ModuleType:
    """Return the subpackage of the platform called ``name``."""
    for package in PACKAGES:
        if name in package.NAMES:
            return package
    raise RuntimeError(f"Deployment platform {name} is not implemented")


def app_dir(name: str) -> Path:
    """Return the C test app folder of the platform called ``name``."""
    return Path(package_for(name).__file__).parent / "app"
