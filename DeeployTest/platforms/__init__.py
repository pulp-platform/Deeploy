# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Platform test files.

One subpackage per ``deeploy.targets`` package, with the target's
test suites and C test app.
"""

import importlib
import pkgutil

PACKAGES = [
    importlib.import_module(f"{__name__}.{module.name}") for module in pkgutil.iter_modules(__path__) if module.ispkg
]
SUITES = [suite for package in PACKAGES for suite in package.SUITES]
