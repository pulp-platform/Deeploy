#!/usr/bin/env python

# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from setuptools import find_namespace_packages, find_packages, setup

KERNELS = "stdlib_kernels"

setup(
    packages = find_packages(include = ["deeploy*"]) \
                + ["deeploy.stdlib.kernels"] \
                + [f"deeploy.stdlib.kernels.{p}" for p in find_namespace_packages(where = KERNELS)],
    package_dir = {"deeploy.stdlib.kernels": KERNELS},
    package_data = {"deeploy.stdlib.kernels": ["CMakeLists.txt", "inc/**/*.h", "src/**/*.c"]},
)
