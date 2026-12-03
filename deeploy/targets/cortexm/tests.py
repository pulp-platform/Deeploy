# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Test manifest of the Cortex-M (QEMU-ARM) platform.

Registered in the ``deeploy.platform_tests`` entry points. The test
harness builds the pytest cases from it; the paths are relative to
``DeeployTest/Tests``.
"""

TESTS = {
    "marker": "cortexm",
    "simulator": "qemu",
    "kernel_tests": [
        "Kernels/Integer/Add/Regular",
        "Kernels/Integer/Add/MultIO",
        "Kernels/Integer/Pad/Regular_1D",
        "Kernels/Integer/Pad/Regular_2D",
        "Kernels/Integer/MatMul/Regular",
        "Kernels/Integer/MatMul/Add",
        "Kernels/Integer/MaxPool/Regular_2D",
        "Kernels/Integer/Conv/Regular_2D_RQ",
        "Kernels/Integer/ReduceSum",
        "Kernels/Integer/ReduceMean",
        "Kernels/Integer/Slice",
    ],
    "model_tests": [
        "Models/CNN_Linear2",
        "Models/WaveFormer",
    ],
}
