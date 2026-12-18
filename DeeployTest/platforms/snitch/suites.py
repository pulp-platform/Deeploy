# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Test configuration for Snitch platform."""

from test_utils.platform_suites import PlatformSuite

# Snitch platform supports gvsoc, banshee, vsim simulators
# Default configuration: 9 cores

DEFAULT_NUM_CORES = 9

KERNEL_TESTS = [
    "Kernels/FP32/Add/Regular",
    "Kernels/FP32/Add/Scalar",
    "Kernels/FP32/Div/Regular",
    "Kernels/FP32/Div/Scalar",
    "Kernels/FP32/Hardswish",
    "Kernels/FP32/MatMul",
    "Kernels/FP32/Mul/Regular",
    "Kernels/FP32/Mul/Scalar",
    "Kernels/FP32/RMSNorm/single_fused_op",
    "Kernels/FP32/Softmax/Regular",
    "Kernels/Integer/Add/Large",
    "Kernels/Integer/Add/Regular",
    "Kernels/Integer/Softmax/Large",
    "Kernels/Integer/Softmax/Regular",
    "Kernels/Integer/MatMul/Regular",
    "Kernels/Integer/iNoNorm",
    "Kernels/Integer/GEMM/Regular_RQPerRow",
    "Kernels/Integer/Add/Regular_RQ",
    "Kernels/Integer/GEMM/TransB_RQ",
]

MODEL_TESTS = [
    "Models/microLlama/FP32/microLlama1",
]

_CMAKE_ARGS = (f"NUM_CORES={DEFAULT_NUM_CORES}",)

SUITES = [
    PlatformSuite("snitch", "kernels", "Snitch", "gvsoc", KERNEL_TESTS, cmake_args = _CMAKE_ARGS),
    PlatformSuite("snitch", "models", "Snitch", "gvsoc", MODEL_TESTS, cmake_args = _CMAKE_ARGS),
]
