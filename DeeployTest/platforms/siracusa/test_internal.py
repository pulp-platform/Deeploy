# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Internal tests that need Siracusa: tiling and the PULP bindings."""

import subprocess

import pytest

pytestmark = pytest.mark.deeploy_internal


class TestMemoryAllocation:
    """Test memory allocation strategies and constraints."""

    def test_minimalloc_sufficient_memory(self, deeploy_test_dir):
        """Test MiniMalloc strategy with sufficient L2 memory."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "generate_network.py"),
            "--tiled",
            "-t",
            "Tests/Models/CCT/FP32/CCT_1_16_16_8",
            "-p",
            "Siracusa",
            "--defaultMemLevel=L2",
            "--l1=64000",
            "--l2=75000",
            "--memAllocStrategy=MiniMalloc",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Memory allocation test (MiniMalloc, L2=75000) failed\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")

    def test_minimalloc_insufficient_memory(self, deeploy_test_dir):
        """Test that MiniMalloc correctly fails with insufficient L2 memory."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "generate_network.py"),
            "--tiled",
            "-t",
            "Tests/Models/CCT/FP32/CCT_1_16_16_8",
            "-p",
            "Siracusa",
            "--defaultMemLevel=L2",
            "--l1=64000",
            "--l2=45000",
            "--memAllocStrategy=MiniMalloc",
            "--shouldFail",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (
            f"Memory allocation test (MiniMalloc should fail, L2=45000) did not behave as expected\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}")

    def test_tetrisrandom_sufficient_memory(self, deeploy_test_dir):
        """Test TetrisRandom strategy with sufficient L2 memory."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "generate_network.py"),
            "--tiled",
            "-t",
            "Tests/Models/CCT/FP32/CCT_1_16_16_8",
            "-p",
            "Siracusa",
            "--defaultMemLevel=L2",
            "--l1=64000",
            "--l2=90000",
            "--memAllocStrategy=TetrisRandom",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Memory allocation test (TetrisRandom, L2=90000) failed\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")

    def test_tetrisrandom_insufficient_memory(self, deeploy_test_dir):
        """Test that TetrisRandom correctly fails with insufficient L2 memory."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "generate_network.py"),
            "--tiled",
            "-t",
            "Tests/Models/CCT/FP32/CCT_1_16_16_8",
            "-p",
            "Siracusa",
            "--defaultMemLevel=L2",
            "--l1=64000",
            "--l2=45000",
            "--memAllocStrategy=TetrisRandom",
            "--shouldFail",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (
            f"Memory allocation test (TetrisRandom should fail, L2=45000) did not behave as expected\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}")


class TestTilerExtension:
    """Test tiling extension functionality."""

    @pytest.mark.parametrize("test_path", [
        "./Tests/Models/CNN_Linear2",
        "./Tests/Models/CNN_Linear1",
        "./Tests/Kernels/Integer/MatMul/Regular",
        "./Tests/Kernels/Integer/MaxPool/Regular_2D",
    ])
    def test_tiler_basic(self, test_path, deeploy_test_dir):
        """Test that tiler can process various networks without L1 constraints."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "testTilerExtension.py"),
            "-p",
            "Siracusa",
            "-t",
            test_path,
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Tiler extension test failed for {test_path}\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")

    @pytest.mark.parametrize("test_path", [
        "./Tests/Models/CNN_Linear2",
        "./Tests/Models/CNN_Linear1",
        "./Tests/Kernels/Integer/MatMul/Regular",
        "./Tests/Kernels/Integer/MaxPool/Regular_2D",
    ])
    def test_tiler_constrained_should_fail(self, test_path, deeploy_test_dir):
        """Test that tiler correctly fails when L1 memory is too small."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "testTilerExtension.py"),
            "-p",
            "Siracusa",
            "-t",
            test_path,
            "--l1",
            "2000",
            "--shouldFail",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (
            f"Tiler extension test (should fail) did not behave as expected for {test_path}\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}")

    @pytest.mark.parametrize("test_path", [
        "./Tests/Models/CNN_Linear2",
        "./Tests/Models/CNN_Linear1",
        "./Tests/Models/miniMobileNet",
        "./Tests/Models/miniMobileNetv2",
        "./Tests/Kernels/Integer/MatMul/Regular",
        "./Tests/Kernels/Integer/MaxPool/Regular_2D",
    ])
    def test_tiler_double_buffer(self, test_path, deeploy_test_dir):
        """Test tiler with double buffering enabled."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "testTilerExtension.py"),
            "-p",
            "Siracusa",
            "-t",
            test_path,
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Tiler extension test (double buffer) failed for {test_path}\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")


class TestDebugTransformations:
    """Test debug and diagnostic transformations."""

    def test_print_input_output_transformation(self, deeploy_test_dir):
        """Test print input/output transformation for debugging."""
        script_dir = deeploy_test_dir
        cmd = [
            "python",
            str(script_dir / "testPrintInputOutputTransformation.py"),
            "-p",
            "Siracusa",
            "-t",
            "./Tests/Models/CNN_Linear2",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Print I/O transformation test failed for platform Siracusa\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")
