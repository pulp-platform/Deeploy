# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

import pytest
from test_utils.platform_mapping import internal_test_platforms

# Mark all tests in this module as deeploy_internal
pytestmark = pytest.mark.deeploy_internal


@pytest.mark.parametrize("platform", internal_test_platforms())
def test_deeploy_state_serialization(platform):
    """Test that Deeploy state can be serialized and deserialized correctly."""
    script_dir = Path(__file__).parent
    cmd = [
        "python",
        str(script_dir / "deeployStateEqualityTest.py"),
        "-t",
        "./Tests/Models/CNN_Linear2",
        "-p",
        platform,
    ]
    result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

    assert result.returncode == 0, (f"State serialization test failed for platform {platform}\n"
                                    f"stdout: {result.stdout}\n"
                                    f"stderr: {result.stderr}")


@pytest.mark.parametrize("platform", internal_test_platforms())
def test_memory_level_extension(platform):
    """Test memory level extension functionality."""
    script_dir = Path(__file__).parent
    cmd = [
        "python",
        str(script_dir / "testMemoryLevelExtension.py"),
        "-t",
        "./Tests/Models/CNN_Linear2",
        "-p",
        platform,
    ]
    result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

    assert result.returncode == 0, (f"Memory level extension test failed for platform {platform}\n"
                                    f"stdout: {result.stdout}\n"
                                    f"stderr: {result.stderr}")


def test_types():
    """Test Deeploy type system (serialization, equivalence, promotion)."""
    script_dir = Path(__file__).parent
    cmd = [
        "python",
        str(script_dir / "testTypes.py"),
    ]
    result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

    assert result.returncode == 0, (f"Types test failed\n"
                                    f"stdout: {result.stdout}\n"
                                    f"stderr: {result.stderr}")


class TestDebugTransformations:
    """Test debug and diagnostic transformations."""

    def test_print_input_output_transformation(self):
        """Test print input/output transformation for debugging."""
        script_dir = Path(__file__).parent
        cmd = [
            "python",
            str(script_dir / "testPrintInputOutputTransformation.py"),
            "-p",
            "Generic",
            "-t",
            "./Tests/Models/CNN_Linear2",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Print I/O transformation test failed\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")

    def test_debug_print_pass(self):
        """Test debug print pass transformation."""
        script_dir = Path(__file__).parent
        cmd = [
            "python",
            str(script_dir / "testDebugPrintPass.py"),
            "-p",
            "Generic",
            "-t",
            "./Tests/Models/CNN_Linear2",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Debug print pass test failed\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")


def test_regex_matching():
    """Test regex matching utilities."""
    script_dir = Path(__file__).parent
    cmd = [
        "python",
        str(script_dir / "testRegexMatching.py"),
    ]
    result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

    assert result.returncode == 0, (f"Regex matching test failed\n"
                                    f"stdout: {result.stdout}\n"
                                    f"stderr: {result.stderr}")


class TestTypeInference:
    """Test type inference functionality with different input type configurations."""

    def test_type_inference_fail_all_int8(self):
        """Test that type inference correctly fails when all inputs are int8."""
        script_dir = Path(__file__).parent
        cmd = [
            "python",
            str(script_dir / "generate_network.py"),
            "-p",
            "Generic",
            "-t",
            "./Tests/Others/TypeInference",
            "-v",
            "--input-type-map",
            "A=int8_t",
            "B=int8_t",
            "C=int8_t",
            "--input-offset-map",
            "A=0",
            "B=0",
            "C=0",
            "--shouldFail",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Type inference test (should fail with all int8) did not behave as expected\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")

    def test_type_inference_fail_incompatible_output(self):
        """Test that type inference correctly fails with incompatible output type."""
        script_dir = Path(__file__).parent
        cmd = [
            "python",
            str(script_dir / "generate_network.py"),
            "-p",
            "Generic",
            "-t",
            "./Tests/Others/TypeInference",
            "-v",
            "--input-type-map",
            "A=int16_t",
            "B=int8_t",
            "C=int16_t",
            "--input-offset-map",
            "A=0",
            "B=0",
            "C=0",
            "--shouldFail",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (
            f"Type inference test (should fail with incompatible output) did not behave as expected\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}")

    def test_type_inference_pass(self):
        """Test that type inference succeeds with correct type configuration."""
        script_dir = Path(__file__).parent
        cmd = [
            "python",
            str(script_dir / "generate_network.py"),
            "-p",
            "Generic",
            "-t",
            "./Tests/Others/TypeInference",
            "-v",
            "--input-type-map",
            "A=int16_t",
            "B=int8_t",
            "C=int32_t",
            "--input-offset-map",
            "A=0",
            "B=0",
            "C=0",
        ]
        result = subprocess.run(cmd, cwd = script_dir, capture_output = True, text = True)

        assert result.returncode == 0, (f"Type inference test (should pass) failed\n"
                                        f"stdout: {result.stdout}\n"
                                        f"stderr: {result.stderr}")
