# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""DMA test suite for Siracusa and Snitch platforms.

Tests three DMA implementations across various tensor shapes and configurations:
- MchanDma: Siracusa L2→L1 DMA transfers
- L3Dma: Siracusa L3→L2 DMA transfers
- SnitchDma: Snitch L2→L1 DMA transfers

Total test matrix: 3 DMAs × 10 shapes × 2 buffering modes = 60 tests
"""

import os
from pathlib import Path

import numpy as np
import pytest
from test_utils.code_generate import generate_test_network
from test_utils.dma_utils import MemcpyLayer, MemcpyParser, MemcpyTileConstraint, MemcpyTypeChecker, generate_graph, \
    memcpy_template, prepare_deployer_with_custom_tiling, setup_pulp_deployer, setup_snitch_deployer
from test_utils.pytest_runner import build_binary, configure_cmake, get_test_paths, get_worker_id
from test_utils.type_mapping import base_type_from_name, dtype_from_deeploy_type

from deeploy.abstract_data_types import pointer_class
from deeploy.common.code_transformation_passes.memory_allocation import ArgumentStructGeneration, \
    MemoryManagementGeneration
from deeploy.deeploy_types import CodeTransformation, NodeBinding, NodeMapper, _no_verbosity
from deeploy.targets.pulpopen.bindings import l3_memory_aware_function_call_closure
from deeploy.targets.pulpopen.bindings import \
    memory_aware_function_call_closure as pulp_memory_aware_function_call_closure
from deeploy.targets.pulpopen.bindings import tiling_call_closure as pulp_tiling_call_closure
from deeploy.targets.pulpopen.code_transformation_passes.pulp_cluster_tiling import PULPClusterTiling
from deeploy.targets.pulpopen.code_transformation_passes.pulp_l3_tiling import PULPL3Tiling
from deeploy.targets.pulpopen.dma.l3_dma import L3Dma, l3_dma_hack
from deeploy.targets.pulpopen.dma.mchan_dma import MchanDma
from deeploy.targets.snitch.bindings import memory_aware_function_call_closure, tiling_call_closure
from deeploy.targets.snitch.code_transformation_passes import SnitchClusterTiling
from deeploy.targets.snitch.code_transformation_passes.snitch_cluster_synch import SnitchSynchCoresPass
from deeploy.targets.snitch.code_transformation_passes.snitch_core_filter import SnitchCoreFilterPass
from deeploy.targets.snitch.code_transformation_passes.snitch_profile_execution_block import \
    SnitchProfileExecutionBlockPass
from deeploy.targets.snitch.dma.snitch_dma import SnitchDma
from deeploy.tiling.code_transformation_passes.tiling_variable_replacement import TilingVariableReplacement, \
    TilingVariableReplacementUpdate
from deeploy.tiling.tiler_extension import tiling_ready_node_bindings


@pytest.fixture(autouse = True)
def clear_deeploy_state():
    """Clear dynamically generated struct classes from AbstractDataTypes before each test.

    This prevents state pollution between DMA tests where dynamically generated
    struct classes (like _memcpy_0_tiling_closure_args_t) persist and cause
    conflicts when tests with different configurations try to create new versions.
    """
    import deeploy.abstract_data_types as adt

    # Get list of all attributes before test
    attrs_to_remove = []
    for attr_name in dir(adt):
        # Remove dynamically generated struct classes (closure args, etc.)
        if attr_name.startswith('_') and ('closure_args' in attr_name or 'memcpy' in attr_name.lower()):
            attr = getattr(adt, attr_name, None)
            if isinstance(attr, type):
                attrs_to_remove.append(attr_name)

    # Remove stale struct classes
    for attr_name in attrs_to_remove:
        delattr(adt, attr_name)

    yield  # Run the test

    # Clean up after test as well
    for attr_name in dir(adt):
        if attr_name.startswith('_') and ('closure_args' in attr_name or 'memcpy' in attr_name.lower()):
            attr = getattr(adt, attr_name, None)
            if isinstance(attr, type):
                try:
                    delattr(adt, attr_name)
                except AttributeError:
                    pass


# Test shape configurations: (input_shape, tile_shape, node_count, data_type)
DMA_TEST_SHAPES = [
    ((10, 10), (10, 10), 1, "uint8_t"),
    ((10, 10), (10, 4), 1, "uint8_t"),
    ((10, 10), (10, 4), 1, "uint16_t"),
    ((10, 10), (10, 4), 1, "uint32_t"),
    ((10, 10), (3, 4), 1, "uint32_t"),
    ((10, 10), (3, 4), 2, "uint32_t"),
    ((10, 10, 10), (2, 3, 4), 1, "uint8_t"),
    ((10, 10, 10, 10), (2, 3, 5, 4), 1, "uint8_t"),
    ((10, 10, 10, 10), (2, 3, 5, 4), 1, "uint32_t"),
    ((10, 10, 10, 10, 10), (2, 3, 5, 7, 4), 1, "uint8_t"),
]


def param_id_dma(val):
    """Generate readable test IDs for DMA parametrized tests."""
    if isinstance(val, tuple) and len(val) == 4:
        input_shape, tile_shape, node_count, data_type = val
        shape_str = "x".join(map(str, input_shape))
        tile_str = "x".join(map(str, tile_shape))
        return f"{shape_str}_tile{tile_str}_n{node_count}_{data_type}"
    elif isinstance(val, bool):
        return "doublebuffer" if val else "singlebuffer"
    return str(val)


def setup_dma_deployer(dma_type: str, input_shape: tuple, tile_shape: tuple, node_count: int, data_type: str,
                       doublebuffer: bool, gen_dir: str):
    """
    Set up deployer for DMA testing with custom tiling.

    Args:
        dma_type: DMA implementation ("MchanDma", "L3Dma", "SnitchDma")
        input_shape: Tensor shape to copy
        tile_shape: Tiling dimensions
        node_count: Number of memcpy nodes
        data_type: Data type (uint8_t, uint16_t, uint32_t)
        doublebuffer: Enable double buffering
        gen_dir: Generation directory

    Returns:
        tuple: (deployer, test_inputs, test_outputs)
    """
    _type = base_type_from_name(data_type)
    dtype = dtype_from_deeploy_type(_type)

    # Validate shapes
    assert len(input_shape) == len(tile_shape), \
        f'Input and tile shape must have same dimensionality: {len(input_shape)}D vs {len(tile_shape)}D'
    assert all(tile_dim <= in_dim for in_dim, tile_dim in zip(input_shape, tile_shape)), \
        f'Tile shape {tile_shape} must be <= input shape {input_shape}'

    # DMA-specific configuration
    if dma_type == "MchanDma":
        default_memory = "L2"
        target_memory = "L1"
        dma_obj = MchanDma()
    elif dma_type == "L3Dma":
        default_memory = "L3"
        target_memory = "L2"
        dma_obj = L3Dma()
    elif dma_type == "SnitchDma":
        default_memory = "L2"
        target_memory = "L1"
        dma_obj = SnitchDma()
    else:
        raise ValueError(f"Unknown DMA type: {dma_type}")

    # Generate graph and setup deployer
    graph = generate_graph(node_count, input_shape, dtype)
    input_types = {"input_0": pointer_class(_type)}
    _deeploy_state_dir = os.path.join(gen_dir, "deeployStates")

    if dma_type == "SnitchDma":
        deployer = setup_snitch_deployer(default_memory, target_memory, graph, input_types, doublebuffer,
                                         _deeploy_state_dir)
    else:
        deployer = setup_pulp_deployer(default_memory, target_memory, graph, input_types, doublebuffer,
                                       _deeploy_state_dir)

    # Create transformer with DMA-specific passes
    if dma_type == "SnitchDma":
        transformer = CodeTransformation([
            SnitchCoreFilterPass("compute"),
            SnitchProfileExecutionBlockPass(),
            TilingVariableReplacement(target_memory),
            tiling_call_closure(writeback = False),
            SnitchSynchCoresPass(),
            TilingVariableReplacementUpdate(target_memory),
            SnitchClusterTiling(default_memory, target_memory, dma_obj),
            ArgumentStructGeneration(),
            MemoryManagementGeneration(target_memory),
            memory_aware_function_call_closure(writeback = False, generate_struct = True),
            MemoryManagementGeneration(default_memory),
            MemoryManagementGeneration(),
        ])
    elif dma_type == "L3Dma":
        # L3Dma uses PULPL3Tiling and L3MemoryAwareFunctionCallClosure
        transformer = CodeTransformation([
            TilingVariableReplacement(target_memory),
            pulp_tiling_call_closure(writeback = False, generate_struct = True),
            TilingVariableReplacementUpdate(target_memory),
            PULPL3Tiling("L3", "L2", l3_dma_hack),
            ArgumentStructGeneration(),
            l3_memory_aware_function_call_closure(writeback = False),
            MemoryManagementGeneration("L2"),
            MemoryManagementGeneration("L3.*"),
            MemoryManagementGeneration(),
        ])
    else:  # MchanDma
        transformer = CodeTransformation([
            TilingVariableReplacement(target_memory),
            pulp_tiling_call_closure(writeback = False, generate_struct = True),
            TilingVariableReplacementUpdate(target_memory),
            PULPClusterTiling(default_memory, target_memory, dma_obj),
            ArgumentStructGeneration(),
            MemoryManagementGeneration(target_memory),
            TilingVariableReplacement(default_memory),
            pulp_memory_aware_function_call_closure(writeback = False, generate_struct = True),
            MemoryManagementGeneration(default_memory),
            MemoryManagementGeneration(),
        ])

    # Set up bindings
    binding = NodeBinding(MemcpyTypeChecker(), memcpy_template, transformer)
    tiling_ready_bindings = tiling_ready_node_bindings([binding], MemcpyTileConstraint())
    memcpy_mapper = NodeMapper(MemcpyParser(), tiling_ready_bindings)
    memcpy_mapping = {"Memcpy": MemcpyLayer([memcpy_mapper])}
    deployer.platform.engines[0].mapping.update(memcpy_mapping)

    # Prepare custom tiling
    prepare_deployer_with_custom_tiling(deployer, default_memory, target_memory, tile_shape, doublebuffer)

    # Generate test inputs/outputs
    if dtype == np.float32:
        test_inputs = np.random.rand(*input_shape)
    else:
        test_inputs = np.arange(stop = np.prod(input_shape), dtype = dtype).reshape(input_shape)
    test_outputs = test_inputs

    return deployer, test_inputs, test_outputs


@pytest.mark.deeploy_internal
@pytest.mark.parametrize("test_shape", DMA_TEST_SHAPES, ids = param_id_dma)
@pytest.mark.parametrize("doublebuffer", [True, False], ids = param_id_dma)
def test_mchan_dma(test_shape, doublebuffer, deeploy_test_dir, toolchain, toolchain_dir, cmake_args, skipgen,
                   skipsim) -> None:
    """Test MchanDma (Siracusa L2→L1 DMA transfers)."""
    input_shape, tile_shape, node_count, data_type = test_shape

    # Setup paths
    test_name = f"testMchanDma_{param_id_dma(test_shape)}_{param_id_dma(doublebuffer)}"
    platform = "Siracusa"
    gen_dir, _, test_name_clean = get_test_paths(f"test_dma_gen/{test_name}", platform, base_dir = deeploy_test_dir)

    # Generate network
    if not skipgen:
        deployer, test_inputs, test_outputs = setup_dma_deployer("MchanDma", input_shape, tile_shape, node_count,
                                                                 data_type, doublebuffer, gen_dir)
        generate_test_network(deployer, [test_inputs], [test_outputs], gen_dir, _no_verbosity)

    # Build and run
    worker_id = get_worker_id()
    if worker_id == "master":
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / "build_master")
    else:
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / f"build_{worker_id}")

    from test_utils.pytest_runner import DeeployTestConfig
    config = DeeployTestConfig(
        test_name = test_name_clean,
        test_dir = gen_dir,
        platform = platform,
        simulator = 'gvsoc',
        tiling = True,
        gen_dir = gen_dir,
        build_dir = build_dir,
        toolchain = toolchain,
        toolchain_install_dir = toolchain_dir,
        cmake_args = list(cmake_args) + ["NUM_CORES=8"],
    )

    configure_cmake(config)
    build_binary(config)

    if not skipsim:
        from test_utils.pytest_runner import run_simulation
        result = run_simulation(config)
        assert result.success, f"MchanDma test failed with {result.error_count} errors"
        assert result.error_count == 0, f"Found {result.error_count} errors"


@pytest.mark.deeploy_internal
@pytest.mark.parametrize("test_shape", DMA_TEST_SHAPES, ids = param_id_dma)
@pytest.mark.parametrize("doublebuffer", [True, False], ids = param_id_dma)
def test_l3_dma(test_shape, doublebuffer, deeploy_test_dir, toolchain, toolchain_dir, cmake_args, skipgen,
                skipsim) -> None:
    """Test L3Dma (Siracusa L3→L2 DMA transfers)."""
    input_shape, tile_shape, node_count, data_type = test_shape

    # Setup paths
    test_name = f"testL3Dma_{param_id_dma(test_shape)}_{param_id_dma(doublebuffer)}"
    platform = "Siracusa"
    gen_dir, _, test_name_clean = get_test_paths(f"test_dma_gen/{test_name}", platform, base_dir = deeploy_test_dir)

    # Generate network
    if not skipgen:
        deployer, test_inputs, test_outputs = setup_dma_deployer("L3Dma", input_shape, tile_shape, node_count,
                                                                 data_type, doublebuffer, gen_dir)
        generate_test_network(deployer, [test_inputs], [test_outputs], gen_dir, _no_verbosity)

    # Build and run
    worker_id = get_worker_id()
    if worker_id == "master":
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / "build_master")
    else:
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / f"build_{worker_id}")

    from test_utils.pytest_runner import DeeployTestConfig
    config = DeeployTestConfig(
        test_name = test_name_clean,
        test_dir = gen_dir,
        platform = platform,
        simulator = 'gvsoc',
        tiling = True,
        gen_dir = gen_dir,
        build_dir = build_dir,
        toolchain = toolchain,
        toolchain_install_dir = toolchain_dir,
        cmake_args = list(cmake_args) + ["NUM_CORES=8"],
    )

    configure_cmake(config)
    build_binary(config)

    if not skipsim:
        from test_utils.pytest_runner import run_simulation
        result = run_simulation(config)
        assert result.success, f"L3Dma test failed with {result.error_count} errors"
        assert result.error_count == 0, f"Found {result.error_count} errors"


@pytest.mark.deeploy_internal
@pytest.mark.parametrize("test_shape", DMA_TEST_SHAPES, ids = param_id_dma)
@pytest.mark.parametrize("doublebuffer", [True, False], ids = param_id_dma)
def test_snitch_dma(test_shape, doublebuffer, deeploy_test_dir, toolchain, toolchain_dir, cmake_args, skipgen,
                    skipsim) -> None:
    """Test SnitchDma (Snitch L2→L1 DMA transfers)."""
    input_shape, tile_shape, node_count, data_type = test_shape

    # Setup paths
    test_name = f"testSnitchDma_{param_id_dma(test_shape)}_{param_id_dma(doublebuffer)}"
    platform = "Snitch"
    gen_dir, _, test_name_clean = get_test_paths(f"test_dma_gen/{test_name}", platform, base_dir = deeploy_test_dir)

    # Generate network
    if not skipgen:
        deployer, test_inputs, test_outputs = setup_dma_deployer("SnitchDma", input_shape, tile_shape, node_count,
                                                                 data_type, doublebuffer, gen_dir)
        generate_test_network(deployer, [test_inputs], [test_outputs], gen_dir, _no_verbosity)

    # Build and run
    worker_id = get_worker_id()
    if worker_id == "master":
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / "build_master")
    else:
        build_dir = str(Path(deeploy_test_dir) / f"TEST_{platform.upper()}" / f"build_{worker_id}")

    from test_utils.pytest_runner import DeeployTestConfig
    config = DeeployTestConfig(
        test_name = test_name_clean,
        test_dir = gen_dir,
        platform = platform,
        simulator = 'gvsoc',
        tiling = True,
        gen_dir = gen_dir,
        build_dir = build_dir,
        toolchain = toolchain,
        toolchain_install_dir = toolchain_dir,
        cmake_args = list(cmake_args) + ["NUM_CORES=9"],
    )

    configure_cmake(config)
    build_binary(config)

    if not skipsim:
        from test_utils.pytest_runner import run_simulation
        result = run_simulation(config)
        assert result.success, f"SnitchDma test failed with {result.error_count} errors"
        assert result.error_count == 0, f"Found {result.error_count} errors"
