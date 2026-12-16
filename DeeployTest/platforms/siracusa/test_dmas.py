# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""DMA test suite for Siracusa.

Tests two DMA implementations across various tensor shapes and
configurations:
- MchanDma: Siracusa L2→L1 DMA transfers
- L3Dma: Siracusa L3→L2 DMA transfers

Total test matrix: 2 DMAs × 10 shapes × 2 buffering modes = 40 tests
"""

from pathlib import Path

import onnx_graphsurgeon as gs
import pytest
from test_utils.code_generate import generate_test_network
from test_utils.dma_utils import DMA_TEST_SHAPES, default_scheduler, param_id_dma, setup_memcpy_deployer
from test_utils.pytest_runner import build_binary, configure_cmake, get_test_paths, get_worker_id
from test_utils.tiling_utils import DBOnlyL3Tiler, DBTiler, SBTiler

from deeploy import NO_VERBOSITY, CodeTransformation, NetworkDeployer
from deeploy.codegen import ArgumentStructGeneration, MemoryManagementGeneration
from deeploy.data_types import Pointer
from deeploy.memory_hierarchy import AnnotateDefaultMemoryLevel, AnnotateIOMemoryLevel, MemoryDeployerWrapper, \
    MemoryHierarchy, MemoryLevel
from deeploy.targets.pulpopen.bindings import l3_memory_aware_function_call_closure
from deeploy.targets.pulpopen.bindings import \
    memory_aware_function_call_closure as pulp_memory_aware_function_call_closure
from deeploy.targets.pulpopen.bindings import tiling_call_closure as pulp_tiling_call_closure
from deeploy.targets.pulpopen.code_transformation_passes.pulp_cluster_tiling import PULPClusterTiling
from deeploy.targets.pulpopen.code_transformation_passes.pulp_l3_tiling import PULPL3Tiling
from deeploy.targets.pulpopen.deployer import PULPDeployer
from deeploy.targets.pulpopen.dma.l3_dma import L3Dma, l3_dma_hack
from deeploy.targets.pulpopen.dma.mchan_dma import MchanDma
from deeploy.targets.pulpopen.platform import MemoryPULPPlatform, pulp_optimizer
from deeploy.tiling import TilerDeployerWrapper, TilingVariableReplacement, TilingVariableReplacementUpdate


def setup_pulp_deployer(default_memory: str, target_memory: str, graph: gs.Graph, input_types: dict[str, type[Pointer]],
                        doublebuffer: bool, deeploy_state_dir: str) -> NetworkDeployer:
    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 64000000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = 1024000)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = 64000)
    memory_levels = [l3, l2, l1]
    memory_level_map = {mem.name: mem for mem in memory_levels}

    assert default_memory in memory_level_map, f"defaultMemory {default_memory} is not part of PULP's memory hierarchy {list(memory_level_map.keys())}"
    assert target_memory in memory_level_map, f"targetMemory {target_memory} is not part of PULP's memory hierarchy {list(memory_level_map.keys())}"

    memory_hierarchy = MemoryHierarchy(memory_levels)
    memory_hierarchy.set_default_memory_level(default_memory)

    platform = MemoryPULPPlatform(memory_hierarchy, memory_level_map[target_memory])

    deployer = PULPDeployer(graph,
                            platform,
                            input_types,
                            pulp_optimizer,
                            default_scheduler,
                            default_channels_first = True,
                            deeploy_state_dir = deeploy_state_dir)

    memory_level_annotation_passes = [
        AnnotateIOMemoryLevel(default_memory),
        AnnotateDefaultMemoryLevel(memory_hierarchy)
    ]
    # Make the deployer memory-level aware
    deployer = MemoryDeployerWrapper(deployer, memory_level_annotation_passes)

    if doublebuffer:
        assert default_memory in ["L3", "L2"]
        if default_memory == "L3":
            deployer = TilerDeployerWrapper(deployer, DBOnlyL3Tiler)
        else:
            deployer = TilerDeployerWrapper(deployer, DBTiler)
    else:
        deployer = TilerDeployerWrapper(deployer, SBTiler)

    return deployer


def setup_dma_deployer(dma_type: str, input_shape: tuple, tile_shape: tuple, node_count: int, data_type: str,
                       doublebuffer: bool, gen_dir: str):
    """
    Set up deployer for DMA testing with custom tiling.

    Args:
        dma_type: DMA implementation ("MchanDma", "L3Dma")
        input_shape: Tensor shape to copy
        tile_shape: Tiling dimensions
        node_count: Number of memcpy nodes
        data_type: Data type (uint8_t, uint16_t, uint32_t)
        doublebuffer: Enable double buffering
        gen_dir: Generation directory

    Returns:
        tuple: (deployer, test_inputs, test_outputs)
    """
    # DMA-specific configuration
    if dma_type == "MchanDma":
        default_memory = "L2"
        target_memory = "L1"
        dma_obj = MchanDma()
    elif dma_type == "L3Dma":
        default_memory = "L3"
        target_memory = "L2"
        dma_obj = L3Dma()
    else:
        raise ValueError(f"Unknown DMA type: {dma_type}")

    # Create transformer with DMA-specific passes
    if dma_type == "L3Dma":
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

    return setup_memcpy_deployer(setup_pulp_deployer, transformer, default_memory, target_memory, input_shape,
                                 tile_shape, node_count, data_type, doublebuffer, gen_dir)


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
        generate_test_network(deployer, [test_inputs], [test_outputs], gen_dir, NO_VERBOSITY)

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
        generate_test_network(deployer, [test_inputs], [test_outputs], gen_dir, NO_VERBOSITY)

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
