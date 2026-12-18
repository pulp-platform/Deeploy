# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""DMA test suite for Snitch.

Tests SnitchDma (Snitch L2→L1 DMA transfers) across various tensor
shapes and configurations.

Total test matrix: 10 shapes × 2 buffering modes = 20 tests
"""

from pathlib import Path

import onnx_graphsurgeon as gs
import pytest
from test_utils.code_generate import generate_test_network
from test_utils.dma_utils import DMA_TEST_SHAPES, default_scheduler, param_id_dma, setup_memcpy_deployer
from test_utils.pytest_runner import build_binary, configure_cmake, get_test_paths, get_worker_id
from test_utils.tiling_utils import DBTiler, SBTiler

from deeploy import NO_VERBOSITY, CodeTransformation, NetworkDeployer
from deeploy.codegen import ArgumentStructGeneration, MemoryManagementGeneration
from deeploy.data_types import Pointer
from deeploy.memory_hierarchy import AnnotateDefaultMemoryLevel, AnnotateIOMemoryLevel, MemoryDeployerWrapper, \
    MemoryHierarchy, MemoryLevel, MemoryPlatformWrapper
from deeploy.targets.snitch.bindings import memory_aware_function_call_closure, tiling_call_closure
from deeploy.targets.snitch.code_transformation_passes import SnitchClusterTiling
from deeploy.targets.snitch.code_transformation_passes.snitch_cluster_synch import SnitchSynchCoresPass
from deeploy.targets.snitch.code_transformation_passes.snitch_core_filter import SnitchCoreFilterPass
from deeploy.targets.snitch.code_transformation_passes.snitch_profile_execution_block import \
    SnitchProfileExecutionBlockPass
from deeploy.targets.snitch.deployer import SnitchDeployer
from deeploy.targets.snitch.dma.snitch_dma import SnitchDma
from deeploy.targets.snitch.platform import SnitchPlatform, snitch_optimizer
from deeploy.tiling import TilerDeployerWrapper, TilingVariableReplacement, TilingVariableReplacementUpdate


def setup_snitch_deployer(default_memory: str, target_memory: str, graph: gs.Graph, input_types: dict[str,
                                                                                                      type[Pointer]],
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

    platform = SnitchPlatform()
    platform = MemoryPlatformWrapper(platform, memory_hierarchy, memory_level_map[target_memory])

    deployer = SnitchDeployer(graph,
                              platform,
                              input_types,
                              snitch_optimizer,
                              default_scheduler,
                              deeploy_state_dir = deeploy_state_dir)
    memory_level_annotation_passes = [
        AnnotateIOMemoryLevel(default_memory),
        AnnotateDefaultMemoryLevel(memory_hierarchy)
    ]
    # Make the deployer memory-level aware
    deployer = MemoryDeployerWrapper(deployer, memory_level_annotation_passes)

    assert default_memory == "L2"
    if doublebuffer:
        deployer = TilerDeployerWrapper(deployer, DBTiler)
    else:
        deployer = TilerDeployerWrapper(deployer, SBTiler)

    return deployer


def setup_dma_deployer(input_shape: tuple, tile_shape: tuple, node_count: int, data_type: str, doublebuffer: bool,
                       gen_dir: str):
    """
    Set up deployer for SnitchDma testing with custom tiling.

    Args:
        input_shape: Tensor shape to copy
        tile_shape: Tiling dimensions
        node_count: Number of memcpy nodes
        data_type: Data type (uint8_t, uint16_t, uint32_t)
        doublebuffer: Enable double buffering
        gen_dir: Generation directory

    Returns:
        tuple: (deployer, test_inputs, test_outputs)
    """
    default_memory = "L2"
    target_memory = "L1"
    transformer = CodeTransformation([
        SnitchCoreFilterPass("compute"),
        SnitchProfileExecutionBlockPass(),
        TilingVariableReplacement(target_memory),
        tiling_call_closure(writeback = False),
        SnitchSynchCoresPass(),
        TilingVariableReplacementUpdate(target_memory),
        SnitchClusterTiling(default_memory, target_memory, SnitchDma()),
        ArgumentStructGeneration(),
        MemoryManagementGeneration(target_memory),
        memory_aware_function_call_closure(writeback = False, generate_struct = True),
        MemoryManagementGeneration(default_memory),
        MemoryManagementGeneration(),
    ])

    return setup_memcpy_deployer(setup_snitch_deployer, transformer, default_memory, target_memory, input_shape,
                                 tile_shape, node_count, data_type, doublebuffer, gen_dir)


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
        deployer, test_inputs, test_outputs = setup_dma_deployer(input_shape, tile_shape, node_count, data_type,
                                                                 doublebuffer, gen_dir)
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
        cmake_args = list(cmake_args) + ["NUM_CORES=9"],
    )

    configure_cmake(config)
    build_binary(config)

    if not skipsim:
        from test_utils.pytest_runner import run_simulation
        result = run_simulation(config)
        assert result.success, f"SnitchDma test failed with {result.error_count} errors"
        assert result.error_count == 0, f"Found {result.error_count} errors"
