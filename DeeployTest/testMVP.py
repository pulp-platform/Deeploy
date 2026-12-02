# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import os
import sys
from collections import OrderedDict

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from testUtils.codeGenerate import generate_test_network
from testUtils.graphDebug import generate_debug_config
from testUtils.platformMapping import map_deployer, map_platform, setup_memory_platform
from testUtils.testRunner import TestGeneratorArgumentParser
from testUtils.tilingUtils import DBOnlyL3Tiler, DBTiler, SBTiler
from testUtils.typeMapping import infer_type_and_offset

from Deeploy.DeeployTypes import CodeGenVerbosity, NetworkDeployer, ONNXLayer
from Deeploy.EngineExtension.NetworkDeployers.EngineColoringDeployer import EngineColoringDeployerWrapper
from Deeploy.Logging import DEFAULT_LOGGER as log
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import MemoryDeployerWrapper
from Deeploy.MemoryLevelExtension.OptimizationPasses.MemoryLevelAnnotationPasses import AnnotateDefaultMemoryLevel, \
    AnnotateIOMemoryLevel
from Deeploy.Targets.Neureka.OptimizationPasses.MemoryLevelAnnotationPasses import AnnotateNeurekaWeightMemoryLevel
from Deeploy.Targets.PULPOpen.Platform import PULPClusterEngine
from Deeploy.TilingExtension.TilerExtension import TilerDeployerWrapper


# Mock of the Global Scheduler's inteface
# Returns a list of list of nodes instead of simply a list
# Inner list represent the patter over which we tile
def _mock_scheduler(graph: gs.Graph) -> list[list[gs.Node]]:

    schedule = [[node] for node in graph.nodes]

    return schedule


def _filter_schedule(schedule: list[list[gs.Node]],
                     layer_binding: 'OrderedDict[str, ONNXLayer]') -> list[list[gs.Node]]:

    filtered_schedule = []

    for pattern in schedule:

        filtered_schedule_pattern = []
        for node in pattern:
            if node.name in layer_binding.keys():
                filtered_schedule_pattern.append(node)
        filtered_schedule.append(filtered_schedule_pattern)

    return filtered_schedule


def setup_deployer(graph: gs.Graph, memory_hierarchy: MemoryHierarchy, default_target_memory_level: MemoryLevel,
                   default_io_memory_level: MemoryLevel, verbose: CodeGenVerbosity,
                   args: argparse.Namespace) -> tuple[NetworkDeployer, bool]:

    input_types = {}
    input_offsets = {}

    _deeploy_state_dir = os.path.join(args.dumpdir, "deeployStates")

    inputs = np.load(f'{args.dir}/inputs.npz')
    tensors = graph.tensors()

    # Load as float64 for uniform handling, but preserve original dtypes for type inference
    test_input_original_dtypes = [inputs[x].dtype for x in inputs.files]
    test_inputs = [inputs[x].reshape(-1).astype(np.float64) for x in inputs.files]

    platform, sign_prop = map_platform(args.platform)

    if args.enable_strides:
        platform.engines[0].enable_strides = True

    clusters = [engine for engine in platform.engines if isinstance(engine, PULPClusterEngine)]
    for cluster in clusters:
        cluster.n_cores = args.cores

    for index, num in enumerate(test_inputs):
        original_dtype = test_input_original_dtypes[index] if index < len(test_input_original_dtypes) else None
        _type, offset = infer_type_and_offset(num, sign_prop, original_dtype = original_dtype)
        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            deeploy_state_dir = _deeploy_state_dir,
                            input_offsets = input_offsets,
                            scheduler = _mock_scheduler)

    # Make the deployer engine-color-aware
    if args.platform == "Siracusa_w_neureka":
        deployer = EngineColoringDeployerWrapper(deployer)

    # Make platform memory-aware after mapDeployer because it requires the platform to be an instance of an unwrapped platform
    deployer.platform = setup_memory_platform(deployer.platform, memory_hierarchy, default_target_memory_level)

    memory_level_annotation_passes = [
        AnnotateIOMemoryLevel(default_io_memory_level.name),
        AnnotateDefaultMemoryLevel(memory_hierarchy)
    ]

    if args.neureka_wmem:
        weight_memory_level = memory_hierarchy.memory_levels["WeightMemory_SRAM"]
        memory_level_annotation_passes.append(
            AnnotateNeurekaWeightMemoryLevel(neureka_engine_name = deployer.platform.engines[0].name,
                                             weight_memory_level = weight_memory_level))

    # Make the deployer memory-level aware
    deployer = MemoryDeployerWrapper(deployer, memory_level_annotation_passes)

    # Make the deployer tiler aware
    # VJUNG: Create unique ID for the IO files of minimalloc and prevent conflict in case of parallel execution
    unique_params = f"{args.dumpdir}_L1{args.l1}_L2{args.l2}_{args.defaultMemLevel}_DB{args.doublebuffer}"
    test_identifier = hashlib.md5(unique_params.encode()).hexdigest()[:16]

    if args.doublebuffer:
        assert args.defaultMemLevel in ["L3", "L2"]
        if args.defaultMemLevel == "L3":
            deployer = TilerDeployerWrapper(deployer,
                                            DBOnlyL3Tiler,
                                            test_name = test_identifier,
                                            work_dir = args.dumpdir)
        else:
            deployer = TilerDeployerWrapper(deployer, DBTiler, test_name = test_identifier, work_dir = args.dumpdir)
    else:
        deployer = TilerDeployerWrapper(deployer, SBTiler, test_name = test_identifier, work_dir = args.dumpdir)

    deployer.tiler.visualize_memory_alloc = args.plotMemAlloc
    deployer.tiler.memory_alloc_strategy = args.memAllocStrategy
    deployer.tiler.search_strategy = args.search_strategy

    return deployer, sign_prop


if __name__ == '__main__':

    parser = TestGeneratorArgumentParser(
        description = "Deeploy Code Generation Utility with Memory Level Annotation and Tiling Extension.")

    parser.add_argument('--debug',
                        dest = 'debug',
                        action = 'store_true',
                        default = False,
                        help = 'Enable debugging mode\n')
    parser.add_argument('--defaultMemLevel',
                        metavar = 'defaultMemLevel',
                        dest = 'defaultMemLevel',
                        type = str,
                        default = "L2",
                        help = 'Set default memory level\n')
    parser.add_argument('--neureka-wmem',
                        dest = "neureka_wmem",
                        action = "store_true",
                        default = False,
                        help = 'Adds weight memory and neureka engine color\n')
    parser.add_argument('--enableStrides',
                        dest = "enable_strides",
                        action = "store_true",
                        default = False,
                        help = 'Adds EXPERIMENTAL support for strided convolutions on N-EUREKA\n')
    parser.add_argument('--doublebuffer', action = 'store_true')
    parser.add_argument('--l1',
                        metavar = 'l1',
                        dest = 'l1',
                        type = int,
                        default = 64000,
                        help = 'Set L1 size in bytes. \n')
    parser.add_argument('--l2',
                        metavar = 'l2',
                        dest = 'l2',
                        type = int,
                        default = 1024000,
                        help = 'Set L2 size in bytes.\n')
    parser.add_argument('--shouldFail', action = 'store_true')
    parser.add_argument('--memAllocStrategy',
                        metavar = 'memAllocStrategy',
                        dest = 'memAllocStrategy',
                        type = str,
                        default = "MiniMalloc",
                        help = """Choose the memory allocation strategy, possible values are:
                            - TetrisRandom: Randomly sample an placement schedule (order) for the Tetris Memory Allocation.
                            - TetrisCo-Opt: Co-optimize the placement schedule with the tiling solver (works best with random-max solver strategy).
                            - MiniMalloc: Use SotA static memory allocator from https://dl.acm.org/doi/10.1145/3623278.3624752
                        """)
    parser.add_argument('--searchStrategy',
                        metavar = 'searchStrategy',
                        dest = 'search_strategy',
                        type = str,
                        default = "random-max",
                        help = """Choose the search strategy for the CP solver:
                            - random-max: Initalize the permutation matrix variables randomly and initalize all other variables at their maximal value. This is recommended and lead to better solutions.
                            - max: Initalize all variables at their maximal value.
                            - min: Initalize all variables at their minimal value.
                        """)
    parser.add_argument('--profileTiling', action = "store_true", help = 'Enable tiling profiling')
    parser.add_argument('--profileMicrobenchmark',
                        action = "store_true",
                        help = 'Wrap each layer with PULP perf-counter microbenchmark instrumentation')
    parser.add_argument('--plotMemAlloc',
                        action = 'store_true',
                        help = 'Turn on plotting of the memory allocation and save it in the deeployState folder\n')
    parser.add_argument(
        "--cores",
        type = int,
        default = 1,
        help =
        "Number of cores on which the network is run. Currently, required for im2col buffer sizing on Siracusa. Default: 1."
    )

    parser.set_defaults(shouldFail = False)
    args = parser.parse_args()

    log.debug("Arguments: %s", args)

    verbosity_cfg = CodeGenVerbosity(None)

    if args.profileTiling:
        verbosity_cfg.tiling_profiling = True

    if args.profileMicrobenchmark:
        verbosity_cfg.microbenchmark_profiling = True

    onnx_graph = onnx.load_model(f'{args.dir}/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    input_types = {}
    input_offsets = {}

    inputs = np.load(f'{args.dir}/inputs.npz')
    outputs = np.load(f'{args.dir}/outputs.npz')
    if os.path.isfile(f'{args.dir}/activations.npz'):
        activations = np.load(f'{args.dir}/activations.npz')
    else:
        activations = None

    tensors = graph.tensors()

    if args.debug:
        test_inputs, test_outputs, graph = generate_debug_config(inputs, outputs, activations, graph)
    else:
        # Load as float64 for uniform handling, but preserve original dtypes for type inference
        test_input_original_dtypes = [inputs[x].dtype for x in inputs.files]
        test_inputs = [inputs[x].reshape(-1).astype(np.float64) for x in inputs.files]
        test_outputs = [outputs[x].reshape(-1).astype(np.float64) for x in outputs.files]

        # WIESEP: Hack to get CI running because only one specific array is used
        if "WaveFormer" in args.dir:
            test_inputs = [test_inputs[0]]
            test_outputs = [test_outputs[-2]]

    # Instantiate Classes Requried for Memory Level Annotation Extension
    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 64000000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = args.l2)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = args.l1)
    memory_levels = [l3, l2, l1]

    if args.neureka_wmem:
        memory_levels.append(MemoryLevel(name = "WeightMemory_SRAM", neighbour_names = [], size = 4 * 1024 * 1024))

    memory_hierarchy = MemoryHierarchy(memory_levels)
    memory_hierarchy.set_default_memory_level(args.defaultMemLevel)

    deployer, sign_prop = setup_deployer(graph,
                                         memory_hierarchy,
                                         default_target_memory_level = l1,
                                         default_io_memory_level = memory_hierarchy.memory_levels[args.defaultMemLevel],
                                         verbose = verbosity_cfg,
                                         args = args)

    platform = deployer.platform

    log.debug(f"Platform: {platform} (sign: {sign_prop})")

    log.debug("Platform Engines:")
    for engine in platform.engines:
        log.debug(f" - {engine.name}: {engine}")

    log.debug(f"Deployer: {deployer}")

    for index, num in enumerate(test_inputs):
        original_dtype = test_input_original_dtypes[index] if index < len(test_input_original_dtypes) else None
        _type, offset = infer_type_and_offset(num, sign_prop, original_dtype = original_dtype)
        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset

    schedule = _filter_schedule(_mock_scheduler(graph), deployer.layer_binding)

    if args.shouldFail:
        with pytest.raises(Exception):
            _ = deployer.generate_function(verbosity_cfg)

        print("\033[92mCode Generation test ended, failed as expected!\033[0m")
        sys.exit(0)
    else:

        _ = deployer.prepare(verbosity_cfg)

        # Offset the input and output values if signprop
        if sign_prop:
            test_inputs = [value - input_offsets[f"input_{i}"] for i, value in enumerate(test_inputs)]

            for i, values in enumerate(test_outputs):
                buffer = deployer.ctxt.lookup(f"output_{i}")
                if buffer._type.referenced_type.type_name == "float32_t":
                    continue
                if not buffer._signed:
                    values -= buffer.n_levels // 2

        generate_test_network(deployer, test_inputs, test_outputs, args.dumpdir, verbosity_cfg)
