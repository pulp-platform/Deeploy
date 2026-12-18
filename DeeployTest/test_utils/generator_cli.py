# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Generate the C code of one test network, untiled or tiled."""

import argparse
import hashlib
import os
from collections.abc import Callable

import numpy as np
import onnx
import onnx_graphsurgeon as gs

from deeploy import CodeGenVerbosity, NetworkDeployer
from deeploy.data_types import integer_data_types, pointer_class
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.memory_hierarchy import AnnotateDefaultMemoryLevel, AnnotateIOMemoryLevel, MemoryDeployerWrapper, \
    MemoryHierarchy, MemoryLevel
from deeploy.stdlib.passes import EmulateCMSISRequantPass
from deeploy.tiling import TilerDeployerWrapper

from .code_generate import generate_test_network
from .graph_debug import generate_debug_config
from .platform_mapping import HarnessPlatform, get_harness_platform, map_deployer, map_platform, setup_memory_platform
from .testRunner import TestGeneratorArgumentParser
from .tiling_utils import DBOnlyL3Tiler, DBTiler, SBTiler
from .type_mapping import infer_type_and_offset, parse_data_type

_CMSIS_REQUANT_EXEMPT_TESTS = ("CNN_Linear1", "GEMM/Regular_RQPerRow", "MatMul/Regular_RQ")


def _mock_scheduler(graph: gs.Graph) -> list[list[gs.Node]]:
    """Schedule each node as a tiling pattern of its own."""
    return [[node] for node in graph.nodes]


def _parse_input_maps(args: argparse.Namespace, input_names: list[str]) -> tuple[dict, dict]:
    """Return the input types and offsets given on the command line."""
    manual_types = {}
    manual_offsets = {}
    for kv in args.input_type_map:
        try:
            name, tstr = kv.split('=', 1)
        except ValueError as exc:
            raise ValueError(f"Invalid --input-type-map entry '{kv}'. Expected NAME=TYPE.") from exc
        name, tstr = name.strip(), tstr.strip()
        try:
            manual_types[name] = parse_data_type(tstr)
        except ValueError as exc:
            raise ValueError(f"Invalid --input-type-map entry '{kv}': {exc}") from exc
    for kv in args.input_offset_map:
        try:
            name, ostr = kv.split('=', 1)
        except ValueError as exc:
            raise ValueError(f"Invalid --input-offset-map entry '{kv}'. Expected NAME=OFFSET.") from exc
        name, ostr = name.strip(), ostr.strip()
        try:
            manual_offsets[name] = int(ostr)
        except ValueError as exc:
            raise ValueError(f"Invalid --input-offset-map entry '{kv}': OFFSET must be an integer.") from exc

    # Sanity check for unknown input names
    manual_keys = set(manual_types)
    assert manual_keys == set(
        manual_offsets
    ), f"Override inputs should have both type and offset specified. Inputs without both specified: {manual_keys ^ set(manual_types)}"
    assert manual_keys <= set(
        input_names
    ), f"Unknown input names in overrides: {manual_keys - set(input_names)} (Valid names are: {set(input_names)})"

    return manual_types, manual_offsets


def _tile(deployer: NetworkDeployer, entry: HarnessPlatform, args: argparse.Namespace) -> NetworkDeployer:
    """Give the deployer a memory hierarchy and a tiler."""
    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 64000000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = args.l2)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = args.l1)
    memory_levels = [l3, l2, l1]

    if entry.extra_memory_levels is not None:
        memory_levels += entry.extra_memory_levels(args)

    memory_hierarchy = MemoryHierarchy(memory_levels)
    memory_hierarchy.set_default_memory_level(args.defaultMemLevel)
    default_io_memory_level = memory_hierarchy.memory_levels[args.defaultMemLevel]

    # Make platform memory-aware after mapDeployer because it requires the platform to be an instance of an unwrapped platform
    deployer.platform = setup_memory_platform(deployer.platform, memory_hierarchy, l1)

    memory_level_annotation_passes = [
        AnnotateIOMemoryLevel(default_io_memory_level.name),
        AnnotateDefaultMemoryLevel(memory_hierarchy)
    ]

    if entry.prepare_tiling is not None:
        memory_level_annotation_passes += entry.prepare_tiling(deployer, memory_hierarchy, args)

    deployer = MemoryDeployerWrapper(deployer, memory_level_annotation_passes)

    # VJUNG: Create unique ID for the IO files of minimalloc and prevent conflict in case of parallel execution
    unique_params = f"{args.dumpdir}_L1{args.l1}_L2{args.l2}_{args.defaultMemLevel}_DB{args.doublebuffer}"
    test_identifier = hashlib.md5(unique_params.encode()).hexdigest()[:16]

    if args.doublebuffer:
        assert args.defaultMemLevel in ["L3", "L2"]
        tiler = DBOnlyL3Tiler if args.defaultMemLevel == "L3" else DBTiler
    else:
        tiler = SBTiler

    deployer = TilerDeployerWrapper(deployer, tiler, test_name = test_identifier, work_dir = args.dumpdir)
    deployer.tiler.visualize_memory_alloc = args.plotMemAlloc
    deployer.tiler.memory_alloc_strategy = args.memAllocStrategy
    deployer.tiler.search_strategy = args.search_strategy

    return deployer


def _expect_failure(step: Callable[[], object], message: str) -> None:
    """Run ``step`` and raise unless it fails."""
    try:
        step()
    except Exception:
        print(f"\033[92m{message}\033[0m")
        return

    raise RuntimeError("Expected to fail!")


def generate_network(args: argparse.Namespace) -> None:
    """Generate the C code of the network given with ``-t``."""
    log.debug("Arguments: %s", args)

    onnx_graph = onnx.load_model(f'{args.dir}/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    inputs = np.load(f'{args.dir}/inputs.npz')
    outputs = np.load(f'{args.dir}/outputs.npz')
    if os.path.isfile(f'{args.dir}/activations.npz'):
        activations = np.load(f'{args.dir}/activations.npz')
    else:
        activations = None

    manual_types, manual_offsets = _parse_input_maps(args, inputs.files)

    # Load as float64 for uniform handling, but preserve original dtypes for type inference
    test_input_original_dtypes = [inputs[x].dtype for x in inputs.files]

    if args.debug:
        test_inputs, test_outputs, graph = generate_debug_config(inputs, outputs, activations, graph)
    else:
        test_inputs = [inputs[x].reshape(-1).astype(np.float64) for x in inputs.files]
        test_outputs = [outputs[x].reshape(-1).astype(np.float64) for x in outputs.files]

        # WIESEP: Hack to get CI running because only one specific array is used
        if "WaveFormer" in args.dir:
            test_inputs = [test_inputs[0]]
            test_outputs = [test_outputs[-2]]

    entry = get_harness_platform(args.platform)
    platform, sign_prop = map_platform(args.platform)

    if entry.set_cores is not None:
        entry.set_cores(platform, args.cores)

    log.debug(f"Platform: {platform} (sign: {sign_prop})")

    log.debug("Platform Engines:")
    for engine in platform.engines:
        log.debug(f" - {engine.name}: {engine}")

    input_types = {}
    input_offsets = {}

    for index, (name, values) in enumerate(zip(inputs.files, test_inputs)):
        if values.size == 0 and not args.tiled:
            continue

        if name in manual_types:
            _type = manual_types[name]
            offset = manual_offsets[name]

            # Check if the provided values fit into the dereferenced type
            vals = values.astype(np.int64) - offset
            if not _type.check_promotion(vals):
                lo, hi = _type.type_min, _type.type_max
                raise RuntimeError(f"Provided type '{_type.type_name}' with offset {offset} "
                                   f"does not match input values in range [{vals.min()}, {vals.max()}] "
                                   f"(expected range [{lo}, {hi}])")

            # Suggest a smaller fitting type if possible
            fitting_types = [
                t for t in sorted(integer_data_types, key = lambda x: x.type_width) if t.check_promotion(vals)
            ]
            if fitting_types and fitting_types[0] is not _type:
                log.warning(f"Data spans [{int(vals.min())}, {int(vals.max())}], "
                            f"which would fit in '{fitting_types[0].type_name}', "
                            f"but user forced '{_type.type_name}'.")

            _type = pointer_class(_type)
        else:
            original_dtype = test_input_original_dtypes[index] if index < len(test_input_original_dtypes) else None
            _type, offset = infer_type_and_offset(values, sign_prop, original_dtype = original_dtype)

        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            scheduler = _mock_scheduler if args.tiled else None,
                            deeploy_state_dir = os.path.join(args.dumpdir, "deeployStates"),
                            input_offsets = input_offsets)

    verbosity_cfg = CodeGenVerbosity(None)

    if args.tiled:
        deployer = _tile(deployer, entry, args)

        verbosity_cfg.tiling_profiling = args.profileTiling
        verbosity_cfg.microbenchmark_profiling = args.profileMicrobenchmark
    else:
        if entry.emulate_cmsis_requant and not any(test in args.dir for test in _CMSIS_REQUANT_EXEMPT_TESTS):
            deployer.lowering_optimizer.passes.insert(0, EmulateCMSISRequantPass())

        if entry.supports_profiling:
            verbosity_cfg.untiled_profiling = args.profile_untiled
            verbosity_cfg.microbenchmark_profiling = args.profileMicrobenchmark

    log.debug(f"Deployer: {deployer}")

    if args.tiled and args.shouldFail:
        _expect_failure(lambda: deployer.generate_function(verbosity_cfg),
                        "Code Generation test ended, failed as expected!")
        return

    # Parse graph and infer output levels and signedness
    deployer.prepare(verbosity_cfg)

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


def _add_tiling_args(parser: argparse.ArgumentParser, platform: str | None) -> None:
    """Add the tiler's options and the platform's own."""
    parser.add_argument('--defaultMemLevel',
                        metavar = 'defaultMemLevel',
                        dest = 'defaultMemLevel',
                        type = str,
                        default = "L2",
                        help = 'Set default memory level\n')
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
    parser.add_argument('--plotMemAlloc',
                        action = 'store_true',
                        help = 'Turn on plotting of the memory allocation and save it in the deeployState folder\n')

    if platform is not None:
        add_tiling_args = get_harness_platform(platform).add_tiling_args
        if add_tiling_args is not None:
            add_tiling_args(parser)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the generator's options; ``--tiled`` adds the tiler's."""
    pre_parser = argparse.ArgumentParser(add_help = False)
    pre_parser.add_argument('-p', dest = 'platform')
    pre_parser.add_argument('--tiled', action = 'store_true')
    known, _ = pre_parser.parse_known_args(argv)

    parser = TestGeneratorArgumentParser(description = "Deeploy Code Generation Utility.")
    parser.add_argument('--tiled', action = 'store_true', help = 'Tile the network\n')
    parser.add_argument('--debug',
                        dest = 'debug',
                        action = 'store_true',
                        default = False,
                        help = 'Enable debugging mode\n')
    parser.add_argument('--profileMicrobenchmark',
                        action = 'store_true',
                        dest = 'profileMicrobenchmark',
                        default = False,
                        help = 'Wrap each layer with perf-counter microbenchmark\n')
    parser.add_argument('--input-type-map',
                        nargs = '*',
                        default = [],
                        type = str,
                        help = '(Optional) mapping of input names to data types. '
                        'If not specified, types are inferred from the input data. '
                        'Example: --input-type-map input_0=int8_t input_1=float32_t ...')
    parser.add_argument('--input-offset-map',
                        nargs = '*',
                        default = [],
                        type = str,
                        help = '(Optional) mapping of input names to offsets. '
                        'If not specified, offsets are set to 0. '
                        'Example: --input-offset-map input_0=0 input_1=128 ...')
    parser.add_argument('--shouldFail', action = 'store_true')
    parser.add_argument("--cores",
                        type = int,
                        default = 1,
                        help = "Number of cores on which the network is run. Default: 1.")

    if known.tiled:
        _add_tiling_args(parser, known.platform)
    else:
        parser.add_argument('--profileUntiled',
                            action = 'store_true',
                            dest = 'profile_untiled',
                            default = False,
                            help = 'Profile Untiled for L2\n')

    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    """Generate the network given with ``-t``.

    With ``--shouldFail`` the generation must fail: untiled at any
    step, tiled in code generation, once the deployer is built.
    """
    if args.shouldFail and not args.tiled:
        _expect_failure(lambda: generate_network(args), "Network generation ended, failed as expected!")
    else:
        generate_network(args)
