# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import os
import sys

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from test_utils.code_generate import generate_test_network
from test_utils.graph_debug import generate_debug_config
from test_utils.platform_mapping import map_deployer, map_platform
from test_utils.testRunner import TestGeneratorArgumentParser
from test_utils.type_mapping import infer_type_and_offset, parse_data_type

from deeploy.abstract_data_types import pointer_class
from deeploy.common.data_types import integer_data_types
from deeploy.common.optimization_passes.topology_optimization_passes.debug_passes import EmulateCMSISRequantPass
from deeploy.deeploy_types import _no_verbosity
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.plugins import find_platform_plugin
from deeploy.targets.pulpopen.platform import PULPClusterEngine, PULPPlatform


def generate_network(args):
    log.debug("Arguments: %s", args)

    onnx_graph = onnx.load_model(f'{args.dir}/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    inputs = np.load(f'{args.dir}/inputs.npz')
    outputs = np.load(f'{args.dir}/outputs.npz')
    if os.path.isfile(f'{args.dir}/activations.npz'):
        activations = np.load(f'{args.dir}/activations.npz')
    else:
        activations = None

    # build {name, type} and {name, offset} maps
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
        inputs.files
    ), f"Unknown input names in overrides: {manual_keys - set(inputs.files)} (Valid names are: {set(inputs.files)})"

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

    platform, sign_prop = map_platform(args.platform)

    clusters = [engine for engine in platform.engines if isinstance(engine, PULPClusterEngine)]
    for cluster in clusters:
        cluster.n_cores = args.cores

    input_types = {}
    input_offsets = {}

    log.debug(f"Platform: {platform} (sign: {sign_prop})")

    log.debug("Platform Engines:")
    for engine in platform.engines:
        log.debug(f" - {engine.name}: {engine}")

    for index, (name, values) in enumerate(zip(inputs.files, test_inputs)):
        if np.prod(values.shape) == 0:
            continue

        if name in manual_keys:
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

    _deeploy_state_dir = os.path.join(args.dumpdir, "deeployStates")

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            deeploy_state_dir = _deeploy_state_dir,
                            input_offsets = input_offsets)

    log.debug(f"Deployer: {deployer}")

    # Golden outputs follow CMSIS requantization, except on platforms
    # that implement it natively and for a few tests.
    plugin = find_platform_plugin(platform)
    emulate_cmsis_requant = plugin.emulate_cmsis_requant if plugin is not None else True
    exempt_tests = ("CNN_Linear1", "GEMM/Regular_RQPerRow", "MatMul/Regular_RQ")
    if emulate_cmsis_requant and not any(test in args.dir for test in exempt_tests):
        deployer.lowering_optimizer.passes.insert(0, EmulateCMSISRequantPass())

    verbosity_cfg = _no_verbosity
    if isinstance(platform, PULPPlatform):
        verbosity_cfg.untiled_profiling = args.profile_untiled
        verbosity_cfg.microbenchmark_profiling = args.profileMicrobenchmark

    # Parse graph and infer output levels and signedness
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


if __name__ == '__main__':

    parser = TestGeneratorArgumentParser(description = "Deeploy Code Generation Utility.")
    parser.add_argument('--debug',
                        dest = 'debug',
                        action = 'store_true',
                        default = False,
                        help = 'Enable debugging mode\n')
    parser.add_argument('--profileUntiled',
                        action = 'store_true',
                        dest = 'profile_untiled',
                        default = False,
                        help = 'Profile Untiled for L2\n')
    parser.add_argument('--profileMicrobenchmark',
                        action = 'store_true',
                        dest = 'profileMicrobenchmark',
                        default = False,
                        help = 'Wrap each layer with PULP perf-counter microbenchmark\n')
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
    parser.add_argument(
        "--cores",
        type = int,
        default = 1,
        help =
        "Number of cores on which the network is run. Currently, required for im2col buffer sizing on Siracusa. Default: 1.",
    )
    parser.set_defaults(shouldFail = False)

    args = parser.parse_args()

    try:
        generate_network(args)
    except Exception as e:
        if args.shouldFail:
            print("\033[92mNetwork generation ended, failed as expected!\033[0m")
            sys.exit(0)
        else:
            raise e

    if args.shouldFail:
        raise RuntimeError("Expected to fail!")
