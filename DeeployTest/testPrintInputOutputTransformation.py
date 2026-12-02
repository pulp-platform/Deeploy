# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from testUtils.platformMapping import map_deployer, map_platform
from testUtils.testRunner import TestGeneratorArgumentParser, get_paths
from testUtils.typeMapping import infer_type_and_offset

from Deeploy.CommonExtensions.CodeTransformationPasses.PrintInputs import PrintInputGeneration, PrintOutputGeneration
from Deeploy.MemoryLevelExtension.CodeTransformationPasses.PrintInputs import MemoryAwarePrintInputGeneration, \
    MemoryAwarePrintOutputGeneration
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import MemoryPlatform

if __name__ == "__main__":

    parser = TestGeneratorArgumentParser(
        description = "Deeploy Code Generation Utility with Print Input/Output Code Transformation")
    args = parser.parse_args()

    input_types = {}
    input_offsets = {}

    _GENDIRROOT = f'TEST_{args.platform.upper()}'
    _GENDIR, _TESTDIR, _TESTNAME = get_paths(args.dir, _GENDIRROOT)

    print("GENDIR    : ", _GENDIR)
    print("TESTDIR   : ", _TESTDIR)
    print("TESTNAME  : ", _TESTNAME)

    _deeploy_state_dir = os.path.join(_GENDIR, "TEST_PRINTINPUTOUTPUT", "deeployStates")

    inputs = np.load(f'{args.dir}/inputs.npz')
    outputs = np.load(f'{args.dir}/outputs.npz')
    onnx_graph = onnx.load_model(f'{_TESTDIR}/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 1024000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = 512000)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = 128000)

    memory_hierarchy = MemoryHierarchy([l3, l2, l1])
    memory_hierarchy.set_default_memory_level("L3")
    default_target_memory_level = l1

    platform, sign_prop = map_platform(args.platform)

    for engine in platform.engines:
        for mapping in engine.mapping:
            for map in engine.mapping[mapping].maps:
                for binding in map.bindings:
                    if isinstance(platform, MemoryPlatform):
                        binding.code_transformer.passes += [
                            MemoryAwarePrintInputGeneration(default_target_memory_level),
                            MemoryAwarePrintOutputGeneration(default_target_memory_level),
                        ]
                    else:
                        binding.code_transformer.passes += [
                            PrintInputGeneration(),
                            PrintOutputGeneration(),
                        ]

    test_inputs = [inputs[x].reshape(-1).astype(np.float64) for x in inputs.files]
    test_outputs = [outputs[x].reshape(-1).astype(np.float64) for x in outputs.files]
    for index, num in enumerate(test_inputs):
        _type, offset = infer_type_and_offset(num, sign_prop)
        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            deeploy_state_dir = _deeploy_state_dir,
                            input_offsets = input_offsets)

    deployer.generate_function()

    print("Print Input/Output Test passed.")
