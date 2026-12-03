# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import subprocess

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from test_utils.code_generate import generate_test_network
from test_utils.platform_mapping import map_deployer, setup_memory_platform
from test_utils.testRunner import escape_ansi
from test_utils.type_mapping import infer_type_and_offset

from deeploy.deeploy_types import _no_verbosity
from deeploy.memory_hierarchy.memory_levels import MemoryHierarchy, MemoryLevel
from deeploy.memory_hierarchy.network_deployers.memory_level_deployer import MemoryDeployerWrapper
from deeploy.targets.pulpopen.platform import PULPPlatform
from deeploy.targets.pulpopen.templates.allocate_template import pulp_l1_allocate_template
from deeploy.targets.pulpopen.templates.free_template import pulp_l1_free_template

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description = "Test Utility for the Slice Operation.")
    parser.add_argument('--toolchain',
                        metavar = 'toolchain',
                        dest = 'toolchain',
                        type = str,
                        default = "LLVM",
                        help = 'Pick compiler toolchain')
    parser.add_argument('--toolchain_install_dir',
                        metavar = 'toolchain_install_dir',
                        dest = 'toolchain_install_dir',
                        type = str,
                        default = os.environ.get('LLVM_INSTALL_DIR'),
                        help = 'Pick compiler install dir')
    args = parser.parse_args()
    _TOOLCHAIN_DIR = os.path.normpath(args.toolchain_install_dir)

    sign_prop = False

    onnx_graph = onnx.load_model('./Tests/Kernels/Integer/Slice/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    inputs = np.load('./Tests/Kernels/Integer/Slice/inputs.npz')
    outputs = np.load(f'./Tests/Kernels/Integer/Slice/outputs.npz')
    tensors = graph.tensors()

    # Load as int64 and infer types later
    test_inputs = [inputs[x].reshape(-1).astype(np.int64) for x in inputs.files]
    test_outputs = [outputs[x].reshape(-1).astype(np.int64) for x in outputs.files]

    input_types = {}
    input_offsets = {}

    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 1024000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = 512000)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = 128000)

    memory_hierarchy = MemoryHierarchy([l3, l2, l1])
    memory_hierarchy.set_default_memory_level("L2")

    platform = PULPPlatform()

    for index, num in enumerate(test_inputs):
        _type, offset = infer_type_and_offset(num, sign_prop)
        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset

    deployer = map_deployer(platform, graph, input_types, input_offsets = input_offsets)
    # Make the platform memory-level aware
    deployer.platform = setup_memory_platform(deployer.platform, memory_hierarchy, default_target_memory_level = l1)
    # Make the deployer memory-level aware
    deployer = MemoryDeployerWrapper(deployer)

    # Go through flow
    deployer.front_end()
    deployer.parse(deployer.default_channels_first)

    deployer.ctxt.lookup('onnxSlice_5_tensor')._memoryLevel = "L1"
    deployer.ctxt.lookup('onnxSlice_5_tensor').alloc_template = pulp_l1_allocate_template
    deployer.ctxt.lookup('onnxSlice_5_tensor').dealloc_template = pulp_l1_free_template

    deployer.mid_end()

    deployer.code_transform()
    deployer.prepared = True
    deployer.generate_inference_code()

    # Offset the values if signprop
    if sign_prop:
        test_inputs = [value - input_offsets[f"input_{i}"] for i, value in enumerate(test_inputs)]

        for i, values in enumerate(test_outputs):
            buffer = deployer.ctxt.lookup(f"output_{i}")
            is_float = buffer._type.referenced_type.type_name == "float32_t"
            if not is_float and not buffer._signed:
                values -= buffer.n_levels // 2

    generate_test_network(deployer, test_inputs, test_outputs, 'TEST_SIRACUSA/Tests/Kernels/Integer/Slice',
                          _no_verbosity)

    os.system(
        f"$CMAKE -DTOOLCHAIN={args.toolchain} -DTOOLCHAIN_INSTALL_DIR={_TOOLCHAIN_DIR}  -DTESTNAME=Slice -DGENERATED_SOURCE=TEST_SIRACUSA/Tests/Kernels/Integer/Slice -Dplatform=Siracusa -B TEST_SIRACUSA/build -DNUM_CORES=1 .."
    )
    process = subprocess.Popen(["$CMAKE --build TEST_SIRACUSA/build --target gvsoc_Slice"],
                               stdout = subprocess.PIPE,
                               stderr = subprocess.STDOUT,
                               shell = True,
                               encoding = 'utf-8')
    file_handle = open('out.txt', 'a')
    file_handle.write(
        f"################## Testing Tests/Kernels/Integer/Slice on SIRACUSA Platform ##################\n")

    result = ""
    while True:
        output = process.stdout.readline()
        if output == '' and process.poll() is not None:
            break
        if output:
            result += output
            file_handle.write(f"{escape_ansi(output)}")

    print(result.strip())

    file_handle.write("")
    file_handle.close()

    if not "Errors: 0 out of " in result:
        raise RuntimeError(f"Found an error in Tests/Kernels/Integer/Slice")
