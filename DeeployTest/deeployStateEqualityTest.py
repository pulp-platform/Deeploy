# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import copy
import os

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from test_utils.platform_mapping import map_deployer, map_platform, setup_memory_platform
from test_utils.type_mapping import infer_type_and_offset

from deeploy.deeploy_types import NetworkContext, StructBuffer, VariableBuffer, _backend_post_binding_filename, \
    _middleware_pre_lowering_filename
from deeploy.memory_hierarchy.memory_levels import MemoryHierarchy, MemoryLevel
from deeploy.memory_hierarchy.network_deployers.memory_level_deployer import MemoryDeployerWrapper

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description = "Test Utility for the State Equality Check.")
    parser.add_argument('-t',
                        metavar = 'testdir',
                        dest = 'dir',
                        type = str,
                        default = './Tests/Models/CNN_Linear2',
                        help = 'Set the regression test\n')
    parser.add_argument('-d',
                        metavar = 'dumpdir',
                        dest = 'dumpdir',
                        type = str,
                        default = './TestFiles',
                        help = 'Set the output dump folder\n')
    parser.add_argument('-p',
                        metavar = 'platform',
                        dest = 'platform',
                        type = str,
                        default = "QEMU-ARM",
                        help = 'Choose the target Platform\n')
    args = parser.parse_args()

    _deeploy_state_dir = os.path.join("./TEST_STATE_EQUALITY_DeeployState", args.platform, args.dir)

    onnx_graph = onnx.load_model(f'./{args.dir}/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    input_types = {}
    input_offsets = {}

    inputs = np.load(f'./{args.dir}/inputs.npz')
    tensors = graph.tensors()

    # Load as int64 and infer types later
    test_inputs = [inputs[x].reshape(-1).astype(np.int64) for x in inputs.files]

    platform, sign_prop = map_platform(args.platform)

    for index, num in enumerate(test_inputs):
        _type, offset = infer_type_and_offset(num, sign_prop)
        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            deeploy_state_dir = _deeploy_state_dir,
                            input_offsets = input_offsets)

    # Instantiate Classes Requried for Memory Level Annotation Extension
    l3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 1024000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = 512000)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = 128000)

    memory_hierarchy = MemoryHierarchy([l3, l2, l1])
    memory_hierarchy.set_default_memory_level("L3")

    deployer.platform = setup_memory_platform(deployer.platform, memory_hierarchy, default_target_memory_level = l1)
    deployer = MemoryDeployerWrapper(deployer)

    deployer.generate_function()

    ctxt_post_binding_imported = NetworkContext.import_network_context(_deeploy_state_dir,
                                                                       _backend_post_binding_filename)
    ctxt_pre_lowering_imported = NetworkContext.import_network_context(_deeploy_state_dir,
                                                                       _middleware_pre_lowering_filename)

    memory_hierarchy = deployer.platform.memory_hierarchy
    default_memory_level = deployer.platform.memory_hierarchy.get_default_memory_level()

    for buffer_name, buffer in ctxt_post_binding_imported.global_objects.items():
        if isinstance(buffer, VariableBuffer) and not isinstance(buffer, StructBuffer):
            assert buffer._memoryLevel == default_memory_level.name, f"Tensor {buffer_name} in global scope is not annotated with the default memory level"

    for buffer_name, buffer in ctxt_post_binding_imported.local_objects.items():
        if isinstance(buffer, VariableBuffer) and not isinstance(buffer, StructBuffer):
            assert buffer._memoryLevel == default_memory_level.name, f"Tensor {buffer_name} in local scope is not annotated with the default memory level"

    assert not ctxt_pre_lowering_imported == deployer.ctxt, "Contexts are not supposed to be equal but are, test failed!"
    assert ctxt_post_binding_imported == deployer.ctxt, "Contexts are supposed to be equal but are not, test failed!"

    # Test if the equality fails correctly if we add a new buffer to the context
    dummy_buffer = VariableBuffer('dummyBuffer')
    altered_ctxt1 = copy.deepcopy(deployer.ctxt)
    altered_ctxt1.global_objects[dummy_buffer.name] = dummy_buffer
    assert not ctxt_post_binding_imported == altered_ctxt1, "Contexts are not supposed to be equal but are, test failed!"

    # Test if the equality fails correctly if we modify a buffer of the context
    altered_ctxt2 = copy.deepcopy(deployer.ctxt)
    buffer_name = list(altered_ctxt2.global_objects.keys())[0]
    altered_ctxt2.global_objects[buffer_name].name = "meme"
    assert not ctxt_post_binding_imported == altered_ctxt2, "Contexts are not supposed to be equal but are, test failed!"

    print("Contexts equality test passed!")
