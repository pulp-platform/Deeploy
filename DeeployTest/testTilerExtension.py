# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import os
from collections import OrderedDict

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from testUtils.platformMapping import map_deployer, map_platform, setup_memory_platform
from testUtils.testRunner import TestGeneratorArgumentParser
from testUtils.typeMapping import infer_type_and_offset

from Deeploy.DeeployTypes import GlobalDefinition, NetworkDeployer, ONNXLayer, Schedule, TransientBuffer
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import MemoryDeployerWrapper
from Deeploy.MemoryLevelExtension.OptimizationPasses.MemoryLevelAnnotationPasses import AnnotateDefaultMemoryLevel, \
    AnnotateIOMemoryLevel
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


def get_memory_occupation(ctxt, tiled_tensors, memory_level):

    occupation = 0

    for tensor in ctxt.global_objects.values():

        if isinstance(tensor, GlobalDefinition):
            continue

        if tensor._memoryLevel == memory_level and tensor._users != []:
            occupation += np.prod(tensor.shape) * (tensor._type.referenced_type.type_width // 8)

    for tensor in tiled_tensors.values():
        for memory_constraint in tensor.memory_constraints.values():
            if memory_constraint.memory_level == memory_level:

                if not isinstance(ctxt.lookup(tensor.tensor_name), TransientBuffer):
                    type_width = (ctxt.lookup(tensor.tensor_name)._type.referenced_type.type_width // 8)
                else:
                    type_width = 1

                delta = memory_constraint.multi_buffer_coefficient * memory_constraint.size * type_width
                occupation += delta

    return occupation


def validate_solution(schedule: Schedule, tiling_schedule: Schedule, memory_hierarchy: MemoryHierarchy):

    assert len(schedule) == len(tiling_schedule), "ERROR: schedule and tilingSchedule don't have the same length"

    for pattern, tiling_pattern in zip(schedule, tiling_schedule):
        sub_graph = gs.Graph(nodes = pattern)
        pattern_tensors = set([key for key, value in sub_graph.tensors().items() if ctxt.lookup(key)._deploy])

        # intermediateTensors are all tensors that are used and produced by the pattern.
        # Including transient Buffers!
        used_tensors = set()
        produced_tensors = set()
        transient_tensors = set()

        for tensor in pattern_tensors:
            users = ctxt.lookup(tensor)._users

            for node in pattern:
                if node.name in users:
                    used_tensors.add(tensor)
                    break

        for node in pattern:
            output_tensors = {node.name for node in node.outputs}
            produced_tensors |= output_tensors

        for tensor_name, var_buffer in ctxt.local_objects.items():
            if isinstance(var_buffer, TransientBuffer):
                assert len(var_buffer._users) == 1
                if var_buffer._users[0] in pattern_tensors:
                    transient_tensors.add(tensor_name)

        for tiling_step in tiling_pattern.node_constraints:
            border_tensors = {
                tensor.tensor_name
                for tensor in tiling_step.tensor_memory_constraints.values()
                if len(tensor.memory_constraints) > 1
            }

            intermediate_tensors = pattern_tensors - border_tensors

            assert intermediate_tensors == ((used_tensors & produced_tensors) |
                                            transient_tensors), "ERROR in tilingSchedule!"
            assert border_tensors == (used_tensors - produced_tensors) | (produced_tensors -
                                                                          used_tensors), "ERROR in tilingSchedule!"

            l1_occupation = get_memory_occupation(ctxt, tiling_step.tensor_memory_constraints, "L1")
            assert l1_occupation <= memory_hierarchy.memory_levels['L1'].size, "L1 usage is too high!"

            l2_occupation = get_memory_occupation(ctxt, tiling_step.tensor_memory_constraints, "L2")
            assert l2_occupation <= memory_hierarchy.memory_levels['L2'].size, "L2 usage is too high!"


def setup_deployer(memory_hierarchy: MemoryHierarchy, graph: gs.Graph) -> NetworkDeployer:

    input_types = {}
    input_offsets = {}

    _deeploy_state_dir = os.path.join(args.dumpdir, "deeployStates")

    inputs = np.load(f'./{args.dir}/inputs.npz')
    tensors = graph.tensors()

    # Load as int64 and infer types later
    test_inputs = [inputs[x].reshape(-1).astype(np.int64) for x in inputs.files]

    platform, sign_prop = map_platform(args.platform)

    for index, num in enumerate(test_inputs):
        _type, offset = infer_type_and_offset(num, sign_prop)
        input_types[f"input_{index}"] = _type
        input_offsets[f"input_{index}"] = offset
        if "CNN_Linear2" in args.dir:
            input_offsets[f"input_{index}"] = 0

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            deeploy_state_dir = _deeploy_state_dir,
                            input_offsets = input_offsets,
                            scheduler = _mock_scheduler)

    memory_level_annotation_passes = [AnnotateIOMemoryLevel("L2"), AnnotateDefaultMemoryLevel(memory_hierarchy)]

    # Make the platform memory-level aware
    deployer.platform = setup_memory_platform(deployer.platform,
                                              memory_hierarchy,
                                              default_target_memory_level = memory_hierarchy.memory_levels["L1"])
    # Make the deployer memory-level aware
    deployer = MemoryDeployerWrapper(deployer, memory_level_annotation_passes)

    # Make the deployer tiler aware
    deployer = TilerDeployerWrapper(deployer)

    deployer.front_end()

    return deployer


if __name__ == '__main__':

    parser = TestGeneratorArgumentParser(description = "Test Utility for the Tiler Extension.")

    parser.add_argument('--l1', metavar = 'l1', dest = 'l1', type = int, default = 64000, help = 'Set L1 size\n')
    parser.add_argument('--shouldFail', action = 'store_true')
    parser.set_defaults(shouldFail = False)
    args = parser.parse_args()

    onnx_graph = onnx.load_model(f'./{args.dir}/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    # Instantiate Classes Requried for Memory Level Annotation Extension
    L3_2 = MemoryLevel(name = "L3.1", neighbour_names = ["L2"], size = 1024000)
    L3_1 = MemoryLevel(name = "L3.2", neighbour_names = ["L2"], size = 4000)
    l2 = MemoryLevel(name = "L2", neighbour_names = ["L3.1", "L3.2", "L1"], size = 512000)
    l1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = args.l1)

    memory_hierarchy = MemoryHierarchy([L3_1, L3_2, l2, l1])
    memory_hierarchy.set_default_memory_level("L2")

    deployer = setup_deployer(memory_hierarchy, graph)

    schedule = _filter_schedule(_mock_scheduler(graph), deployer.layer_binding)

    if args.shouldFail:
        with pytest.raises(Exception):
            tiling_schedule = deployer.tiler.compute_tiling_schedule(deployer.ctxt)

        print("Tiler test ended, failed as expected!")
    else:

        _ = deployer.generate_function()

        tiling_schedule = deployer.tiler._get_tiling_solution(deployer.tiler.tiler_model, deployer.ctxt,
                                                              deployer.tiler.tiler_model._collector,
                                                              deployer.tiler.symbolic_memory_constraints)

        ctxt = deployer.ctxt
        layer_binding = deployer.layer_binding
        schedule = _mock_scheduler(deployer.graph)

        validate_solution(schedule, tiling_schedule, memory_hierarchy)

        print("Tiler test ended, no memory violations!")
