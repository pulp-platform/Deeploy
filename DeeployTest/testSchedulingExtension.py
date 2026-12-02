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

from Deeploy.DeeployTypes import NetworkContext, NetworkDeployer, ONNXLayer, Schedule, StructBuffer, TransientBuffer, \
    VariableBuffer
from Deeploy.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.NetworkDeployers.MemoryLevelDeployer import MemoryDeployerWrapper
from Deeploy.OptimizationPasses.MemoryLevelAnnotationPasses import AnnotateDefaultMemoryLevel, AnnotateIOMemoryLevel
from Deeploy.TilingExtension.MemoryScheduler import MemoryBlock
from Deeploy.TilingExtension.TilerExtension import TilerDeployerWrapper, TilingSolution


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


def validate_tiling_topology_solution(schedule: Schedule, tiling_schedule: Schedule, memory_hierarchy: MemoryHierarchy):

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
                if len(tensor.memory_constraints.keys()) > 1
            }

            intermediate_tensors = pattern_tensors - border_tensors
            assert intermediate_tensors == ((used_tensors & produced_tensors) |
                                            transient_tensors), "ERROR in tilingSchedule!"

            assert border_tensors == (used_tensors - produced_tensors) | (produced_tensors -
                                                                          used_tensors), "ERROR in tilingSchedule!"

            l1_occupation = get_memory_occupation(ctxt, tiling_step.tensor_memory_constraints, "L1")
            assert l1_occupation <= memory_hierarchy.memory_levels['L1'].size, "L1 usage is too high"

            l2_occupation = get_memory_occupation(ctxt, tiling_step.tensor_memory_constraints, "L2")
            assert l2_occupation <= memory_hierarchy.memory_levels['L2'].size, "L2 usage is too high!"


def _find_blocks(memory_map: dict[str, list[list[MemoryBlock]]], name: str) -> list[MemoryBlock]:

    res = []

    for key, patterns in memory_map.items():
        for pattern in patterns:
            for block in pattern:
                if block.name == name:
                    res.append(block)

    return res


def validate_static_memory_layout_solution(ctxt: NetworkContext, memory_map: dict[str, list[list[MemoryBlock]]]):

    # SCHEREMO: Assert that every VariableBuffer and ConstantBuffer is fully allocated somewhere
    # SCHEREMO: This doesn't need to hold for depth-first tiling!
    for key, buf in {**ctxt.local_objects}.items():
        if not isinstance(buf, (VariableBuffer)) or isinstance(buf, TransientBuffer) or isinstance(buf, StructBuffer):
            continue

        # SCHEREMO: Exception for memory arenas
        if buf._users == []:
            continue

        blocks = _find_blocks(memory_map, key)

        if len(blocks) == 0:
            raise Exception(f"Didn't find any allocation of {key}")

        buf = ctxt.lookup(key)
        block_size = np.prod(buf.shape) * (buf._type.referenced_type.type_width // 8)

        block_found = False
        for block in blocks:
            size = block.addr_space[1] - block.addr_space[0]
            block_found |= (size == block_size)

        assert block_found, f"Didn't find full allocation of block {key}, expected {size} got {block_size}"


def validate_dynamic_memory_layout_solution(ctxt: NetworkContext, tiling_schedule: TilingSolution,
                                            memory_map: dict[str, list[list[MemoryBlock]]]):

    # SCHEREMO: Assert that tilingSchedule is implemented
    for pattern_idx, pattern_constraints in enumerate(tiling_schedule):
        for node_constraint in pattern_constraints.node_constraints:
            for tensor_constraint in node_constraint.tensor_memory_constraints.values():

                blocks = _find_blocks(memory_map, tensor_constraint.tensor_name)
                block_levels = [block.level for block in blocks]

                buf = ctxt.lookup(tensor_constraint.tensor_name)

                for memory_constraint in tensor_constraint.memory_constraints.values():

                    # SCHEREMO: Don't check static allocation
                    if buf._memoryLevel == memory_constraint.memory_level:
                        continue

                    assert memory_constraint.memory_level in block_levels, f"No constraint for {tensor_constraint.tensor_name} memoryLevel {memory_constraint.memory_level}"

                    pattern_blocks = memory_map[memory_constraint.memory_level][pattern_idx]

                    _block = [block for block in pattern_blocks if block.name == tensor_constraint.tensor_name]

                    assert len(
                        _block) == 1, f"{tensor_constraint.tensor_name} not exactly once in pattern {pattern_idx}!"

                    block = _block[0]
                    other_blocks = [oblock for oblock in pattern_blocks if oblock != block]

                    collisions = []
                    _buffer = ctxt.lookup(block.name)
                    for other in other_blocks:
                        _other_buffer = ctxt.lookup(other.name)
                        if (other.name in _buffer.alias_of) or (block.name in _other_buffer.alias_of):
                            collisions.append(False)
                            continue

                        collisions.append(block.collides(other))

                    assert not any(collisions), f"{block.name} collides with another block in pattern {pattern_idx}"

                    ctxt_size = memory_constraint.size * memory_constraint.multi_buffer_coefficient * (
                        buf._type.referenced_type.type_width // 8)
                    block_size = block.addr_space[1] - block.addr_space[0]

                    assert ctxt_size <= block_size, f"{tensor_constraint.tensor_name}'s expected size does not match!"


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

    deployer = map_deployer(platform,
                            graph,
                            input_types,
                            deeploy_state_dir = _deeploy_state_dir,
                            input_offsets = input_offsets,
                            scheduler = _mock_scheduler)

    memory_level_annotation_passes = [AnnotateDefaultMemoryLevel(memory_hierarchy), AnnotateIOMemoryLevel("L2")]

    # Make the deployer memory-level aware
    deployer.platform = setup_memory_platform(deployer.platform,
                                              memory_hierarchy,
                                              default_target_memory_level = memory_hierarchy.memory_levels["L1"])
    # Make the deployer memory-level aware
    deployer = MemoryDeployerWrapper(deployer, memory_level_annotation_passes)

    # Make the deployer tiler aware
    deployer = TilerDeployerWrapper(deployer)

    deployer.front_end()
    #deployer.midEnd()

    return deployer


def validate_effective_load(outer_memory_map: dict[str, list[list[MemoryBlock]]],
                            inner_memory_map: dict[str, list[list[MemoryBlock]]], memory_hierarchy: MemoryHierarchy):
    static_load_dict = {}
    max_addr = 0
    for level, patterns in outer_memory_map.items():
        max_addr = 0
        for pattern in patterns:
            for block in pattern:
                max_addr = max(max_addr, block.addr_space[1])
        static_load_dict[level] = max_addr

    dynamic_load_dict = {}
    max_addr = 0
    for level, patterns in inner_memory_map.items():
        max_addr = 0
        for pattern in patterns:
            for block in pattern:
                max_addr = max(max_addr, block.addr_space[1])
        dynamic_load_dict[level] = max_addr

    total_load_dict = {}
    for level in dynamic_load_dict.keys():
        total_load_dict[level] = static_load_dict[level] + dynamic_load_dict[level]

    for level, load in total_load_dict.items():
        assert memory_hierarchy.memory_levels[
            level].size > load, f"Effective memory layout does not fit {memory_hierarchy.memory_levels[level].size} in {level}"


def validate_dynamic_lifetimes(ctxt: NetworkContext, tiling_schedule: TilingSolution,
                               outer_memory_map: dict[str, list[list[MemoryBlock]]]):

    for pattern_idx, pattern in enumerate(tiling_schedule):
        for node_constraint in pattern.node_constraints:
            for tensor in node_constraint.tensor_memory_constraints.values():
                name = tensor.tensor_name

                buf = ctxt.lookup(name)
                if isinstance(buf, TransientBuffer) or ctxt.is_global(name):
                    continue

                blocks = _find_blocks(outer_memory_map, name)
                assert len(blocks) == 1, f"Found {name} more than once in static life time map!"

                block = blocks[0]
                assert (pattern_idx >= block.lifetime[0] and pattern_idx
                        <= block.lifetime[1]), f"Tile of {name} is used after deallocation of the static buffer!"


if __name__ == '__main__':

    parser = TestGeneratorArgumentParser(description = "Test Utility for the Scheduling Extension.")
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
    #memoryHierarchy.setDefaultMemoryLevel("L3.1")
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

        validate_tiling_topology_solution(schedule, tiling_schedule, memory_hierarchy)

        inner_memory_map = deployer.tiler.inner_memory_scheduler.memory_map
        outer_memory_map = deployer.tiler.outer_memory_scheduler.memory_map

        validate_static_memory_layout_solution(ctxt, outer_memory_map)
        validate_dynamic_memory_layout_solution(ctxt, tiling_schedule, inner_memory_map)

        validate_dynamic_lifetimes(ctxt, tiling_schedule, outer_memory_map)

        validate_effective_load(outer_memory_map, inner_memory_map, memory_hierarchy)

        print("Tiler test ended, no memory violations!")
