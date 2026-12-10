# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

import numpy.typing as npt
import onnx_graphsurgeon as gs

from Deeploy.AbstractDataTypes import BaseType, Pointer, pointer_class
from Deeploy.CommonExtensions.DataTypes import minimal_integer_type
from Deeploy.DeeployTypes import NetworkContext, NetworkDeployer, NodeParser, NodeTemplate, NodeTypeChecker, \
    ONNXLayer, OperatorRepresentation, VariableBuffer
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import MemoryDeployerWrapper, \
    MemoryPlatformWrapper
from Deeploy.MemoryLevelExtension.OptimizationPasses.MemoryLevelAnnotationPasses import AnnotateDefaultMemoryLevel, \
    AnnotateIOMemoryLevel
from Deeploy.Targets.PULPOpen.Deployer import PULPDeployer
from Deeploy.Targets.PULPOpen.Platform import MemoryPULPPlatform, pulp_optimizer
from Deeploy.Targets.Snitch.Deployer import SnitchDeployer
from Deeploy.Targets.Snitch.Platform import SnitchPlatform, snitch_optimizer
from Deeploy.TilingExtension.MemoryConstraints import MemoryConstraint, NodeMemoryConstraint, \
    PatternMemoryConstraints, TensorMemoryConstraint
from Deeploy.TilingExtension.MemoryScheduler import MemoryBlock
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerExtension import MemoryMap, TilerDeployerWrapper, TilingSolution
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, TilingSchedule, VariableReplacementScheme

from .tilingUtils import DBOnlyL3Tiler, DBTiler, SBTiler

memcpy_template = NodeTemplate("""
memcpy((void *)${dest}, (void *)${src}, ${size});
""")


# Same interface as NodeTypeChecker but allow any input type and the
# output type matches the input type.
class MemcpyTypeChecker(NodeTypeChecker):

    def __init__(self):
        super().__init__([], [])

    def type_infer_output(self, ctxt: NetworkContext, node: gs.Node, op_repr: OperatorRepresentation) -> NetworkContext:
        assert len(node.inputs) == 1 and len(node.outputs) == 1
        buffer_in = ctxt.lookup(node.inputs[0].name)
        ctxt.annotate_type(node.outputs[0].name, buffer_in._type)
        return ctxt

    def type_check_node_inputs(self, ctxt: NetworkContext, node: gs.Node) -> bool:
        return True

    def type_infer_global_ctxt(self, ctxt: NetworkContext, node: gs.Node) -> NetworkContext:
        # Whatever it has already annotated, it's good
        return ctxt


class MemcpyTileConstraint(TileConstraint):

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        input_load_schedule = [{"src": abs_cube.rectangle} for abs_cube in absolute_output_cubes]
        output_load_schedule = [{"dest": abs_cube.rectangle} for abs_cube in absolute_output_cubes]
        input_offsets, output_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                              ["src", "dest"])

        def size(abs: AbsoluteHyperRectangle, buffer: VariableBuffer) -> int:
            return math.prod(abs.rectangle.dims) * (buffer._type.referenced_type.type_width // 8)

        buffer_src = ctxt.lookup(op_repr['src'])
        assert isinstance(buffer_src, VariableBuffer)

        replacements: dict[str, list[int]] = {"size": [size(abs, buffer_src) for abs in absolute_output_cubes]}
        replacement_types = {key: pointer_class(minimal_integer_type(values)) for key, values in replacements.items()}

        return VariableReplacementScheme(replacements,
                                         replacement_types), TilingSchedule(input_offsets, output_offsets,
                                                                            input_load_schedule, output_load_schedule)


class MemcpyParser(NodeParser):

    def parse_node(self, node: gs.Node) -> bool:
        return len(node.inputs) == 1 and len(node.outputs) == 1

    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        assert len(node.inputs) == 1 and len(node.outputs) == 1
        src = ctxt.lookup(node.inputs[0].name)
        self.op_repr['src'] = src.name
        self.op_repr['dest'] = ctxt.lookup(node.outputs[0].name).name
        self.op_repr['size'] = math.prod(src.shape) * (src._type.referenced_type.type_width // 8)
        return ctxt, True


class MemcpyLayer(ONNXLayer):
    pass


def generate_graph(node_count: int, shape: tuple[int, ...], dtype: npt.DTypeLike) -> gs.Graph:
    assert node_count > 0

    tensor_in = gs.Variable(name = "input_0", dtype = dtype, shape = shape)

    nodes = []
    for i in range(node_count):
        tensor_out = gs.Variable(name = f"out_{i}", dtype = dtype, shape = shape)
        nodes.append(gs.Node("Memcpy", f"memcpy_{i}", {}, [tensor_in], [tensor_out]))
        tensor_in = tensor_out

    return gs.Graph(nodes, [nodes[0].inputs[0]], [nodes[-1].outputs[0]], "dma_test_graph")


def generate_tiling(ctxt: NetworkContext, memory_start: str, memory_order: list[str], memory_hierarchy: MemoryHierarchy,
                    input_shape: tuple[int, ...], tile_shape: tuple[int, ...], graph: gs.Graph, _type: BaseType,
                    doublebuffer: bool) -> tuple[TilingSolution, MemoryMap]:
    assert memory_start in memory_order
    memory_start_index = memory_order.index(memory_start)

    if memory_start_index + 1 < len(memory_order):
        memory_multibuffer = memory_order[memory_order.index(memory_start) + 1]
    else:
        memory_multibuffer = None

    if memory_start_index + 2 < len(memory_order):
        single_tile_memories = memory_order[memory_start_index + 2:]
    else:
        single_tile_memories = []

    input_size = math.prod(input_shape)
    tile_size = math.prod(tile_shape)

    def assert_fits_in_memory(size: int, memory: str) -> None:
        memory_size = memory_hierarchy.memory_levels[memory].size
        assert size <= memory_size, f"The required tensor space is too big for the {memory} memory. Required space: {size}, memory space: {memory_size}"

    input_size_in_bytes = input_size * (_type.type_width // 8)
    assert_fits_in_memory(2 * input_size_in_bytes, memory_start)

    tile_size_in_bytes = tile_size * (_type.type_width // 8)
    for memory in single_tile_memories:
        assert_fits_in_memory(2 * tile_size_in_bytes, memory)

    if doublebuffer:
        multi_buffer_coefficient = 2
    else:
        multi_buffer_coefficient = 1

    multibuffer_size_in_bytes = tile_size_in_bytes * multi_buffer_coefficient
    if memory_multibuffer is not None:
        assert_fits_in_memory(multibuffer_size_in_bytes + tile_size_in_bytes, memory_multibuffer)

    input_multibuffer_addr_space = (0, multibuffer_size_in_bytes)
    output_multibuffer_addr_space = (multibuffer_size_in_bytes, 2 * multibuffer_size_in_bytes)

    input_tile_addr_space = (0, tile_size_in_bytes)
    output_tile_addr_space = (tile_size_in_bytes, 2 * tile_size_in_bytes)

    # Tiling Solution

    tiling_solution = []

    def generate_memory_constraint(memory: str, shape: tuple[int, ...], multi_buffer_coefficient: int,
                                   addr_space: tuple[int, int] | None) -> MemoryConstraint:
        size = math.prod(shape)
        mc = MemoryConstraint(memory, size)
        mc.shape = shape
        mc.multi_buffer_coefficient = multi_buffer_coefficient
        if addr_space is not None:
            mc.addr_space = addr_space
        return mc

    for node in graph.nodes:
        input_memory_constraints = {}
        output_memory_constraints = {}
        for i, memory in enumerate(memory_order[memory_order.index(memory_start):]):
            if i == 0:
                input_mc = generate_memory_constraint(memory = memory,
                                                      shape = input_shape,
                                                      multi_buffer_coefficient = 1,
                                                      addr_space = None)
                output_mc = generate_memory_constraint(memory = memory,
                                                       shape = input_shape,
                                                       multi_buffer_coefficient = 1,
                                                       addr_space = None)
            elif i == 1:
                input_mc = generate_memory_constraint(memory = memory,
                                                      shape = tile_shape,
                                                      multi_buffer_coefficient = multi_buffer_coefficient,
                                                      addr_space = input_multibuffer_addr_space)
                output_mc = generate_memory_constraint(memory = memory,
                                                       shape = tile_shape,
                                                       multi_buffer_coefficient = multi_buffer_coefficient,
                                                       addr_space = output_multibuffer_addr_space)
            else:
                input_mc = generate_memory_constraint(memory = memory,
                                                      shape = tile_shape,
                                                      multi_buffer_coefficient = 1,
                                                      addr_space = input_tile_addr_space)
                output_mc = generate_memory_constraint(memory = memory,
                                                       shape = tile_shape,
                                                       multi_buffer_coefficient = 1,
                                                       addr_space = output_tile_addr_space)
            input_memory_constraints[memory] = input_mc
            output_memory_constraints[memory] = output_mc

        input_tensor_memory_constraint = TensorMemoryConstraint(tensor_name = node.inputs[0].name,
                                                                constraints = input_memory_constraints,
                                                                ctxt = ctxt)

        output_tensor_memory_constraint = TensorMemoryConstraint(tensor_name = node.outputs[0].name,
                                                                 constraints = output_memory_constraints,
                                                                 ctxt = ctxt)

        node_memory_constraint = NodeMemoryConstraint()
        node_memory_constraint.add_tensor_constraint(input_tensor_memory_constraint, 'input')
        node_memory_constraint.add_tensor_constraint(output_tensor_memory_constraint, 'output')

        pattern_memory_constraints = PatternMemoryConstraints()
        pattern_memory_constraints.add_constraint(node_memory_constraint)

        tiling_solution.append(pattern_memory_constraints)

    # Memory Map

    # Initialize an empty memory map
    memory_map = {memory: [[] for _ in range(len(graph.nodes) + 1)] for memory in memory_order}

    # Set memoryStart memory

    def append_memory_map_start(tensor_name: str, lifetime: tuple[int, int], addr_space: tuple[int, int]) -> None:
        memory_map[memory_start][-1].append(MemoryBlock(tensor_name, memory_start, lifetime, addr_space))

    addr_space_ping = (0, input_size_in_bytes)
    addr_space_pong = (input_size_in_bytes, 2 * input_size_in_bytes)

    ## First input tensor has a special lifetime (0, 0)
    append_memory_map_start(graph.nodes[0].inputs[0].name, (0, 0), addr_space_ping)

    for i, node in enumerate(graph.nodes):
        # Start with addrSpacePong because we used "Ping" for the first input tensor
        append_memory_map_start(node.outputs[0].name, (i, i + 1), addr_space_pong if i % 2 == 0 else addr_space_ping)

    ## Set the rest

    def set_memory_map_rest(memory: str, input_addr_space: tuple[int, int], output_addr_space: tuple[int, int]) -> None:
        for i, node in enumerate(graph.nodes):
            # Empirically concluded from looking at produced memory maps
            if i + 1 == len(graph.nodes):
                end_lifetime = i + 1
            else:
                end_lifetime = i

            memory_map[memory][i].extend([
                MemoryBlock(name = node.inputs[0].name,
                            level = memory,
                            lifetime = (i, i),
                            addr_space = input_addr_space),
                MemoryBlock(name = node.outputs[0].name,
                            level = memory,
                            lifetime = (i, end_lifetime),
                            addr_space = output_addr_space),
            ])

    if memory_multibuffer is not None:
        set_memory_map_rest(memory_multibuffer, input_multibuffer_addr_space, output_multibuffer_addr_space)

    for memory in single_tile_memories:
        set_memory_map_rest(memory, input_tile_addr_space, output_tile_addr_space)

    return tiling_solution, memory_map


def default_scheduler(graph: gs.Graph) -> list[list[gs.Node]]:
    return [[node] for node in graph.nodes]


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


def prepare_deployer_with_custom_tiling(deployer: NetworkDeployer, default_memory: str, target_memory: str,
                                        tile_shape: tuple[int, ...], doublebuffer: bool) -> None:
    # Decomposed deployer.prepare() to enter a custom tiling solution
    deployer.front_end()
    super(TilerDeployerWrapper, deployer).bind()

    tiling_solution, memory_map = generate_tiling(
        ctxt = deployer.ctxt,
        memory_start = default_memory,
        memory_order = [default_memory, target_memory],
        memory_hierarchy = deployer.platform.memory_hierarchy,
        input_shape = deployer.graph.inputs[0].shape,
        tile_shape = tile_shape,
        graph = deployer.graph,
        _type = deployer.input_types['input_0'].referenced_type,
        doublebuffer = doublebuffer,
    )
    deployer.tile(tiling_solution, memory_map)
    deployer.back_end()
    deployer.prepared = True
