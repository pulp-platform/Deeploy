# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

# Create Monad that take a Deployer and make it TilerAware
# Define Tiler Obj centralize all tilling related functionalities for a given deployer.
# Like Template-T-Obj mapping, propagate cst, graph edition, etc

import copy
import csv
import os
import subprocess
from collections import OrderedDict
from typing import Literal

import numpy as np
import onnx_graphsurgeon as gs
import plotly.graph_objects as go
import plotly.io as pio
from ortools.constraint_solver.pywrapcp import IntVar, SolutionCollector

import Deeploy.CommonExtensions.DataTypes as BasicDataTypes
from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.NetworkDeployers.NetworkDeployerWrapper import NetworkDeployerWrapper
from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, NodeBinding, NodeTemplate, ONNXLayer, Schedule, \
    SubGraph, TransientBuffer
from Deeploy.Logging import DEFAULT_LOGGER as log
from Deeploy.Logging import SUCCESS_MARK
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import MemoryDeployerWrapper, \
    MemoryLevelAwareDeployer, MemoryPlatform, MemoryPlatformWrapper, TargetMemoryLevelMapping
from Deeploy.TilingExtension.GenericFlow import GenericFlowState
from Deeploy.TilingExtension.MemoryConstraintFlows import GraphMemoryConstraintFlow, TensorMemLevelTuple, \
    convert_flow_state2_node_memory_constraint
from Deeploy.TilingExtension.MemoryConstraints import MemoryConstraint, NodeMemoryConstraint, \
    PatternMemoryConstraints, TensorMemoryConstraint
from Deeploy.TilingExtension.MemoryScheduler import MemoryBlock, MemoryScheduler
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel

TilingSolution = list[PatternMemoryConstraints]
MemoryMap = dict[str, list[list[MemoryBlock]]]

_dealloc_template = NodeTemplate("")


class Tiler():
    """Tiler for a computation graphs with memory-aware optimization.

    The Tiler class provides functionality for tiling operations to fit within
    memory constraints of target hardware platforms. It performs memory allocation, constraint
    solving, and scheduling to optimize execution within hierarchical memory systems.

    Parameters
    ----------
    memory_hierarchy : MemoryHierarchy
        The memory hierarchy specification defining available memory levels and their capacities.

    Attributes
    ----------
    arena_name : str
        Name prefix for memory arena buffers.
    memory_scheduler_class : Type[MemoryScheduler]
        Class type for memory scheduler instances.
    memory_hierarchy : MemoryHierarchy
        The memory hierarchy configuration.
    tiler_model : Optional[TilerModel]
        The constraint solver model for tiling optimization.
    inner_memory_scheduler : MemoryScheduler
        Scheduler for inner memory level allocation.
    outer_memory_scheduler : MemoryScheduler
        Scheduler for outer memory level allocation.
    symbolic_memory_constraints : Optional[List[PatternMemoryConstraints]]
        Symbolic memory constraints for the tiling problem.
    visualize_memory_alloc : bool
        Flag to enable memory allocation visualization.
    memory_alloc_strategy : {"TetrisRandom", "TetrisCo-Opt", "MiniMalloc"}
        Strategy for memory allocation.
    search_strategy : {"min", "max", "random-max"}
        Search strategy for constraint solving.

    Examples
    --------
    >>> L3 = MemoryLevel(name = "L3", neighbour_names = ["L2"], size = 1024000)
    >>> L2 = MemoryLevel(name = "L2", neighbour_names = ["L3", "L1"], size = 512000)
    >>> L1 = MemoryLevel(name = "L1", neighbour_names = ["L2"], size = 128000)
    >>> memory_hierarchy = MemoryHierarchy([L3, L2, L1])
    >>> memory_hierarchy.setDefaultMemoryLevel("L3")
    >>> tiler = Tiler(hierarchy)
    >>> tiler.memoryAllocStrategy = "MiniMalloc"
    >>> solution = tiler.computeTilingSchedule(context)
    """

    arena_name = "MEMORYARENA"
    memory_scheduler_class: type[MemoryScheduler] = MemoryScheduler

    _MINIMALLOC_INPUT_FILENAME = "input_minimalloc"
    _MINIMALLOC_OUTPUT_FILENAME = "output_minimalloc"

    # Initialize with the list of TemplateTCFbinding
    def __init__(self, memory_hierarchy: MemoryHierarchy, test_name: str | None = None, work_dir: str | None = None):
        """Initialize the Tiler with a memory hierarchy.

        Parameters
        ----------
        memory_hierarchy : MemoryHierarchy
            The memory hierarchy specification defining available memory levels.
        test_name : Optional[str], optional
            Optional name for the test case, used for file naming. Defaults to None.
        work_dir : Optional[str], optional
            Optional working directory for temporary files. Defaults to None.
        """

        self.memory_hierarchy = memory_hierarchy
        self.tiler_model: TilerModel | None = None
        self.inner_memory_scheduler = self.memory_scheduler_class("_inner", tile_scheduler = True)
        self.outer_memory_scheduler = self.memory_scheduler_class("_outer", tile_scheduler = False)
        self.symbolic_memory_constraints: list[PatternMemoryConstraints] | None = None

        self._worst_case_buffer_size: dict[str, int] = {}

        self.visualize_memory_alloc: bool = False
        self.memory_alloc_strategy: Literal["TetrisRandom", "TetrisCo-Opt", "MiniMalloc"] = "TetrisRandom"
        self.search_strategy: Literal["min", "max", "random-max"] = "random-max"

        if work_dir is not None:
            os.makedirs(work_dir, exist_ok = True)
            minimalloc_base = os.path.join(work_dir, self._MINIMALLOC_INPUT_FILENAME)
            minimalloc_output_base = os.path.join(work_dir, self._MINIMALLOC_OUTPUT_FILENAME)
        else:
            minimalloc_base = self._MINIMALLOC_INPUT_FILENAME
            minimalloc_output_base = self._MINIMALLOC_OUTPUT_FILENAME

        if test_name is not None:
            # VJUNG: Sanitize path
            safe_test_name = test_name.replace("/", "_").replace("\\", "_")
            self._minimalloc_input = f"{minimalloc_base}_{safe_test_name}"
            self._minimalloc_output = f"{minimalloc_output_base}_{safe_test_name}"
        else:
            self._minimalloc_input = minimalloc_base
            self._minimalloc_output = minimalloc_output_base

    @property
    def worst_case_buffer_size(self):
        """Get the worst-case buffer sizes for each memory level.

        Returns
        -------
        Dict[str, int]
            Dictionary mapping memory level names to their worst-case buffer sizes in bytes.
        """
        return self._worst_case_buffer_size

    def plot_memory_alloc(self, memory_map: dict[str, list[list[MemoryBlock]]], ctxt: NetworkContext,
                          deeploy_state_dir: str, memory_hierarchy: MemoryHierarchy):
        """Generate interactive visualization of memory allocation patterns.

        Creates an HTML file with Plotly visualizations showing memory allocation
        over time for each memory level in the hierarchy.

        Parameters
        ----------
        memory_map : Dict[str, List[List[MemoryBlock]]]
            Memory allocation map containing blocks for each memory level and time step.
        ctxt : NetworkContext
            Network context containing buffer information.
        deeploy_state_dir : str
            Directory path where the visualization HTML file will be saved.
        memory_hierarchy : MemoryHierarchy
            Memory hierarchy configuration for the visualization.

        Notes
        -----
        Generates a file named 'memory_alloc.html' in the specified directory.
        Each memory level is visualized as a separate subplot showing buffer
        lifetimes and address space usage.
        """

        os.makedirs(os.path.abspath(deeploy_state_dir), exist_ok = True)
        memory_alloc_plot_path = os.path.abspath(os.path.join(deeploy_state_dir, f"memory_alloc.html"))

        add_trace_config = {"fill": "toself", "hoverinfo": "text", "mode": "lines", "line": dict(width = 2)}

        def plot_single_memory_level(memory_level: MemoryLevel):
            """ Generates a single Plotly subplot for a memory level. """
            fig = go.Figure()
            constant_buffers_offset = 0

            infinite_lifetime_buffers = [
                buffer for buffer in ctxt.global_objects.values()
                if not self.arena_name in buffer.name and isinstance(buffer, ConstantBuffer)
            ]

            constant_buffers_offset = 0
            for io_buffer in infinite_lifetime_buffers:
                if not io_buffer._memoryLevel == memory_level.name:
                    continue
                _io_size = np.prod(io_buffer.shape) * io_buffer._type.referenced_type.type_width // 8
                _max_lifetime = len(memory_map[memory_level.name])
                fig.add_trace(
                    go.Scatter(x = [-0.5, -0.5, _max_lifetime + 0.5, _max_lifetime + 0.5],
                               y = [
                                   constant_buffers_offset, constant_buffers_offset + _io_size,
                                   constant_buffers_offset + _io_size, constant_buffers_offset
                               ],
                               name = io_buffer.name,
                               text = io_buffer.name,
                               **add_trace_config))
                constant_buffers_offset += _io_size

            for memory_map_step in memory_map[memory_level.name]:
                for buffer in memory_map_step:
                    if not hasattr(buffer, "_addr_space") or buffer._addr_space is None:
                        log.warning(
                            f"Buffer {buffer.name} has no address space assigned, skipping it in the memory allocation plot."
                        )
                        continue

                    fig.add_trace(
                        go.Scatter(x = [
                            buffer._lifetime[0] - 0.5, buffer._lifetime[0] - 0.5, buffer._lifetime[1] + 0.5,
                            buffer._lifetime[1] + 0.5
                        ],
                                   y = [
                                       constant_buffers_offset + buffer._addr_space[0],
                                       constant_buffers_offset + buffer._addr_space[1],
                                       constant_buffers_offset + buffer._addr_space[1],
                                       constant_buffers_offset + buffer._addr_space[0]
                                   ],
                                   name = buffer.name,
                                   text = buffer.name,
                                   **add_trace_config))

            fig.update_xaxes(title_text = "Lifetime")
            fig.update_yaxes(title_text = "Address Space (Bytes)")
            fig.update_layout(title = f"Memory Allocation - {memory_level.name}", showlegend = False)

            fig.add_trace(
                go.Scatter(
                    x = [-0.5, len(memory_map[memory_level.name]) - 1.5],
                    y = [memory_level.size, memory_level.size],
                    name = f"{memory_level.name} Memory Size",
                    text = f"{memory_level.name} Memory Size",
                    line = dict(color = "red", width = 2, dash = "dash"),
                    fill = "toself",
                    hoverinfo = "text",
                    mode = "lines",
                ))

            return fig

        from Deeploy.TilingExtension.HtmlTemplates import get_html_memory_allocation_visualisation, get_subplot_html

        subplot_html = ""
        for memory_level_name in memory_map.keys():
            fig_json = pio.to_json(plot_single_memory_level(memory_hierarchy.memory_levels[memory_level_name]))
            subplot_html += get_subplot_html(fig_json, memory_level_name)

        output_html = get_html_memory_allocation_visualisation(subplot_html)

        with open(memory_alloc_plot_path, "w", encoding = "utf-8") as f:
            f.write(output_html)

    def _convert_ctxt_to_static_schedule(self, ctxt: NetworkContext,
                                         memory_map: dict[str, list[list[MemoryBlock]]]) -> NetworkContext:
        """Convert network context to use static memory allocation.

        Transforms the network context to use statically allocated memory arenas
        based on the computed memory map. Updates buffer allocation templates
        to reference specific offsets within memory arenas.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context to be updated.
        memory_map : Dict[str, List[List[MemoryBlock]]]
            Memory allocation map containing blocks for each memory level.

        Returns
        -------
        NetworkContext
            Updated network context with static memory allocation.

        Notes
        -----
        Creates memory arena buffers for each memory level and updates
        individual buffer allocation templates to use offsets within these arenas.
        """

        max_addr: dict[str, int] = {}

        for memory_level, pattern_list in memory_map.items():
            current_max = 0
            for node_list in pattern_list:
                block_names = [block.name for block in node_list]
                for node in node_list:

                    _buffer = ctxt.lookup(node.name)
                    # SCHEREMO: If alias buffers have zero cost, they don't contribute to the currentMax and their addrSpace is None
                    if _buffer.alias_of and (any(ctxt.is_global(a) for a in _buffer.alias_of)
                                             or any(a in block_names for a in _buffer.alias_of)):
                        continue

                    current_max = max(current_max, node._addr_space[1])

            max_addr[memory_level] = current_max
            self._worst_case_buffer_size[memory_level] = current_max

        for level, addr_space in max_addr.items():
            if addr_space == 0:
                continue

            arena_name = f"{self.arena_name}_{level}"

            scratch_buffer = ctxt.variable_buffer_cls(arena_name, [addr_space])
            scratch_buffer._type = pointer_class(BasicDataTypes.int8_t)
            ctxt.add(scratch_buffer, "global")
            scratch_buffer._instance = scratch_buffer._type(arena_name, ctxt)
            scratch_buffer._memoryLevel = level

            # JUNGVI: Memory Arena buffers should be allocated first since other variable global buffers may belong to a memory arena
            ctxt.global_objects.move_to_end(scratch_buffer.name, last = False)

        # SCHEREMO: Adapt homelevel tensors to their respective arena
        for memory_level, pattern_list in memory_map.items():
            if not ctxt.is_global(f"{self.arena_name}_{memory_level}"):
                continue
            static_buf = ctxt.lookup(f"{self.arena_name}_{memory_level}")
            for node_list in pattern_list:
                block_names = [block.name for block in node_list]
                for node in node_list:
                    tensor_name = node.name
                    _buffer = ctxt.lookup(tensor_name)

                    if _buffer._memoryLevel != memory_level:
                        continue

                    if _buffer.alias_of and ctxt.is_global(ctxt.dealias_buffer(tensor_name)):
                        continue

                    in_pattern_parents = [a for a in _buffer.alias_of if a in block_names]
                    if in_pattern_parents:
                        roots = {ctxt.dealias_buffer(p) for p in in_pattern_parents}
                        assert len(roots) == 1, (f"Buffer {tensor_name} has in-pattern alias parents with conflicting "
                                                 f"storage roots {sorted(roots)}")
                        parent_name = sorted(in_pattern_parents)[0]
                        alias_nodes = [node for node in node_list if node.name == parent_name]

                        assert len(alias_nodes) == 1, f"alias {parent_name} references more than one node!"

                        alias_node = alias_nodes[0]

                        _buffer.alloc_template = NodeTemplate(
                            " \
                        ${name} = (${type.type_name}) " +
                            f"((char*){str(static_buf._instance)} + {alias_node.addr_space[0]});")
                        _buffer.dealloc_template = _dealloc_template

                        continue

                    offset = node.addr_space[0]

                    _buffer.alloc_template = NodeTemplate(" \
                    ${name} = (${type.type_name}) " + f"((char*){str(static_buf._instance)} + {offset});")
                    _buffer.dealloc_template = _dealloc_template

        return ctxt

    def minimalloc(self, memory_map, ctxt, node_memory_constraint, capacity: int, memory_level: str):
        """Perform memory allocation using the MiniMalloc external tool.

        Interfaces with the external MiniMalloc memory allocator to compute
        optimal memory allocation for the given memory blocks and constraints.

        Parameters
        ----------
        memory_map : List[MemoryBlock]
            List of memory blocks to be allocated.
        ctxt : NetworkContext
            Network context containing buffer information.
        node_memory_constraint : Optional[NodeMemoryConstraint]
            Memory constraints for the current node, if available.
        capacity : int
            Total memory capacity available for allocation.
        memory_level : str
            Name of the memory level being allocated.

        Returns
        -------
        List[MemoryBlock]
            Updated memory blocks with assigned address spaces.

        Raises
        ------
        KeyError
            If MINIMALLOC_INSTALL_DIR environment variable is not set.
        subprocess.CalledProcessError
            If the MiniMalloc tool fails to execute successfully.

        Notes
        -----
        Requires the MiniMalloc tool to be installed and the MINIMALLOC_INSTALL_DIR
        environment variable to be set to the installation directory.
        """

        with open(f"{self._minimalloc_input}.csv", mode = "w", newline = "") as file:
            writer = csv.writer(file, lineterminator = "\n")
            writer.writerow(["id", "lower", "upper", "size"])
            for memory_block in memory_map:

                _buffer = ctxt.lookup(memory_block.name)
                if node_memory_constraint is None:
                    _buffer_size = _buffer.size if isinstance(
                        _buffer,
                        TransientBuffer) else np.prod(_buffer.shape) * (_buffer._type.referenced_type.type_width / 8)
                else:
                    if isinstance(_buffer, TransientBuffer):
                        _buffer_size = node_memory_constraint.tensor_memory_constraints[
                            memory_block.name].memory_constraints[memory_level].size
                    else:
                        _buffer_size = node_memory_constraint.tensor_memory_constraints[
                            memory_block.name].memory_constraints[memory_level].size * (
                                _buffer._type.referenced_type.type_width /
                                8) * node_memory_constraint.tensor_memory_constraints[
                                    memory_block.name].memory_constraints[memory_level].multi_buffer_coefficient

                writer.writerow([
                    memory_block.name,
                    str(memory_block.lifetime[0]),
                    str(memory_block.lifetime[1] + 1),
                    str(int(_buffer_size))
                ])

        try:
            minimalloc_install_dir = os.environ["MINIMALLOC_INSTALL_DIR"]
        except KeyError:
            raise KeyError("MINIMALLOC_INSTALL_DIR symbol not found!")

        minimalloc_output = subprocess.run([
            f"{minimalloc_install_dir}/minimalloc", f"--capacity={capacity}", f"--input={self._minimalloc_input}.csv",
            f"--output={self._minimalloc_output}.csv"
        ],
                                           capture_output = True,
                                           text = True)

        if minimalloc_output.returncode != 0:
            log.error(
                f"Memory allocator failed with return code {minimalloc_output.returncode} at memory level {memory_level} with capacity of {capacity} bytes!"
            )
            raise subprocess.CalledProcessError(minimalloc_output.returncode, " ".join(minimalloc_output.args))

        with open(f"{self._minimalloc_output}.csv", mode = "r", newline = "") as file:
            reader = csv.reader(file)
            header = next(reader)
            for row in reader:
                for memory_block in memory_map:
                    if memory_block.name == row[0]:
                        memory_block._addr_space = (int(row[-1]), int(row[-1]) + int(row[-2]))

        return memory_map

    def compute_tiling_schedule(self, ctxt: NetworkContext) -> TilingSolution:
        """Compute the optimal tiling schedule for the network.

        Solves the constraint optimization problem to find the best tiling
        solution that satisfies memory and computational constraints.

        Parameters
        ----------
        ctxt : NetworkContext
            Network context containing the computational graph and constraints.

        Returns
        -------
        TilingSolution
            The computed tiling solution with memory constraints for each pattern.

        Raises
        ------
        AssertionError
            If the tiler model or symbolic memory constraints are not initialized.

        Notes
        -----
        This method requires that setup_model() has been called previously to
        initialize the constraint model and symbolic memory constraints.
        """
        assert self.tiler_model is not None and self.symbolic_memory_constraints is not None, "Set up the model before trying to compute a schedule!"
        collector = self.tiler_model.try_solve_model()
        tiling_solution = self._get_tiling_solution(self.tiler_model, ctxt, collector, self.symbolic_memory_constraints)
        if not self.memory_alloc_strategy == "MiniMalloc":
            assert self.tiler_model is not None
            log.debug(" - Extract Memory Allocation")
            self.inner_memory_scheduler.annotate_solution(ctxt, self.tiler_model)
            self.outer_memory_scheduler.annotate_solution(ctxt, self.tiler_model)
        return tiling_solution

    def compute_memory_map(self, ctxt: NetworkContext, tiling_solution: TilingSolution) -> MemoryMap:
        """Compute memory allocation map from the tiling solution.

        Generates a concrete memory allocation map that assigns specific
        memory addresses to each buffer based on the tiling solution.

        Parameters
        ----------
        ctxt : NetworkContext
            Network context containing buffer information.
        tiling_solution : TilingSolution
            The computed tiling solution.

        Returns
        -------
        MemoryMap
            Dictionary mapping memory level names to lists of memory blocks
            for each time step.

        Notes
        -----
        The memory allocation strategy (TetrisRandom, TetrisCo-Opt, or MiniMalloc)
        determines how the actual memory addresses are assigned.
        """
        memory_map = {}

        for key in self.inner_memory_scheduler.memory_map.keys():
            memory_map[key] = [
                *self.inner_memory_scheduler.memory_map[key], *self.outer_memory_scheduler.memory_map[key]
            ]

        if self.memory_alloc_strategy == "MiniMalloc":
            log.debug(" - Solve Memory Allocation with MiniMalloc")
            for memory_level in memory_map.keys():
                constant_tensor_offset = self.outer_memory_scheduler.get_constant_tensor_offset(ctxt, memory_level)
                if memory_level == self.memory_hierarchy._default_memory_level.name:
                    memory_map[memory_level][-1] = self.minimalloc(
                        memory_map[memory_level][-1], ctxt, None,
                        self.memory_hierarchy.memory_levels[memory_level].size - constant_tensor_offset, memory_level)
                else:
                    for idx, mem_map in enumerate(memory_map[memory_level]):
                        if len(memory_map[memory_level][idx]) != 0:
                            memory_map[memory_level][idx] = self.minimalloc(
                                mem_map, ctxt, tiling_solution[idx].node_constraints[0],
                                self.memory_hierarchy.memory_levels[memory_level].size - constant_tensor_offset,
                                memory_level)
            log.info(f" {SUCCESS_MARK} Memory allocation successful!")

        return memory_map

    def annotate_memory_level(self, ctxt: NetworkContext, tiling_solution: TilingSolution,
                              memory_map: dict) -> NetworkContext:
        """Annotate memory constraints with actual address space allocations.

        Updates the memory constraints in the tiling solution with the actual
        address spaces computed during memory allocation.

        Parameters
        ----------
        ctxt : NetworkContext
            Network context containing buffer information.
        tiling_solution : TilingSolution
            The tiling solution to be annotated.
        memory_map : Dict[str, List[List[MemoryBlock]]]
            Memory allocation map with assigned address spaces.

        Returns
        -------
        NetworkContext
            Updated network context (returned for consistency).

        Notes
        -----
        This method modifies the tiling solution in-place by adding address
        space information to memory constraints.
        """
        for idx, pattern in enumerate(tiling_solution):
            for node_idx, node_constraint in enumerate(pattern.node_constraints):
                for tensor_constraint in node_constraint.tensor_memory_constraints.values():
                    for memory_constraint in tensor_constraint.memory_constraints.values():
                        pattern_list = memory_map[memory_constraint.memory_level]
                        block_pattern = pattern_list[idx]

                        # SCHEREMO: Don't try to annotate home base of tensor
                        if ctxt.lookup(tensor_constraint.tensor_name
                                      )._memoryLevel == memory_constraint.memory_level and not isinstance(
                                          ctxt.lookup(tensor_constraint.tensor_name), TransientBuffer):
                            continue

                        _block = [
                            mem_block for mem_block in block_pattern if mem_block.name == tensor_constraint.tensor_name
                        ]

                        assert len(
                            _block
                        ) == 1, f"Missing or superfluous memory block {tensor_constraint.tensor_name} allocation found in {_block}!"

                        block = _block[0]
                        memory_constraint.addr_space = block.addr_space
        return ctxt

    def setup_model(self, ctxt: NetworkContext, schedule: Schedule, layer_binding: OrderedDict[str, ONNXLayer],
                    target_memory_level_mapping: TargetMemoryLevelMapping) -> NetworkContext:
        """Set up the constraint optimization model for tiling.

        Initializes the tiler model with geometric constraints, memory constraints,
        and optimization objectives based on the network schedule and layer bindings.

        Parameters
        ----------
        ctxt : NetworkContext
            Network context containing the computational graph.
        schedule : Schedule
            Execution schedule defining the order of operations.
        layer_binding : OrderedDict[str, ONNXLayer]
            Mapping from node names to their layer implementations.
        target_memory_level_mapping : TargetMemoryLevelMapping
            Mapping defining which memory levels to use for each tensor.

        Returns
        -------
        NetworkContext
            The network context (returned for consistency).

        Notes
        -----
        This method must be called before compute_tiling_schedule() to initialize
        the constraint model and symbolic memory constraints.
        """

        wrap_schedule: list[SubGraph] = []
        for entry in schedule:
            if isinstance(entry, gs.Node):
                wrap_schedule.append([entry])
            else:
                wrap_schedule.append(entry)

        tiler_model = TilerModel(search_strategy = self.search_strategy)
        tiler_model = self._setup_geometric_constraints(tiler_model, ctxt, wrap_schedule, layer_binding)
        tiler_model = self._setup_tensor_dimension_products(tiler_model, ctxt, wrap_schedule)
        tiler_model = self._setup_heuristics(tiler_model, ctxt, wrap_schedule)
        tiler_model, all_symbolic_memory_constraints = self._setup_memory_constraints(
            tiler_model, ctxt, wrap_schedule, layer_binding, target_memory_level_mapping)

        self.tiler_model = tiler_model
        self.symbolic_memory_constraints = all_symbolic_memory_constraints

        return ctxt

    # SCHEREMO: Return a integer factor or IntVar variable for the multi Buffer coefficient given the tiling path, hop and tensorName.
    def multi_buffer_strategy(self, tiler_model: TilerModel, ctxt: NetworkContext, pattern: SubGraph, path: list[str],
                              hop: str, tensor_name: str) -> int | IntVar:
        """Determine multi-buffering coefficient for a tensor in the tiling strategy.

        Computes the buffering factor (e.g., double buffering = 2) for a given tensor
        based on its type and usage pattern in the computation graph. This coefficient
        is used to determine how many copies of the tensor should be kept in memory.

        Parameters
        ----------
        tiler_model : TilerModel, (unused)
            The constraint solver model.
        ctxt : NetworkContext
            Network context containing buffer information.
        pattern : SubGraph, (unused)
            The computation pattern being analyzed.
        path : List[str], (unused)
            Memory hierarchy path for the tensor.
        hop : str, (unused)
            Current memory level in the path.
        tensor_name : str
            Name of the tensor to analyze.

        Returns
        -------
        Union[int, IntVar]
            Buffering coefficient (typically 1 for transient buffers, 2 for others).

        Notes
        -----
        The multi-buffering strategy helps overlap computation with data movement
        by maintaining multiple copies of buffers at different memory levels.
        """

        var_buffer = ctxt.lookup(tensor_name)

        general_coeff = 2

        if isinstance(var_buffer, TransientBuffer):
            coefficient = 1
        elif isinstance(var_buffer, ConstantBuffer):
            coefficient = general_coeff
        else:
            coefficient = general_coeff

        # if tensorName == pattern[-1].outputs[0].name:
        #     maxVal = (np.prod(varBuffer.shape) // (coefficient)).item()
        #     numElt = tilerModel.getTensorNumberOfEltVar(tensorName)
        #     constr = numElt <= maxVal

        #     if (constr != True):
        #         tilerModel.addConstraint(constr)

        return coefficient

    # SCHEREMO: Given a PatternMemoryConstraints object, propagate the IOBuffer freeing strategy.
    # Input: Single-buffered Liveness analysis of the input/output IO buffers that should be tiled
    # Output: Buffering-strategy aware liveness analysis of the input/output IO buffers

    # This version implements "static n-ple buffering"

    def propagate_io_buffer_strategy(self, tile_constraint_pattern: PatternMemoryConstraints, pattern: SubGraph,
                                     ctxt: NetworkContext) -> PatternMemoryConstraints:
        """Propagate I/O buffer strategy across the tiling pattern.

        Implements static n-tuple buffering strategy by propagating border tensor
        constraints across all steps in the tiling pattern.

        Parameters
        ----------
        tile_constraint_pattern : PatternMemoryConstraints
            Memory constraints for the tiling pattern.
        pattern : SubGraph
            The computation subgraph being tiled.
        ctxt : NetworkContext
            Network context containing buffer information.

        Returns
        -------
        PatternMemoryConstraints
            Updated pattern memory constraints with propagated I/O buffer strategy.

        Notes
        -----
        This method ensures that border tensors (inputs/outputs of the pattern)
        maintain consistent memory allocation across all computation steps.
        """

        border_tensor_step = NodeMemoryConstraint()
        for pattern_step in tile_constraint_pattern.node_constraints:
            border_tensor_step += pattern_step

        for idx in range(len(tile_constraint_pattern.node_constraints)):
            tile_constraint_pattern.node_constraints[idx] += border_tensor_step

        return tile_constraint_pattern

    def _resolve_tensor_memory_constraint(self, tiler_model: TilerModel, ctxt: NetworkContext,
                                          collector: SolutionCollector,
                                          tensor_constraint: TensorMemoryConstraint) -> TensorMemoryConstraint:
        """Resolve symbolic tensor memory constraints to concrete values.

        Converts symbolic variables in tensor memory constraints to their
        concrete values from the solver solution.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint solver model with the solution.
        ctxt : NetworkContext
            Network context containing buffer information.
        collector : SolutionCollector
            Solution collector from the constraint solver.
        tensor_constraint : TensorMemoryConstraint
            Symbolic tensor memory constraint to resolve.

        Returns
        -------
        TensorMemoryConstraint
            Tensor memory constraint with resolved concrete values.

        Raises
        ------
        AssertionError
            If the tiler model is not initialized.

        Notes
        -----
        This method extracts the actual buffer sizes and shapes from the
        solved constraint model and creates concrete memory constraints.
        """
        assert self.tiler_model is not None, "Can't resolve tensor memory constraints, tilerModel is None!"

        tensor_name = tensor_constraint.tensor_name
        solved_tensor_constraint = TensorMemoryConstraint(tensor_name, {}, ctxt)

        for memory_level, memory_constraint in tensor_constraint.memory_constraints.items():
            size = self.tiler_model._resolve_variable(memory_constraint.size)

            new_memory_constraint: MemoryConstraint = MemoryConstraint(memory_level, size)
            multi_buffer_coefficient = self.tiler_model._resolve_variable(memory_constraint.multi_buffer_coefficient)
            new_memory_constraint.multi_buffer_coefficient = multi_buffer_coefficient

            if not isinstance(ctxt.lookup(tensor_name), TransientBuffer):

                tensor_shape_len = 1 if isinstance(ctxt.lookup(tensor_name).shape, int) else len(
                    ctxt.lookup(tensor_name).shape)
                new_shape: list[int] = []

                if isinstance(memory_constraint.size, int):
                    new_shape = ctxt.lookup(tensor_name).shape
                else:
                    _, copy_idx = tiler_model.get_name_copy_idx(memory_constraint.size.Name())
                    for i in range(tensor_shape_len):
                        new_shape.append(
                            self.tiler_model._resolve_variable(tiler_model.get_tensor_dim_var(tensor_name, i,
                                                                                              copy_idx)))

                new_memory_constraint.shape = (new_shape,) if isinstance(new_shape, int) else tuple(new_shape)

            solved_tensor_constraint.add_memory_constraint(new_memory_constraint)

        return solved_tensor_constraint

    def _get_tiling_solution(self, tiler_model: TilerModel, ctxt: NetworkContext, collector: SolutionCollector,
                             all_constraints: list[PatternMemoryConstraints]) -> list[PatternMemoryConstraints]:
        """Extract tiling solution from the solved constraint model.

        Processes all pattern memory constraints and resolves symbolic variables
        to create a concrete tiling solution.

        Parameters
        ----------
        tiler_model : TilerModel
            The solved constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        collector : SolutionCollector
            Solution collector from the constraint solver.
        all_constraints : List[PatternMemoryConstraints]
            List of all symbolic pattern memory constraints.

        Returns
        -------
        List[PatternMemoryConstraints]
            Resolved tiling solution with concrete memory constraints.

        Notes
        -----
        Only constraints that require resolution (multi-level or transient buffers)
        are processed. Global single-level buffers are skipped.
        """

        ret_list = []

        def _check_resolve(ctxt, tensor_name, tensor_constraint):

            if ctxt.is_global(tensor_name) and len(tensor_constraint.memory_constraints.values()) <= 1:
                return False
            if len(tensor_constraint.memory_constraints.values()) <= 1 and not isinstance(
                    ctxt.lookup(tensor_name), TransientBuffer):
                return False
            return True

        for pattern_constraints in all_constraints:
            new_memory_constraint = PatternMemoryConstraints()
            for step_constraints in pattern_constraints.node_constraints:
                new_step_memory_constraint = NodeMemoryConstraint()
                for tensor_name, tensor_constraint in step_constraints.tensor_memory_constraints.items():
                    if _check_resolve(ctxt, tensor_name, tensor_constraint):
                        solved_tensor_constraint = self._resolve_tensor_memory_constraint(
                            tiler_model, ctxt, collector, tensor_constraint)
                        io_dir = step_constraints.get_io(tensor_name)
                        new_step_memory_constraint.add_tensor_constraint(solved_tensor_constraint, io_dir)

                new_memory_constraint.add_constraint(new_step_memory_constraint)
            ret_list.append(new_memory_constraint)

        return ret_list

    def _setup_tensor_dimension_products(self, tiler_model: TilerModel, ctxt: NetworkContext,
                                         schedule: list[SubGraph]) -> TilerModel:
        """Set up tensor dimension product variables in the tiler model.

        Adds variables representing the number of elements in each tensor
        to the constraint model for each pattern in the schedule.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model to update.
        ctxt : NetworkContext
            Network context containing buffer information.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.

        Returns
        -------
        TilerModel
            Updated tiler model with tensor dimension variables.

        Notes
        -----
        Only processes tensors that are marked for deployment in the context.
        """

        for idx, pattern in enumerate(schedule):
            sub_graph = gs.Graph(nodes = pattern)
            subgraph_tensors: OrderedDict[str, gs.Tensor] = sub_graph.tensors(check_duplicates = True)

            for _, tensor in subgraph_tensors.items():
                if not ctxt.lookup(tensor.name)._deploy:
                    continue

                tiler_model.add_tensor_num_of_elt_to_model(ctxt, tensor.name, idx)

        return tiler_model

    def _setup_geometric_constraints(self, tiler_model: TilerModel, ctxt: NetworkContext, schedule: list[SubGraph],
                                     layer_binding: OrderedDict[str, ONNXLayer]) -> TilerModel:
        """Set up geometric constraints for each layer in the schedule.

        Adds geometric and policy constraints from each layer's tile constraint
        specification to the tiler model.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model to update.
        ctxt : NetworkContext
            Network context containing buffer information.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.
        layer_binding : OrderedDict[str, ONNXLayer]
            Mapping from node names to their layer implementations.

        Returns
        -------
        TilerModel
            Updated tiler model with geometric constraints.

        Notes
        -----
        Each pattern is treated as a decoupled sub-problem with respect to
        geometric constraints. Dimension variables are regenerated for each
        tensor using the copy_idx mechanism.
        """

        # SCHEREMO: Each pattern is a decoupled sub-problem w.r.t the geometric constraints.
        # We need to regenerate dimension variables for each tensor
        # This is done by setting the copyIdx in the tilerModel

        for idx, pattern in enumerate(schedule):
            tiler_model.copy_idx = idx

            for node in pattern:

                if node.name not in layer_binding.keys():
                    continue

                parse_dict = layer_binding[node.name].mapper.parser.op_repr
                template = layer_binding[node.name].mapper.binder.template

                tiler_model = template.tileConstraint.add_geometrical_constraint(tiler_model,
                                                                                 parse_dict = parse_dict,
                                                                                 ctxt = ctxt)

                tiler_model = template.tileConstraint.add_policy_constraint(tiler_model,
                                                                            parse_dict = parse_dict,
                                                                            ctxt = ctxt)

        return tiler_model

    def _setup_heuristics(self, tiler_model: TilerModel, ctxt: NetworkContext, schedule: list[SubGraph]) -> TilerModel:
        """Set up optimization heuristics for the tiler model.

        Adds optimization objectives to maximize memory usage efficiency
        for each pattern in the schedule.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model to update.
        ctxt : NetworkContext
            Network context containing buffer information.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.

        Returns
        -------
        TilerModel
            Updated tiler model with optimization objectives.

        Notes
        -----
        Creates pattern-level memory size variables and adds maximization
        objectives to encourage efficient memory utilization.
        """

        for idx, pattern in enumerate(schedule):

            pattern_tensor_list = []
            seen_tensor_name_list = []
            for node in pattern:
                for gs_tensor in node.inputs + node.outputs:
                    ctxt_tensor = ctxt.lookup(gs_tensor.name)
                    if ctxt_tensor.name not in seen_tensor_name_list:
                        seen_tensor_name_list.append(ctxt_tensor.name)
                        pattern_tensor_list.append(ctxt_tensor)

            pattern_mem_size_expr: IntVar = 0
            for tensor in pattern_tensor_list:
                if not ctxt.lookup(tensor.name)._deploy:
                    continue

                pattern_mem_size_expr += tiler_model.get_tensor_number_of_elt_var(
                    tensor_name = tensor.name, copy_idx = idx) * (tensor._type.referenced_type.type_width // 8)

            if isinstance(pattern_mem_size_expr, int):
                _max = pattern_mem_size_expr
            else:
                _max = pattern_mem_size_expr.Max()

            pattern_variable = tiler_model.add_variable(name = "DEEPLOY_PATTERN_MEM",
                                                        lower_bound = 1,
                                                        upper_bound = _max,
                                                        copy_idx = idx)
            tiler_model.add_constraint(pattern_variable == pattern_mem_size_expr)

            tiler_model.add_objective(pattern_variable, 'maximize')

        return tiler_model

    def _setup_memory_constraints(
            self, tiler_model: TilerModel, ctxt: NetworkContext, schedule: list[SubGraph],
            layer_binding: OrderedDict[str, ONNXLayer],
            target_memory_level_mapping: TargetMemoryLevelMapping) -> tuple[TilerModel, list[PatternMemoryConstraints]]:
        """Set up memory constraints for the tiling optimization.

        Generates memory constraints for both inner and outer memory levels,
        considering the memory hierarchy and scheduling requirements.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model to update.
        ctxt : NetworkContext
            Network context containing buffer information.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.
        layer_binding : OrderedDict[str, ONNXLayer]
            Mapping from node names to their layer implementations.
        target_memory_level_mapping : TargetMemoryLevelMapping
            Mapping defining which memory levels to use for each tensor.

        Returns
        -------
        Tuple[TilerModel, List[PatternMemoryConstraints]]
            Updated tiler model and list of all memory constraints.

        Notes
        -----
        Sets up both outer (inter-pattern) and inner (intra-pattern) memory
        constraints, considering the chosen memory allocation strategy.
        """

        all_memory_constraints = self._generate_all_memory_constraints(tiler_model, ctxt, schedule, layer_binding,
                                                                       target_memory_level_mapping)

        outer_memory_constraints = PatternMemoryConstraints()
        for constraint in all_memory_constraints:
            for node_constraint in constraint.node_constraints:
                outer_memory_constraints.add_constraint(node_constraint)

        if self.memory_alloc_strategy == "MiniMalloc":
            # JUNGVI: This method adds the memory constraints in case of decoupled tiling and memory allocation.
            self.outer_memory_scheduler.constraint_tile_buffers_with_overlapping_lifetime(
                tiler_model, ctxt, outer_memory_constraints, self.memory_hierarchy)

        for level in self.memory_hierarchy.memory_levels.keys():
            self.outer_memory_scheduler.schedule_memory_constraints(tiler_model, ctxt, [outer_memory_constraints],
                                                                    self.memory_hierarchy, self.memory_alloc_strategy,
                                                                    level)

        # Update inner memoryHierarchy with outer constraints
        inner_memory_hierarchy = MemoryHierarchy([])
        for level, mem_level in self.memory_hierarchy.memory_levels.items():
            new_mem_level = copy.copy(mem_level)

            if not self.memory_alloc_strategy == "MiniMalloc":
                outer_constraint = tiler_model.get_variable(
                    self.outer_memory_scheduler.get_symbolic_cost_name(0, level), 0)
                new_mem_level.size = new_mem_level.size - outer_constraint

            inner_memory_hierarchy._add(new_mem_level)

        for level in inner_memory_hierarchy.memory_levels.keys():
            self.inner_memory_scheduler.schedule_memory_constraints(tiler_model, ctxt, all_memory_constraints,
                                                                    inner_memory_hierarchy, self.memory_alloc_strategy,
                                                                    level)

        return tiler_model, all_memory_constraints

    def _generate_all_memory_constraints(
            self, tiler_model: TilerModel, ctxt: NetworkContext, schedule: list[SubGraph],
            layer_binding: OrderedDict[str, ONNXLayer],
            target_memory_level_mapping: TargetMemoryLevelMapping) -> list[PatternMemoryConstraints]:
        """Generate all memory constraints combining dynamic and constant tensors.

        Creates comprehensive memory constraints by combining dynamic tensor
        constraints with constant tensor constraints for each pattern.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.
        layer_binding : OrderedDict[str, ONNXLayer]
            Mapping from node names to their layer implementations.
        target_memory_level_mapping : TargetMemoryLevelMapping
            Mapping defining which memory levels to use for each tensor.

        Returns
        -------
        List[PatternMemoryConstraints]
            Complete list of memory constraints for all patterns.

        Notes
        -----
        Combines results from _generateMemoryConstraints to create the complete
        constraint set including both variable and constant buffers.
        """

        dynamic_tensor_constraints, constant_tensor_constraints = self._generate_memory_constraints(
            tiler_model, ctxt, schedule, layer_binding, target_memory_level_mapping)

        all_constraints: list[PatternMemoryConstraints] = []
        # Initialize structures

        for pattern in dynamic_tensor_constraints:
            all_pattern = PatternMemoryConstraints()
            for step in pattern.node_constraints:
                all_step = step + constant_tensor_constraints
                all_pattern.add_constraint(all_step)
            all_constraints.append(all_pattern)

        return all_constraints

    def _generate_memory_constraints(
        self, tiler_model: TilerModel, ctxt: NetworkContext, schedule: list[SubGraph],
        layer_binding: OrderedDict[str, ONNXLayer], target_memory_level_mapping: TargetMemoryLevelMapping
    ) -> tuple[list[PatternMemoryConstraints], NodeMemoryConstraint]:
        """Generate memory constraints for variable and constant buffers.

        Creates detailed memory constraints including outer/inner variable
        buffer constraints, tiled tensor constraints, and constant buffer
        constraints.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.
        layer_binding : OrderedDict[str, ONNXLayer]
            Mapping from node names to their layer implementations.
        target_memory_level_mapping : TargetMemoryLevelMapping
            Mapping defining which memory levels to use for each tensor.

        Returns
        -------
        Tuple[List[PatternMemoryConstraints], NodeMemoryConstraint]
            Tuple containing:
            - List of pattern memory constraints for dynamic tensors
            - Node memory constraint for constant buffers

        Notes
        -----
        Generates three levels of constraints:
        1. First-level: global buffers + higher-level tensors
        2. Tiled tensor constraints with double buffering
        3. In-place tensor constraints for unkilled tensors
        """

        # SCHEREMO: Construct non-double-buffered constraints of local variable buffers

        outer_variable_constraints, inner_variable_constraints = self._generate_variable_buffer_constraints(
            tiler_model, ctxt, schedule, layer_binding, target_memory_level_mapping)

        # SCHEREMO: Construct global buffer constraints

        constant_buffer_constraint = self._generate_buffer_constraints(ctxt)

        # SCHEREMO: Construct first-level constraint set (all global buffers + tensors stored in higher level)

        first_level_constraints: list[PatternMemoryConstraints] = copy.copy(outer_variable_constraints)
        for pattern_constraint in first_level_constraints:
            for idx in range(len(pattern_constraint.node_constraints)):
                pattern_constraint.node_constraints[idx] += constant_buffer_constraint

        # SCHEREMO: Construct constraint set for tiled tensors (including double buffering, excluding static global constraints)
        tiled_tensor_constraints: list[PatternMemoryConstraints] = self._generate_tile_path_constraints(
            tiler_model, ctxt, first_level_constraints, inner_variable_constraints, schedule)

        # SCHEREMO: Construct constraint set for tiled tensors + local-only tensors (dynamic tensor set)
        dynamic_tensor_constraints: list[PatternMemoryConstraints] = []
        for tiling_constraints, inner_constraints in zip(tiled_tensor_constraints, inner_variable_constraints):

            dynamic_tensor_pattern = PatternMemoryConstraints()
            for tiling_pattern_step, inner_pattern_step in zip(tiling_constraints.node_constraints,
                                                               inner_constraints.node_constraints):
                dynamic_tensor_pattern_step = copy.copy(tiling_pattern_step)

                # Pick all constraints that are purely internal
                for inner_tensor_name, inner_tensor in inner_pattern_step.tensor_memory_constraints.items():
                    if not any([
                            inner_tensor_name == dynamic_tensor_name for dynamic_tensor_name, tensor in
                            dynamic_tensor_pattern_step.tensor_memory_constraints.items()
                    ]):
                        io_dir = tiling_pattern_step.get_io(inner_tensor_name)
                        dynamic_tensor_pattern_step.add_tensor_constraint(inner_tensor, io_dir)
                dynamic_tensor_pattern.add_constraint(dynamic_tensor_pattern_step)
            dynamic_tensor_constraints.append(dynamic_tensor_pattern)

        # SCHEREMO: Construct unkilled tensor set
        inplace_tensor_constraints: list[PatternMemoryConstraints] = []
        for tiling_constraints, outer_constraints in zip(dynamic_tensor_constraints, first_level_constraints):
            dynamic_tensor_pattern = PatternMemoryConstraints()
            for tiling_pattern_step, outer_pattern_step in zip(tiling_constraints.node_constraints,
                                                               outer_constraints.node_constraints):
                dynamic_tensor_pattern_step = copy.copy(tiling_pattern_step)

                # Pick all constraints that are purely internal
                for outer_tensor_name, outer_tensor in outer_pattern_step.tensor_memory_constraints.items():
                    if not any([(outer_tensor_name == dynamic_tensor_name) or (ctxt.is_global(outer_tensor_name))
                                for dynamic_tensor_name, tensor in
                                dynamic_tensor_pattern_step.tensor_memory_constraints.items()]):
                        dynamic_tensor_pattern_step.add_tensor_constraint(outer_tensor, "intermediate")
                dynamic_tensor_pattern.add_constraint(dynamic_tensor_pattern_step)
            inplace_tensor_constraints.append(dynamic_tensor_pattern)

        return inplace_tensor_constraints, constant_buffer_constraint

    def _generate_tile_path(self, tiler_model: TilerModel, ctxt: NetworkContext,
                            tensor_memory_constraint: TensorMemoryConstraint,
                            pattern: SubGraph) -> TensorMemoryConstraint:
        """Generate tiling path for a tensor across memory hierarchy levels.

        Creates memory constraints for a tensor that needs to move between
        different levels of the memory hierarchy, including multi-buffering.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        tensor_memory_constraint : TensorMemoryConstraint
            Original tensor memory constraint with multiple levels.
        pattern : SubGraph
            The computation pattern using this tensor.

        Returns
        -------
        TensorMemoryConstraint
            Updated tensor memory constraint with complete tiling path.

        Raises
        ------
        AssertionError
            If the tensor constraint doesn't have exactly 2 memory levels,
            or if the multi-buffer factor is invalid.

        Notes
        -----
        Uses breadth-first search to find the path between memory levels
        and applies multi-buffering strategy at each intermediate level.
        """

        assert len(tensor_memory_constraint.memory_constraints.keys()
                  ) == 2, "Can't generate a tile path for more than one hierarchy level!"

        tensor_name = tensor_memory_constraint.tensor_name

        val_list = list(tensor_memory_constraint.memory_constraints.values())
        constraint_a = val_list[0]
        constraint_b = val_list[1]

        # SCHEREMO : Base is whichever constraint is constant
        base = constraint_a if isinstance(constraint_a.size, int) else constraint_b
        end = constraint_a if base == constraint_b else constraint_b

        path = self.memory_hierarchy.bfs(base.memory_level, end.memory_level)
        required_hops = path[1:]

        return_tensor_constraint = TensorMemoryConstraint(tensor_name, {}, ctxt)
        return_tensor_constraint.add_memory_constraint(base)

        for hop in required_hops:
            factor = self.multi_buffer_strategy(tiler_model, ctxt, pattern, path, hop, tensor_name)
            assert factor >= 1 and isinstance(factor, int), "Invalid factor!"

            mem_constraint = MemoryConstraint(hop, end.size)
            mem_constraint.multi_buffer_coefficient = factor
            return_tensor_constraint.add_memory_constraint(mem_constraint)

        return return_tensor_constraint

    def _generate_intermediate_tiling_steps(self, tiler_model: TilerModel, ctxt: NetworkContext,
                                            source_step: NodeMemoryConstraint, destination_step: NodeMemoryConstraint,
                                            pattern: SubGraph) -> NodeMemoryConstraint:
        """Generate intermediate tiling steps between source and destination constraints.

        Creates tiling constraints for tensors that need to move between different
        memory levels within a computation pattern.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        source_step : NodeMemoryConstraint
            Memory constraints for the source step.
        destination_step : NodeMemoryConstraint
            Memory constraints for the destination step.
        pattern : SubGraph
            The computation pattern being analyzed.

        Returns
        -------
        NodeMemoryConstraint
            Memory constraints for intermediate tiling steps.

        Notes
        -----
        Identifies tensors that require tiling (those with multiple memory
        constraints) and generates appropriate tiling paths for them.
        """
        tile_constraint_step = NodeMemoryConstraint()

        merged_step = source_step + destination_step
        tile_tensor_constraints = [
            tensor for tensor in merged_step.tensor_memory_constraints.values()
            if len(tensor.memory_constraints.values()) > 1
        ]

        for tile_tensor in tile_tensor_constraints:
            tiled_tensor = self._generate_tile_path(tiler_model, ctxt, tile_tensor, pattern)
            io_dir = merged_step.get_io(tile_tensor.tensor_name)
            tile_constraint_step.add_tensor_constraint(tiled_tensor, io_dir)

        return tile_constraint_step

    def _generate_tile_path_constraints(self, tiler_model: TilerModel, ctxt: NetworkContext,
                                        source_constraints: list[PatternMemoryConstraints],
                                        destination_constraints: list[PatternMemoryConstraints],
                                        schedule: list[SubGraph]) -> list[PatternMemoryConstraints]:
        """Generate tiling path constraints for all patterns in the schedule.

        Creates comprehensive tiling constraints by combining source and destination
        constraints for each pattern and applying I/O buffer strategies.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        source_constraints : List[PatternMemoryConstraints]
            Source memory constraints for each pattern.
        destination_constraints : List[PatternMemoryConstraints]
            Destination memory constraints for each pattern.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.

        Returns
        -------
        List[PatternMemoryConstraints]
            Complete tiling path constraints for all patterns.

        Raises
        ------
        AssertionError
            If source pattern constraints are not single-step.

        Notes
        -----
        Assumes source patterns are constant and single-step since they
        represent tensors that are live throughout the pattern execution.
        """

        tile_constraints = []

        for idx, (source_constraint,
                  destination_constraint) in enumerate(zip(source_constraints, destination_constraints)):

            tiler_model.copy_idx = idx

            assert (len(source_constraint.node_constraints) == 1
                   ), "source pattern must be constant and single step, since it's live throughout the pattern!"
            source_pattern_step = source_constraint.node_constraints[0]

            tile_constraint = PatternMemoryConstraints()

            for destination_constraint_step in destination_constraint.node_constraints:
                tile_constraint_step = self._generate_intermediate_tiling_steps(tiler_model, ctxt, source_pattern_step,
                                                                                destination_constraint_step,
                                                                                schedule[idx])
                tile_constraint.add_constraint(tile_constraint_step)

            propagated_tile_constraint = self.propagate_io_buffer_strategy(tile_constraint, schedule[idx], ctxt)
            assert len(propagated_tile_constraint.node_constraints) == len(tile_constraint.node_constraints)

            tile_constraints.append(propagated_tile_constraint)

        return tile_constraints

    def _generate_buffer_constraints(self, ctxt: NetworkContext) -> NodeMemoryConstraint:
        """Generate memory constraints for constant global buffers.

        Creates memory constraints for all constant buffers that are marked
        for deployment in the network context.

        Parameters
        ----------
        ctxt : NetworkContext
            Network context containing buffer information.

        Returns
        -------
        NodeMemoryConstraint
            Memory constraints for all constant global buffers.

        Notes
        -----
        Only processes constant buffers with _deploy flag set to True.
        Each buffer is treated as an input tensor in the constraints.
        """

        constant_global_constraint: NodeMemoryConstraint = NodeMemoryConstraint()
        constant_global_buffers = [
            node for node in ctxt.global_objects.values() if isinstance(node, ConstantBuffer) and node._deploy == True
        ]

        for constant_buffer in constant_global_buffers:

            tensor_name = constant_buffer.name

            memory_size = int(np.prod(ctxt.lookup(tensor_name).shape))

            element_memory_size = memory_size
            memory_constraint = MemoryConstraint(constant_buffer._memoryLevel, element_memory_size)
            tensor_constraint = TensorMemoryConstraint(constant_buffer.name,
                                                       {memory_constraint.memory_level: memory_constraint}, ctxt)
            constant_global_constraint.add_tensor_constraint(tensor_constraint, "input")

        return constant_global_constraint

    def _generate_variable_buffer_constraints(
        self, tiler_model: TilerModel, ctxt: NetworkContext, schedule: list[SubGraph],
        layer_binding: OrderedDict[str, ONNXLayer], target_memory_level_mapping: TargetMemoryLevelMapping
    ) -> tuple[list[PatternMemoryConstraints], list[PatternMemoryConstraints]]:
        """Generate memory constraints for variable buffers using flow analysis.

        Performs liveness analysis on the computation graph to determine
        memory requirements for variable buffers at different points in execution.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        schedule : List[SubGraph]
            List of computation patterns in the schedule.
        layer_binding : OrderedDict[str, ONNXLayer]
            Mapping from node names to their layer implementations.
        target_memory_level_mapping : TargetMemoryLevelMapping
            Mapping defining which memory levels to use for each tensor.

        Returns
        -------
        Tuple[List[PatternMemoryConstraints], List[PatternMemoryConstraints]]
            Tuple containing:
            - Outer memory constraints (inter-pattern)
            - Inner memory constraints (intra-pattern)

        Notes
        -----
        Uses graph flow analysis to compute liveness information and generates
        both outer (pattern-level) and inner (step-level) memory constraints.
        Includes transient buffer constraints for each computation step.
        """

        def delta_flow(
                pattern_flow: list[GenericFlowState[TensorMemLevelTuple]]) -> GenericFlowState[TensorMemLevelTuple]:

            initial_flow = pattern_flow[0]
            end_flow = pattern_flow[1]

            # SCHEREMO: The genset and killset of the innerflow are correct; however, since we now pass the initialliveset of the pattern to the constraint flow. we need to remove bypassed tensors
            merged_live_set = initial_flow.live_set - end_flow.live_set
            merged_gen_set = initial_flow.gen_set
            merged_kill_set = initial_flow.kill_set

            merged_flow = GenericFlowState[TensorMemLevelTuple](merged_live_set, merged_kill_set, merged_gen_set)

            return merged_flow

        initial_live_buffers = {
            value.name
            for value in ctxt.global_objects.values()
            if (isinstance(value, ctxt.variable_buffer_cls) and value._users != [])
        }

        produced_buffers = {layer.node.outputs[0].name for layer in layer_binding.values()}
        input_buffer_names = initial_live_buffers - produced_buffers
        input_buffers = [ctxt.lookup(name) for name in input_buffer_names]

        initial_live_tensors = {TensorMemLevelTuple(buf.name, buf._memoryLevel) for buf in input_buffers}

        constraint_flow = GraphMemoryConstraintFlow(ctxt, target_memory_level_mapping)
        graph_flow_states = constraint_flow.flow(schedule, initial_live_tensors)

        inner_mem_constraints: list[PatternMemoryConstraints] = []
        outer_mem_constraints: list[PatternMemoryConstraints] = []

        for idx, pattern in enumerate(schedule):

            tiler_model.copy_idx = idx

            inner_pattern_memory_constraints = PatternMemoryConstraints()
            outer_pattern_memory_constraints = PatternMemoryConstraints()

            outer_flow_state = graph_flow_states[idx]
            pattern_flow = constraint_flow._pattern_flow_states[idx]

            dynamic_outer_buffer_constraints = convert_flow_state2_node_memory_constraint(tiler_model,
                                                                                          ctxt,
                                                                                          outer_flow_state,
                                                                                          use_max = True)

            outer_pattern_memory_constraints.add_constraint(dynamic_outer_buffer_constraints)
            outer_mem_constraints.append(outer_pattern_memory_constraints)

            merged_flow = [delta_flow(pattern_flow)]

            for step, inner_flow_state in zip(pattern, merged_flow):
                transient_buffer_constraints = self._generate_pattern_step_transient_buffer_constraints(
                    tiler_model, ctxt, layer_binding, step, target_memory_level_mapping)

                dynamic_inner_buffer_constraints = convert_flow_state2_node_memory_constraint(tiler_model,
                                                                                              ctxt,
                                                                                              inner_flow_state,
                                                                                              use_max = False)

                inner_pattern_memory_constraints.add_constraint(transient_buffer_constraints +
                                                                dynamic_inner_buffer_constraints)

            inner_mem_constraints.append(inner_pattern_memory_constraints)

        return outer_mem_constraints, inner_mem_constraints

    def _generate_pattern_step_transient_buffer_constraints(
            self, tiler_model: TilerModel, ctxt: NetworkContext, layer_binding: OrderedDict[str, ONNXLayer],
            step: gs.Node, target_memory_level_mapping: TargetMemoryLevelMapping) -> NodeMemoryConstraint:
        """Generate memory constraints for transient buffers in a pattern step.

        Computes memory requirements for temporary buffers needed during
        the execution of a single computation step.

        Parameters
        ----------
        tiler_model : TilerModel
            The constraint model.
        ctxt : NetworkContext
            Network context containing buffer information.
        layer_binding : OrderedDict[str, ONNXLayer]
            Mapping from node names to their layer implementations.
        step : gs.Node
            The computation node being analyzed.
        target_memory_level_mapping : TargetMemoryLevelMapping
            Mapping defining which memory levels to use for each tensor.

        Returns
        -------
        NodeMemoryConstraint
            Memory constraints for transient buffers in this step.

        Notes
        -----
        Transient buffers are assumed to be allocated in the same memory
        level as the main input of the computation step. Buffer sizes are
        computed using the layer template's transient buffer size calculation.
        """

        pattern_step_transient_buffer_sizes = NodeMemoryConstraint()

        template = layer_binding[step.name].mapper.binder.template

        symbolic_node_rep = template.tileConstraint.construct_symbolic_node_rep(
            tiler_model, parse_dict = layer_binding[step.name].mapper.parser.op_repr, ctxt = ctxt)

        transient_buffer_list: list[tuple[str, int | IntVar]] = template.compute_transient_buffers_size(
            ctxt, symbolic_node_rep)

        for tensor_name, memory_size in transient_buffer_list:

            # SCHEREMO: Assume transientbuffers end up in the same level as their user's main input
            memory_level_name = target_memory_level_mapping.lookup(step.name, step.inputs[0].name)
            ctxt.lookup(tensor_name)._memoryLevel = memory_level_name

            transient_size = tiler_model.add_transient_buffer_size_to_model(tensor_name, memory_size)

            #memoryLevelName = self.memoryHierarchy.getDefaultMemoryLevel().name

            transient_memory_constraint = MemoryConstraint(memory_level_name, transient_size)
            transient_buffer_constraint = TensorMemoryConstraint(tensor_name,
                                                                 {memory_level_name: transient_memory_constraint}, ctxt)
            pattern_step_transient_buffer_sizes.add_tensor_constraint(transient_buffer_constraint, "intermediate")

        return pattern_step_transient_buffer_sizes

    def assert_layer_wise_tiling(self, schedule: list[list[gs.Node]]) -> bool:
        """Assert that the schedule uses layer-wise tiling (one node per pattern).

        Verifies that each pattern in the schedule contains exactly one node,
        which is required for certain memory allocation strategies.

        Parameters
        ----------
        schedule : List[List[gs.Node]]
            The execution schedule to validate.

        Returns
        -------
        bool
            True if all patterns contain exactly one node, False otherwise.

        Notes
        -----
        Layer-wise tiling is required when using the MiniMalloc memory
        allocation strategy.
        """
        for pattern in schedule:
            if len(pattern) > 1:
                return False

        return True

    def assert_uniform_memory_level_allocation(self, ctxt: NetworkContext, default_memory_level: str) -> bool:
        """Assert that all local buffers are allocated to the default memory level.

        Verifies that all local buffers in the network context are assigned
        to the specified default memory level.

        Parameters
        ----------
        ctxt : NetworkContext
            Network context containing buffer information.
        default_memory_level : str
            Name of the default memory level to check against.

        Returns
        -------
        bool
            True if all local buffers use the default memory level, False otherwise.

        Notes
        -----
        Uniform memory level allocation is required when using the MiniMalloc
        memory allocation strategy.
        """
        for buffer in ctxt.local_objects.values():
            if buffer._memoryLevel != default_memory_level:
                return False
        return True

    def test_tiling_solution_correctness(self, tiling_solution: TilingSolution) -> None:
        """Test the correctness of a computed tiling solution.

        Validates that buffer sizes in the tiling solution are properly
        aligned according to memory alignment requirements.

        Parameters
        ----------
        tiling_solution : TilingSolution
            The tiling solution to validate.

        Raises
        ------
        AssertionError
            If any buffer is not properly aligned or if multi-buffer
            coefficients are not integers.

        Notes
        -----
        Checks that all allocated buffers meet the byte alignment requirements
        specified in MemoryScheduler.byteAlignment.
        """
        # LMACAN: Assert buffer sizes are word aligned as per comment in MemoryScheduler.py:MemoryScheduler._buildCostVector()
        byte_alignment = MemoryScheduler.byte_alignment
        for pattern_memory_constraint in tiling_solution:
            for node_memory_constraint in pattern_memory_constraint.node_constraints:
                for tensor_memory_constraint in node_memory_constraint.tensor_memory_constraints.values():
                    for memory_constraint in tensor_memory_constraint.memory_constraints.values():
                        if memory_constraint.addr_space is not None:
                            assert isinstance(memory_constraint.multi_buffer_coefficient, int)
                            buffer_size = (memory_constraint.addr_space[1] - memory_constraint.addr_space[0]
                                          ) // memory_constraint.multi_buffer_coefficient
                            assert buffer_size % byte_alignment == 0, f"Buffer in {memory_constraint} is not {byte_alignment} byte aligned"

    def test_memory_map_correctness(self, memory_map: dict[str, list[list[MemoryBlock]]], graph: gs.Graph,
                                    schedule: Schedule) -> None:
        """Test the correctness of a computed memory map.

        Validates that the memory map correctly represents buffer lifetimes
        and ensures all required buffers are alive when needed.

        Parameters
        ----------
        memory_map : Dict[str, List[List[MemoryBlock]]]
            The memory map to validate.
        graph : gs.Graph
            The computation graph.
        schedule : Schedule
            The execution schedule.

        Raises
        ------
        AssertionError
            If output buffers are not alive until the end, input buffers
            are not alive at the beginning, or required buffers are not
            alive during computation steps.

        Notes
        -----
        Performs comprehensive validation of buffer lifetimes to ensure
        the memory map is consistent with the computation requirements.
        """

        memory_block_map = {
            memory_block.name: memory_block for level_memory_map in memory_map.values()
            for memory_block in level_memory_map[-1]
        }

        # JUNGVI: Assert output buffers are alive until the end
        for tensor in graph.outputs:
            assert memory_block_map[tensor.name]._lifetime[-1] == len(
                schedule), "Invalid memory map! Output buffer is not alive at the last step!"

        # JUNGVI: Assert input buffers are alive at the beginning
        for input_buffer in graph.inputs:
            assert memory_block_map[
                input_buffer.name]._lifetime[0] == 0, "Invalid memory map! Input buffer is not alive at step 0!"

        # JUNGVI: Assert that at every computation step, the required buffers are alive somewhere in memory
        for step_idx, pattern in enumerate(schedule):
            node = pattern[0]
            node_io = [node for node in node.inputs + node.outputs if not isinstance(node, gs.Constant)]
            for tensor in node_io:
                lifetime = memory_block_map[tensor.name]._lifetime
                assert step_idx in range(
                    lifetime[0],
                    lifetime[-1] + 1), f"Invalid memory map! Buffer {tensor.name} is not alive at step {step_idx}!"


class TilerDeployerWrapper(NetworkDeployerWrapper):
    """Wrapper for network deployers that adds tiling capabilities.

    Extends NetworkDeployerWrapper to provide automatic tiling and memory
    management for neural network deployment on memory-constrained hardware.

    Parameters
    ----------
    deployer : Union[MemoryLevelAwareDeployer, MemoryDeployerWrapper]
        The base deployer to wrap with tiling capabilities.
    tiler_cls : Type[Tiler], optional
        The tiler class to use, by default Tiler.

    Attributes
    ----------
    tiler : Tiler
        The tiler instance used for memory optimization.

    Raises
    ------
    AssertionError
        If the platform is not a MemoryPlatform or MemoryPlatformWrapper.

    Notes
    -----
    The wrapper automatically handles tiling setup, constraint solving,
    and memory allocation during the binding process.
    """

    def __init__(self,
                 deployer: MemoryLevelAwareDeployer | MemoryDeployerWrapper,
                 tiler_cls: type[Tiler] = Tiler,
                 test_name: str | None = None,
                 work_dir: str | None = None):
        """Initialize the tiler deployer wrapper.

        Parameters
        ----------
        deployer : Union[MemoryLevelAwareDeployer, MemoryDeployerWrapper]
            The base deployer to wrap.
        tiler_cls : Type[Tiler], optional
            The tiler class to instantiate, by default Tiler.
        test_name : Optional[str], optional
            Optional name for the test case, used for file naming. Defaults to None.
        work_dir : Optional[str], optional
            Optional working directory for temporary files. Defaults to None.
        """
        super().__init__(deployer)
        assert isinstance(self.platform, (MemoryPlatform, MemoryPlatformWrapper)), \
            f"Platform should be a MemoryPlatform or MemoryPlatformWrapper! Got {type(self.platform).__name__}"
        self.tiler = tiler_cls(self.platform.memory_hierarchy, test_name = test_name, work_dir = work_dir)

    @property
    def worst_case_buffer_size(self):
        """Get the worst-case buffer sizes including inputs and outputs.

        Computes the total worst-case memory requirements including
        both tiled buffers and input/output buffers.

        Returns
        -------
        Dict[str, int]
            Dictionary mapping memory level names to their total worst-case
            buffer sizes in bytes.

        Notes
        -----
        Extends the tiler's worst-case buffer size calculation by adding
        the memory requirements of input and output buffers.
        """
        return self.tiler.worst_case_buffer_size

    def tile(self, tiling_solution: TilingSolution | None = None, memory_map: MemoryMap | None = None):
        """Perform tiling and memory allocation for the network.

        Executes the complete tiling process including constraint setup,
        optimization, memory allocation, and code generation updates.

        Parameters
        ----------
        tiling_solution : Optional[TilingSolution], optional
            Pre-computed tiling solution to use instead of computing one.
            If None, the solution will be computed automatically.
        memory_map : Optional[MemoryMap], optional
            Pre-computed memory map to use instead of computing one.
            If None, the memory map will be computed automatically.

        Raises
        ------
        AssertionError
            If only one of tiling_solution or memory_map is provided,
            if MiniMalloc is used with non-layer-wise tiling,
            or if tensors are not uniformly allocated when using MiniMalloc.

        Notes
        -----
        When using MiniMalloc memory allocation strategy, additional
        constraints apply:
        - Only layer-wise execution is supported
        - All tensors must be in the default memory level

        The method performs validation of the computed solutions and
        updates the execution blocks with tiling information.
        """
        assert (tiling_solution is None and memory_map is None) or (tiling_solution is not None and memory_map is not None), \
            "You need to provide both the manual tilingSolution and the memoryMap to override tiling."

        schedule = self.scheduler(self.graph)

        if tiling_solution is None and memory_map is None:
            # JUNGVI: Currently using MiniMalloc is only supported for layer-wise execution and all tensors in the default memory level.
            if self.tiler.memory_alloc_strategy == "MiniMalloc":
                assert self.tiler.assert_layer_wise_tiling(schedule), "Using MiniMalloc and DFT is not supported!"
                assert self.tiler.assert_uniform_memory_level_allocation(
                    self.ctxt, self.platform.memory_hierarchy._default_memory_level.name
                ), "All tensors have to be in the default memory level when using MiniMalloc!"

            log.debug(" - Setup Constraint Model")
            self.tiler.setup_model(ctxt = self.ctxt,
                                   schedule = schedule,
                                   layer_binding = self.layer_binding,
                                   target_memory_level_mapping = self.get_target_memory_level_mapping())
            tiling_solution = self.tiler.compute_tiling_schedule(self.ctxt)

            memory_map = self.tiler.compute_memory_map(self.ctxt, tiling_solution)

        assert tiling_solution is not None and memory_map is not None

        log.debug(" - Test Tiling Solution Correctness")
        self.tiler.test_tiling_solution_correctness(tiling_solution)

        log.debug(" - Annotate Memory Levels")
        self.tiler.annotate_memory_level(self.ctxt, tiling_solution, memory_map)

        self.ctxt = self.tiler._convert_ctxt_to_static_schedule(self.ctxt, memory_map)

        if self.tiler.visualize_memory_alloc:
            log.info(f" > Export Memory Allocation Visualization to {self.deeploy_state_dir}")
            self.tiler.plot_memory_alloc(memory_map, self.ctxt, self.deeploy_state_dir, self.platform.memory_hierarchy)

        log.debug(" - Test Memory Map Correctness")
        self.tiler.test_memory_map_correctness(memory_map, self.graph, schedule)

        # SCHEREMO: Annotate execution block with solution
        for layer, pattern in zip(self.layer_binding.values(), tiling_solution):
            layer.mapper.binder.execution_block.pattern_memory_constraint = pattern

        # SCHEREMO: Code generation STUB

    def bind(self):
        """Bind the network with automatic tiling.

        Performs the complete binding process including layer binding
        and automatic tiling optimization.

        Returns
        -------
        bool
            True if binding was successful, False otherwise.

        Notes
        -----
        Calls the parent bind() method first, then performs tiling
        if the initial binding was successful.
        """
        if not super().bind():
            return False

        log.info("- Performing Tiling and Memory Allocation")
        self.tile()
        return True

    def _print_memory_summary(self):
        log.info("")
        log.info("Memory Usage Report:")
        log.info(f"  {'Level':<14} {'Capacity (bytes)':>10} {'Total':>10} (    Static + Dynamic   ) (Usage )")
        log.info("  " + "-" * 78)

        for level, dynamic_size in self.worst_case_buffer_size.items():
            static_size = self.tiler.outer_memory_scheduler.get_constant_tensor_offset(self.ctxt, level)
            capacity = self.tiler.memory_hierarchy.memory_levels[level].size
            total = static_size + dynamic_size

            log.info(f"  {level:<20} {capacity:10,} {total:10,d} "
                     f"({static_size:10,d} + {dynamic_size:10,d}) "
                     f"({total / capacity * 100:5.1f}%)")


def tiling_ready_node_bindings(node_bindings: list[NodeBinding], tile_constraint: TileConstraint) -> list[NodeBinding]:
    """Apply tiling constraints to a list of node bindings.

    Creates deep copies of the provided node bindings and attaches the
    specified tile constraint to each binding's template.

    Parameters
    ----------
    node_bindings : List[NodeBinding]
        List of node bindings to make tiling-ready.
    tile_constraint : TileConstraint
        The tile constraint to attach to each binding.

    Returns
    -------
    List[NodeBinding]
        List of node bindings with tiling constraints attached.

    Notes
    -----
    The function creates deep copies to avoid modifying the original
    node bindings. Each template in the copied bindings gets the
    tile_constraint attribute set.

    Examples
    --------
    >>> bindings = [binding1, binding2, binding3]
    >>> constraint = MyTileConstraint()
    >>> tiling_bindings = TilingReadyNodeBindings(bindings, constraint)
    """
    node_bindings_copy = copy.deepcopy(node_bindings)  #.copy()
    for binding in node_bindings_copy:
        binding.template.tileConstraint = tile_constraint

    return node_bindings_copy
