# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from abc import abstractmethod

import numpy as np
from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import MemoryConstraint, NodeMemoryConstraint, TensorMemoryConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, MemoryTransfer, \
    TilingSchedule, VariableReplacementScheme, compute_tile_hyper_rectangles


class TileConstraint():

    # Override this
    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        '''
        Override this function to add your geometric constraints.
        Each dimension of the output tensors should be determinable through a linear equation that utilizes the dimensions of the input tensors and the attributes of the nodes.
        '''
        return tiler_model

    # Override this
    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        '''
        Override this function to add your custom constraints to your node.
        '''
        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:
        return {}

    @staticmethod
    def get_base_addr(tiling_solution, target_mem_level, name) -> list[int | None]:
        mc = tiling_solution.tensor_memory_constraints[name].memory_constraints[target_mem_level]

        if mc.addr_space is None:
            return [None]

        start, end = mc.addr_space
        buffer_size = (end - start) // mc.multi_buffer_coefficient

        return [start + buffer_size * i for i in range(mc.multi_buffer_coefficient)]

    @staticmethod
    def extract_base_addr(tiling_solution: NodeMemoryConstraint, target_mem_level: str, op_repr: OperatorRepresentation,
                          addr_names: list[str]) -> tuple[dict[str, int], dict[str, int]]:

        var_list = list(map(lambda x: op_repr[x], addr_names))
        addr_list = list(map(lambda x: TileConstraint.get_base_addr(tiling_solution, target_mem_level, x), var_list))

        input_base_offsets = {}
        output_base_offsets = {}

        for addr, addr_name, var_name in zip(addr_list, addr_names, var_list):
            if var_name in tiling_solution.output_tensor_memory_constraints.keys():
                output_base_offsets[addr_name] = addr
            elif var_name in tiling_solution.input_tensor_memory_constraints.keys():
                input_base_offsets[addr_name] = addr
            else:
                raise Exception(f"{addr_name} not in input or output!")

        return input_base_offsets, output_base_offsets

    @staticmethod
    def input_level_index(tiling_solution: NodeMemoryConstraint, target_mem_level: str,
                          op_repr: OperatorRepresentation) -> int:
        """Position of ``targetMemLevel`` in the memory path of ``data_in`` (-1 if absent).

        A tensor's ``memoryConstraints`` are ordered from its home level, which holds the full tensor, towards
        the compute level, and ``data_in`` tiles at ``targetMemLevel`` are cut from the level just before it.
        Index 1 therefore means the parent buffer is the full tensor (first tiling level), index >= 2 means the
        parent is an input tile of the enclosing tiling level, and 0/-1 mean the input is not transferred into
        ``targetMemLevel`` at all and is read in place.
        """
        input_path = list(tiling_solution.tensor_memory_constraints[op_repr['data_in']].memory_constraints.keys())
        return input_path.index(target_mem_level) if target_mem_level in input_path else -1

    @staticmethod
    def sanitize_tiling_schedule(tiling_schedule: TilingSchedule) -> TilingSchedule:
        for base_offset_name, base_offset_value in tiling_schedule.input_base_offsets.copy().items():
            if base_offset_value == [None]:
                for step in tiling_schedule.input_load_schedule:
                    del step[base_offset_name]
                del tiling_schedule.input_base_offsets[base_offset_name]

        for base_offset_name, base_offset_value in tiling_schedule.output_base_offsets.copy().items():
            if base_offset_value == [None]:
                for step in tiling_schedule.output_load_schedule:
                    del step[base_offset_name]
                del tiling_schedule.output_base_offsets[base_offset_name]

        return tiling_schedule

    @classmethod
    def wrap_tiling_solution(cls, tiling_solution: NodeMemoryConstraint, target_mem_level: str, ctxt: NetworkContext,
                             op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, list[TilingSchedule]]:

        def get_memory_transfer(tensor_constraint: TensorMemoryConstraint, source_cube: HyperRectangle,
                                source_memory_level: str, target_memory_level: str) -> MemoryTransfer:

            size = np.prod(source_cube.dims)
            source_constraint = MemoryConstraint(source_memory_level, size)
            source_constraint.shape = source_cube.dims

            dest_constraint = copy.copy(tensor_constraint.memory_constraints[target_memory_level])

            if any(dim1 > dim2 for dim1, dim2 in zip(dest_constraint.shape, source_constraint.shape)):
                dest_constraint.shape = source_constraint.shape

            return MemoryTransfer(source_constraint, dest_constraint)

        def _offset_add(offset_a: tuple[int, ...], offset_b: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(dim_a + dim_b for dim_a, dim_b in zip(offset_a, offset_b))

        def get_cube_transfers(tensor_constraint: TensorMemoryConstraint, source_cubes: list[AbsoluteHyperRectangle],
                               source_memory_level: str,
                               target_memory_level: str) -> tuple[list[AbsoluteHyperRectangle], list[int]]:
            solution = []
            solution_lengths = []

            for source_cube in source_cubes:
                mem_transfer = get_memory_transfer(tensor_constraint, source_cube.rectangle, source_memory_level,
                                                   target_memory_level)
                solution_cubes = compute_tile_hyper_rectangles(mem_transfer)
                solution_absolute_cubes = [
                    AbsoluteHyperRectangle(rectangle = cube,
                                           absolute_offset = _offset_add(source_cube.absolute_offset, cube.offset))
                    for cube in solution_cubes
                ]
                solution += solution_absolute_cubes
                solution_lengths.append(len(solution_absolute_cubes))

            return solution, solution_lengths

        assert len(tiling_solution.output_tensor_memory_constraints) == 1, "Expected node to have only one output!"

        out_var, out_tensor_constraint = next(iter(tiling_solution.output_tensor_memory_constraints.items()))
        memory_path = list(out_tensor_constraint.memory_constraints.keys())

        assert target_mem_level in memory_path, \
            f"Target memory level {target_mem_level} does not exist in the memory path {memory_path}"

        target_idx = memory_path.index(target_mem_level)

        if target_idx == 0:
            # SCHEREMO: Watch out - this happens if inputs are in L(N+1) but outputs only in L(N)
            target_idx = 1

        full_shape = ctxt.lookup(out_var).shape
        initial_offset = (0,) * len(full_shape)
        output_cubes = [
            AbsoluteHyperRectangle(rectangle = HyperRectangle(offset = initial_offset, dims = tuple(full_shape)),
                                   absolute_offset = initial_offset)
        ]

        for source, target in zip(memory_path[:target_idx], memory_path[1:target_idx + 1]):
            output_cubes, solution_lengths = get_cube_transfers(out_tensor_constraint, output_cubes, source, target)

        array_of_cubes = []
        _idx = 0
        for idx_len in solution_lengths:
            array_of_cubes += [output_cubes[_idx:_idx + idx_len]]
            _idx += idx_len

        var_replacements = []
        tiling_schedules = []

        for _output_cubes in array_of_cubes:

            var_replacement, tiling_schedule = cls.serialize_tiling_solution(tiling_solution, _output_cubes,
                                                                             target_mem_level, ctxt, op_repr)
            sanitized_tiling_schedule = cls.sanitize_tiling_schedule(tiling_schedule)

            var_replacements.append(var_replacement)
            tiling_schedules.append(sanitized_tiling_schedule)

        flat_replacement = var_replacements[0]
        for replacement in var_replacements[1:]:
            flat_replacement += replacement

        return flat_replacement, tiling_schedules

    @classmethod
    @abstractmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        """Compute the required input tiles as a sequence of HyperRectangles

        Parameters
        ----------
        tilingSolution : NodeMemoryConstraint
            The final tiling solution computed in the midend
        absoluteOutputCubes : List[AbsoluteHyperRectangle]
            A list of HyperRectangles that represent tiles of the
            operator's outputs with absolute offsets
        targetMemLevel : str
            The name of the MemoryLevel registered within the
            Platform's MemoryHierarchy where tiles should be
            transferred into (e.g.: L2, L1,... )
        ctxt : NetworkContext
            The current NetworkContext
        operatorRepresentation : Dict
            The operator's node representation dictionary

        Returns
        -------
        Tuple[VariableReplacementScheme, TilingSchedule]
            Return a VariableReplacementScheme to express which
            expressions within the target template might have to be
            replaced due to tiling. Also return a TilingSchedule to
            define one input HyperRectangle tuple for each output tile

        Raises
        ------
        Exception
            Raises an exception unless overridden in the calling class

        """

        raise Exception(f"serializeTilingSolution not implemented for class {cls.__name__}!")
