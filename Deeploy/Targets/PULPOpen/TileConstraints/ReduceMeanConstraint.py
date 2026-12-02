# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class ReduceMeanTileConstraint(TileConstraint):
    '''
    WARNING: This version of tiling is optimized for the TinyViT ReduceMean layers
    (49 elements in the reduced axis). Greater sizes of the reduced axis may benefit
    from different parallelization and tiling strategies.
    '''

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        # ===== GET NECESSARY INFORMATION =====
        #   Get I/O buffer names
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        #   Get other necessary information
        reduce_axes = parse_dict['axes']
        keep_dims = parse_dict['keepdims']

        # ===== ADD I/O DIMENSIONS TO THE MODEL AS VARIABLES =====
        for buffer_name in [input_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # ===== ADD CONSTRAINTS =====
        #   Add constraints for the relationship between the I/O dimensions
        #   Iterate over input axes and maintain an output index pointer
        input_shape = parse_dict['data_in_shape']
        output_idx = 0
        for input_ax in range(len(input_shape)):
            if input_ax in reduce_axes:
                # This axis is reduced
                if keep_dims:
                    # Get the output dimension variable and constrain it to 1
                    output_dimension_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name,
                                                                          dim_idx = output_idx)
                    tiler_model.add_constraint(output_dimension_var == 1)
                    output_idx += 1
                # If keepDims is false, this axis doesn't exist in output, so don't increment output_idx
            else:
                # This axis is not reduced, so input and output dimensions need to be equal
                input_dimension_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name,
                                                                     dim_idx = input_ax)
                output_dimension_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name,
                                                                      dim_idx = output_idx)
                tiler_model.add_constraint(output_dimension_var == input_dimension_var)
                output_idx += 1

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        # ===== GET NECESSARY INFORMATION =====
        #   Get I/O buffer names
        input_buffer_name = parse_dict['data_in']

        #   Get other necessary information
        input_shape = parse_dict['data_in_shape']
        reduce_axes = parse_dict['axes']
        non_reduced_dims = [ax for ax in range(len(input_shape)) if ax not in reduce_axes]

        if len(non_reduced_dims) > 0:
            biggest_non_reduced_dim = max(non_reduced_dims, key = lambda ax: input_shape[ax])
        else:
            biggest_non_reduced_dim = -1  # No non-reduced dimensions

        # ===== ADD CONSTRAINTS =====
        #  Kernel parallelized only on biggest non-reduced dimension,
        #  so tile only on that dimension
        for ax in range(len(input_shape)):
            dim_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = ax)
            if ax != biggest_non_reduced_dim:
                # This is not the biggest non-reduced dimension, force no tiling
                tiler_model.add_constraint(dim_var == input_shape[ax])

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:
        symbolic_parse_dict = parse_dict.copy()

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        for ax in range(len(parse_dict['data_in_shape'])):
            if ax not in parse_dict['axes']:
                dim_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = ax)
                symbolic_parse_dict['dim_in_' + str(ax)] = dim_var

        return symbolic_parse_dict

    @staticmethod
    def compute_input_cube_from_output_cube(output_cube: HyperRectangle, parse_dict: dict) -> HyperRectangle:
        # Get required parameters
        original_input_shape = parse_dict['data_in_shape']
        keep_dims = parse_dict['keepdims']

        # Start from the output cube dimensions and offsets
        in_cube_dims = list(original_input_shape).copy()
        in_cube_offset = [
            0,
        ] * len(in_cube_dims)

        # Iterate through input axes
        out_idx = 0
        for ax in range(len(in_cube_dims)):
            if ax in parse_dict['axes']:
                # This axis is reduced
                if keep_dims:
                    # Keepdims is set, so the output cube has a dimension here (which will be 1, as it's the reduction result)
                    out_idx += 1
            else:
                # This axis is not reduced, so copy from output cube
                in_cube_dims[ax] = output_cube.dims[out_idx]
                in_cube_offset[ax] = output_cube.offset[out_idx]
                out_idx += 1

        return HyperRectangle(offset = tuple(in_cube_offset), dims = tuple(in_cube_dims))

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        # Prepare address names
        addr_names = ['data_in', 'data_out']

        # Extract memory base addresses for each of the required components,
        # based on the computed memory configuration
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        # Prepare replacements for non-reduced input sizes
        replacements: dict[str, list[int]] = dict()
        replacement_types = dict()

        for ax in range(len(op_repr['data_in_shape'])):
            if ax not in op_repr['axes']:
                replacements["dim_in_" + str(ax)] = []
                replacement_types["dim_in_" + str(ax)] = pointer_class(uint32_t)

        # Prepare loading schedule lists
        input_load_schedule = []
        output_load_schedule = []

        # Iterate over output cubes to compute corresponding input cubes
        for out_cube in [cube.rectangle for cube in absolute_output_cubes]:
            # Compute input cube
            in_cube = ReduceMeanTileConstraint.compute_input_cube_from_output_cube(out_cube, parse_dict = op_repr)

            # Add replacements for non-reduced input sizes
            for ax in range(len(op_repr['data_in_shape'])):
                if ax not in op_repr['axes']:
                    replacements["dim_in_" + str(ax)].append(in_cube.dims[ax])

            # Append new cubes
            input_load_schedule.append({"data_in": in_cube})
            output_load_schedule.append({"data_out": out_cube})

        # Prepare containing objects with information computed in this function regarding tiling schedule
        # and variable replacement inside operator representation
        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
