# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class LayernormTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']
        scale_buffer_name = parse_dict['weight']
        bias_buffer_name = parse_dict['bias']

        for buffer_name in [input_buffer_name, output_buffer_name, scale_buffer_name, bias_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_shape = ctxt.lookup(input_buffer_name).shape
        last_dim_idx = len(input_shape) - 1
        last_dim_len = input_shape[-1]

        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = last_dim_idx) == last_dim_len)
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = last_dim_idx) ==
            tiler_model.get_tensor_dim_var(tensor_name = scale_buffer_name, dim_idx = 0))
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = last_dim_idx) ==
            tiler_model.get_tensor_dim_var(tensor_name = bias_buffer_name, dim_idx = 0))

        for idx, dim in enumerate(input_shape):
            tiler_model.add_constraint(
                tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = idx) ==
                tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = idx))

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        output_cubes = [cube.rectangle for cube in absolute_output_cubes]
        addr_names = ['data_in', 'data_out', 'weight', 'bias']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"size": []}

        replacement_types = {"size": pointer_class(uint16_t)}

        input_load_schedule = []
        output_load_schedule = []

        for cube in output_cubes:
            new_size = np.prod(cube.dims)
            replacements["size"].append(new_size)
            weight_cube = HyperRectangle((0,), (cube.dims[-1],))
            bias_cube = HyperRectangle((0,), (cube.dims[-1],))
            input_load_schedule.append({"data_in": cube, "weight": weight_cube, "bias": bias_cube})
            output_load_schedule.append({"data_out": cube})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule


class LayernormGradTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        grad_in_buffer_name = parse_dict['grad_in']
        data_in_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        bias_buffer_name = parse_dict['bias']
        grad_out_buffer_name = parse_dict['grad_out']

        for buffer_name in [
                grad_in_buffer_name, data_in_buffer_name, weight_buffer_name, bias_buffer_name, grad_out_buffer_name
        ]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_shape = ctxt.lookup(data_in_buffer_name).shape
        last_dim_idx = len(input_shape) - 1
        last_dim_len = input_shape[-1]

        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = data_in_buffer_name, dim_idx = last_dim_idx) == last_dim_len)

        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = data_in_buffer_name, dim_idx = last_dim_idx) ==
            tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0))

        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = data_in_buffer_name, dim_idx = last_dim_idx) ==
            tiler_model.get_tensor_dim_var(tensor_name = bias_buffer_name, dim_idx = 0))

        for idx, dim in enumerate(input_shape):
            tiler_model.add_constraint(
                tiler_model.get_tensor_dim_var(tensor_name = data_in_buffer_name, dim_idx = idx) ==
                tiler_model.get_tensor_dim_var(tensor_name = grad_in_buffer_name, dim_idx = idx))

        for idx, dim in enumerate(input_shape):
            tiler_model.add_constraint(
                tiler_model.get_tensor_dim_var(tensor_name = data_in_buffer_name, dim_idx = idx) ==
                tiler_model.get_tensor_dim_var(tensor_name = grad_out_buffer_name, dim_idx = idx))

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        output_cubes = [cube.rectangle for cube in absolute_output_cubes]
        addr_names = ['grad_in', 'data_in', 'weight', 'bias', 'grad_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"size": []}
        replacement_types = {"size": pointer_class(uint16_t)}

        input_load_schedule = []
        output_load_schedule = []

        for cube in output_cubes:
            new_size = np.prod(cube.dims)
            replacements["size"].append(new_size)

            feature_size = cube.dims[-1]

            weight_cube = HyperRectangle((0,), (feature_size,))
            bias_cube = HyperRectangle((0,), (feature_size,))

            input_load_schedule.append({"grad_in": cube, "data_in": cube, "weight": weight_cube, "bias": bias_cube})

            output_load_schedule.append({"grad_out": cube})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
