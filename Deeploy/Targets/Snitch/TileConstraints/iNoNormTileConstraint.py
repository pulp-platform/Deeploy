# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, TilingSchedule, VariableReplacementScheme


class iNoNormTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer_name = parse_dict['data_in']
        weights_buffer_name = parse_dict['weights']
        bias_buffer_name = parse_dict['bias']
        output_buffer_name = parse_dict['data_out']

        # Add I/O dimensions to the model as variables
        for buffer_name in [input_buffer_name, weights_buffer_name, bias_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_shape = ctxt.lookup(input_buffer_name).shape

        weigths_buffer_shape_len = len(ctxt.lookup(weights_buffer_name).shape)
        bias_buffer_shape_len = len(ctxt.lookup(bias_buffer_name).shape)

        weights_last_dim_var = tiler_model.get_tensor_dim_var(tensor_name = weights_buffer_name,
                                                              dim_idx = weigths_buffer_shape_len - 1)
        bias_last_dim_var = tiler_model.get_tensor_dim_var(tensor_name = bias_buffer_name,
                                                           dim_idx = bias_buffer_shape_len - 1)

        tiler_model.add_constraint(bias_last_dim_var == weights_last_dim_var)

        for dim in range(len(input_shape)):
            input_dim_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = dim)
            weight_dim_var = tiler_model.get_tensor_dim_var(tensor_name = weights_buffer_name, dim_idx = dim)
            output_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = dim)
            tiler_model.add_constraint(input_dim_var == output_dim_var)
            tiler_model.add_constraint(weight_dim_var == output_dim_var)

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in', 'weights', 'bias', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"size": []}
        replacement_types = {"size": pointer_class(uint32_t)}

        input_cubes = []
        weight_cubes = []
        bias_cubes = []

        for output_cube in output_cubes:

            size = np.prod(output_cube.dims[1:])
            last_dim_length = output_cube.dims[-1]

            replacements['size'].append(size)

            input_cubes.append(output_cube)
            weight_cubes.append(output_cube)
            bias_cubes.append(output_cube)

        input_load_schedule = []
        output_load_schedule = []

        for inp, w, b in zip(input_cubes, weight_cubes, bias_cubes):
            input_load_schedule.append({"data_in": inp, "weights": w, "bias": b})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
