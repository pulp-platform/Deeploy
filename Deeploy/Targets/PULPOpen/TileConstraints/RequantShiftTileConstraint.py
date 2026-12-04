# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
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


class RequantShiftTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer_name = parse_dict['data_in']
        mul_buffer_name = parse_dict['mul']
        add_buffer_name = parse_dict['add']
        output_buffer_name = parse_dict['data_out']

        # Add I/O dimensions to the model as variables
        for buffer_name in [input_buffer_name, mul_buffer_name, add_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_shape = ctxt.lookup(input_buffer_name).shape

        mul_buffer_shape_len = len(ctxt.lookup(mul_buffer_name).shape)
        add_buffer_shape_len = len(ctxt.lookup(add_buffer_name).shape)

        mul_channel_var = tiler_model.get_tensor_dim_var(tensor_name = mul_buffer_name,
                                                         dim_idx = mul_buffer_shape_len - 1)
        add_channel_var = tiler_model.get_tensor_dim_var(tensor_name = add_buffer_name,
                                                         dim_idx = add_buffer_shape_len - 1)

        tiler_model.add_constraint(mul_channel_var == add_channel_var)

        channels_first = parse_dict['channels_first']
        if not channels_first:
            in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name,
                                                            dim_idx = len(input_shape) - 1)
        else:
            in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)

        tiler_model.add_constraint(mul_channel_var == in_channel_var)

        for dim in range(len(input_shape)):
            input_dim_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = dim)
            output_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = dim)
            tiler_model.add_constraint(input_dim_var == output_dim_var)  # Batch

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in', 'mul', 'add', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        input_cubes = output_cubes

        rq_cubes = []

        replacements = {"size": [], "channel_width": [], "channels": []}
        replacement_types = {
            "size": pointer_class(uint16_t),
            "channel_width": pointer_class(uint16_t),
            "channels": pointer_class(uint16_t)
        }

        for cube in input_cubes:

            if op_repr['channels_first']:
                rq_cube = HyperRectangle((cube.offset[1],), (cube.dims[1],))
                channel_dim = cube.dims[1]
            else:
                rq_cube = HyperRectangle((cube.offset[-1],), (cube.dims[-1],))
                channel_dim = cube.dims[-1]

            rq_cubes.append(rq_cube)

            size = np.prod(cube.dims[1:])
            channel_width = size // channel_dim
            channels = channel_dim

            replacements['size'].append(size)
            replacements['channel_width'].append(channel_width)
            replacements['channels'].append(channels)

        input_load_schedule = []
        output_load_schedule = []

        for a, rq in zip(input_cubes, rq_cubes):
            input_load_schedule.append({"data_in": a, "add": rq, "mul": rq})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
