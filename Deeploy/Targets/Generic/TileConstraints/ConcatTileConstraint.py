# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy

import numpy as np

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, TilingSchedule, VariableReplacementScheme


class ConcatTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer1_name = parse_dict['data_in_1']
        input_buffer2_name = parse_dict['data_in_2']
        output_buffer_name = parse_dict['data_out']

        for buffer_name in [input_buffer1_name, input_buffer2_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input1_shape = ctxt.lookup(input_buffer1_name).shape
        output_shape = ctxt.lookup(output_buffer_name).shape

        axis = parse_dict['axis']
        pos_axis = axis if axis >= 0 else len(input1_shape) + axis

        for dim in range(len(input1_shape)):
            input_dim1_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer1_name, dim_idx = dim)
            input_dim2_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer2_name, dim_idx = dim)
            output_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = dim)

            if dim == pos_axis:
                tiler_model.add_constraint(input_dim1_var + input_dim2_var == output_dim_var)
            else:
                tiler_model.add_constraint(input_dim1_var == output_dim_var)
                tiler_model.add_constraint(input_dim2_var == input_dim1_var)

        for dim in range(pos_axis, len(input1_shape), 1):

            input_dim1_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer1_name, dim_idx = dim)
            input_dim2_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer2_name, dim_idx = dim)
            output_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = dim)

            tiler_model.add_constraint(input_dim1_var == input1_shape[dim])
            tiler_model.add_constraint(output_dim_var == output_shape[dim])

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in_1', 'data_in_2', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"iterations": [], "in1TransferLength": [], "in2TransferLength": []}
        replacement_types = {
            "iterations": pointer_class(uint16_t),
            "in1TransferLength": pointer_class(uint16_t),
            "in2TransferLength": pointer_class(uint16_t)
        }

        in1_shape = ctxt.lookup(op_repr['data_in_1']).shape
        in2_shape = ctxt.lookup(op_repr['data_in_2']).shape

        data_in1 = ctxt.lookup(op_repr['data_in_1'])
        data_in2 = ctxt.lookup(op_repr['data_in_2'])

        axis = op_repr['axis']
        pos_axis = axis if axis >= 0 else len(in1_shape) + axis

        for cube in output_cubes:
            new_iterations = np.prod(cube.dims[:axis])
            replacements["iterations"].append(new_iterations)

        input_load_schedule = []
        output_load_schedule = []

        for cube in output_cubes:

            in1_cube = copy.deepcopy(cube)
            in2_cube = copy.deepcopy(cube)

            if pos_axis < (len(in1_shape) - 1):
                in1_cube.dims = (*in1_cube.dims[:pos_axis], in1_shape[pos_axis], *in1_cube.dims[pos_axis + 1:])
                in2_cube.dims = (*in2_cube.dims[:pos_axis], in2_shape[pos_axis], *in2_cube.dims[pos_axis + 1:])

            else:
                in1_cube.dims = (*in1_cube.dims[:pos_axis], in1_shape[pos_axis])
                in2_cube.dims = (*in2_cube.dims[:pos_axis], in2_shape[pos_axis])

            replacements["in1TransferLength"].append(
                np.prod(in1_cube.dims[pos_axis:]) * (data_in1._type.referenced_type.type_width // 8))
            replacements["in2TransferLength"].append(
                np.prod(in2_cube.dims[pos_axis:]) * (data_in2._type.referenced_type.type_width // 8))

            input_load_schedule.append({"data_in_1": in1_cube, "data_in_2": in2_cube})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
