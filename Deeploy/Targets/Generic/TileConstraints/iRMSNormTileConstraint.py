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


class iRMSNormTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_name = parse_dict['data_in']
        weight_name = parse_dict['weight']
        output_name = parse_dict['data_out']

        for buffer_name in [input_name, weight_name, output_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_shape = ctxt.lookup(input_name).shape
        last_dim_idx = len(input_shape) - 1
        last_dim_len = input_shape[-1]

        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = input_name, dim_idx = last_dim_idx) == last_dim_len)
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = input_name, dim_idx = last_dim_idx) ==
            tiler_model.get_tensor_dim_var(tensor_name = weight_name, dim_idx = 0))

        for idx, dim in enumerate(input_shape):
            tiler_model.add_constraint(
                tiler_model.get_tensor_dim_var(tensor_name = input_name, dim_idx = idx) ==
                tiler_model.get_tensor_dim_var(tensor_name = output_name, dim_idx = idx))

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in', 'weight', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)
        replacements = {"inputSize": []}
        replacement_types = {"inputSize": pointer_class(uint16_t)}

        for cube in output_cubes:
            new_size = np.prod(cube.dims)
            replacements["inputSize"].append(new_size)

        input_load_schedule = []
        output_load_schedule = []

        for cube in output_cubes:
            weight_cube = HyperRectangle((cube.offset[-1],), (cube.dims[-1],))
            input_load_schedule.append({"data_in": cube, "weight": weight_cube})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
