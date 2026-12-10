# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t
from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    _invert_permutation, _permute_hyper_rectangle
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, TilingSchedule, VariableReplacementScheme


class TransposeTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        # Add I/O dimensions to the model as variables
        for buffer_name in [input_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # Map output dims to inputs dims
        for idx, perm_idx in enumerate(parse_dict["perm"]):
            tiler_model.add_constraint(
                tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = idx) ==
                tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = perm_idx))

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacement_types = {}
        replacements: dict[str, list[int]] = {}

        num_dims = len(ctxt.lookup(op_repr['data_in']).shape)

        for dim in range(num_dims):
            replacement_types[f"dimLen_{dim}"] = pointer_class(uint16_t)
            replacements[f"dimLen_{dim}"] = []

        inv_perm = _invert_permutation(op_repr['perm'])
        input_cubes = []
        for out_cube in output_cubes:
            in_cube = _permute_hyper_rectangle(out_cube, inv_perm)
            input_cubes.append(in_cube)
            for i, dim in enumerate(in_cube.dims):
                replacements[f"dimLen_{i}"].append(dim)

        input_load_schedule = [{"data_in": cube} for cube in input_cubes]
        output_load_schedule = [{"data_out": cube} for cube in output_cubes]
        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
