# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class RQPWConv2DTileConstraint(TileConstraint):
    """1x1 / stride 1 / no-pad convolution with a channels-first output.

    Mirrors RQDWConv2DTileConstraint, which reads channels-first and writes
    channels-last: together the two alternate without a layout change in
    between. The input keeps the channels-last order the kernel multiplies in,
    so only the output tensor's axes move.
    """

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        mul_buffer_name = parse_dict['mul']
        add_buffer_name = parse_dict['add']
        output_buffer_name = parse_dict['data_out']

        for buffer_name in [
                input_buffer_name, weight_buffer_name, mul_buffer_name, add_buffer_name, output_buffer_name
        ]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)

        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)

        # channels-first output
        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        add_channel_var = tiler_model.get_tensor_dim_var(tensor_name = add_buffer_name, dim_idx = 0)
        mul_channel_var = tiler_model.get_tensor_dim_var(tensor_name = mul_buffer_name, dim_idx = 0)

        tiler_model.add_constraint(output_batch_var == input_batch_var)
        tiler_model.add_constraint(output_channel_var == weight_out_channel_var)
        tiler_model.add_constraint(output_channel_var == add_channel_var)
        tiler_model.add_constraint(output_channel_var == mul_channel_var)

        # a 1x1 kernel without stride or padding maps the spatial axes one to one
        tiler_model.add_constraint(output_height_var == input_height_var)
        tiler_model.add_constraint(output_width_var == input_width_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 3)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 3)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 1)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 2)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 0)

        # the kernel accumulates the whole reduction, so it cannot be split
        tiler_model.add_constraint(input_channel_var == parse_dict['ch_im_in'])
        tiler_model.add_constraint(weight_in_channel_var == parse_dict['ch_im_in'])
        tiler_model.add_constraint(weight_height_var == 1)
        tiler_model.add_constraint(weight_width_var == 1)

        # two output channels per core keep the 4x2 block whole
        if parse_dict["ch_im_out"] >= 2 * 8:
            tiler_model.add_min_tile_size_constraint(parse_dict, 'ch_im_out', output_channel_var, 2 * 8)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['dim_im_in_x'] = tiler_model.get_tensor_dim_var(input_buffer.name, 1)

        return symbolic_parse_dict

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in', 'weight', 'mul', 'add', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        weight_c = ctxt.lookup(op_repr['weight']).shape[3]

        replacements: dict[str, list[int]] = {
            "dim_im_in_x": [],
            "dim_im_in_y": [],
            "dim_im_out_x": [],
            "dim_im_out_y": [],
            "ch_im_out": [],
        }
        replacement_types = {
            "dim_im_in_x": pointer_class(uint16_t),
            "dim_im_in_y": pointer_class(uint16_t),
            "dim_im_out_x": pointer_class(uint16_t),
            "dim_im_out_y": pointer_class(uint16_t),
            "ch_im_out": pointer_class(uint16_t),
        }

        input_in_cubes = []
        input_add_cubes = []
        input_mul_cubes = []
        input_weight_cubes = []

        for cube in output_cubes:
            (batch_offset, c_offset, h_offset, w_offset) = cube.offset
            (batch_size, c_size, h_size, w_size) = cube.dims

            in_cube = HyperRectangle((batch_offset, h_offset, w_offset, 0), (batch_size, h_size, w_size, weight_c))

            replacements['dim_im_in_x'].append(h_size)
            replacements['dim_im_in_y'].append(w_size)
            replacements['dim_im_out_x'].append(h_size)
            replacements['dim_im_out_y'].append(w_size)
            replacements['ch_im_out'].append(c_size)

            input_in_cubes.append(in_cube)
            requant_cube = HyperRectangle((c_offset,), (c_size,))
            input_weight_cubes.append(HyperRectangle((c_offset, 0, 0, 0), (c_size, 1, 1, weight_c)))
            input_add_cubes.append(requant_cube)
            input_mul_cubes.append(requant_cube)

        input_load_schedule = []
        output_load_schedule = []

        for a, b, add, mul in zip(input_in_cubes, input_weight_cubes, input_add_cubes, input_mul_cubes):
            input_load_schedule.append({"data_in": a, "weight": b, "add": add, "mul": mul})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
