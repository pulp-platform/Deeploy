# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint8_t, uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.Targets.PULPOpen.TileConstraints.ConvTileConstraint import Conv2DTileConstraint
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class MaxPoolHWTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # Get to-be-tiled tensor's buffers
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        strides = parse_dict["strides"]
        padding = parse_dict["pads"]
        kernel_shape = parse_dict['kernel_shape']

        # Add I/O dimensions to the model as variables
        for buffer_name in [input_buffer.name, output_buffer.name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 3)

        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name, dim_idx = 0)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name, dim_idx = 1)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name, dim_idx = 2)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name, dim_idx = 3)

        # Map output dims to inputs dims
        tiler_model.add_constraint(output_batch_var == input_batch_var)  # Batch
        tiler_model.add_constraint(output_channel_var == input_channel_var)  # Channel

        effective_height = input_height_var + ((padding[0] + padding[2]) * (input_height_var == input_buffer.shape[1]))
        effective_width = input_width_var + ((padding[1] + padding[3]) * (input_width_var == input_buffer.shape[2]))

        tiler_model.add_constraint(
            (output_height_var == (effective_height - (kernel_shape[0] - 1) - 1) // strides[0] + 1))
        tiler_model.add_constraint(
            (output_width_var == (effective_width - (kernel_shape[1] - 1) - 1) // strides[1] + 1))

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # Get to-be-tiled tensor's buffers
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])

        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 3)

        strides = parse_dict["strides"]

        # VIC: Constraint the minimum tile size such that we can apply at least one kernel on it
        tiler_model.add_constraint(input_channel_var == parse_dict['ch_im_in'])
        tiler_model.add_constraint(input_height_var >= parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(input_width_var >= parse_dict['dim_kernel_y'])

        tiler_model.add_constraint((input_height_var % strides[0]) == 0)
        tiler_model.add_constraint((input_width_var % strides[1]) == 0)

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
        var_out = op_repr['data_out']

        input_in_cubes = []
        replacements: dict[str, list[int]] = {
            "dim_im_in_x": [],
            "dim_im_in_y": [],
            "dim_im_out_x": [],
            "dim_im_out_y": [],
            "ch_im_in": [],
            "padding_y_top": [],
            "padding_y_bottom": [],
            "padding_x_left": [],
            "padding_x_right": []
        }

        replacement_types = {
            "dim_im_in_x": pointer_class(uint16_t),
            "dim_im_in_y": pointer_class(uint16_t),
            "dim_im_out_x": pointer_class(uint16_t),
            "dim_im_out_y": pointer_class(uint16_t),
            "ch_im_in": pointer_class(uint16_t),
            "padding_y_top": pointer_class(uint8_t),
            "padding_y_bottom": pointer_class(uint8_t),
            "padding_x_left": pointer_class(uint8_t),
            "padding_x_right": pointer_class(uint8_t)
        }

        kernel_shape = op_repr['kernel_shape']
        pads = op_repr['pads']
        strides = op_repr['strides']

        for cube in output_cubes:
            (batch_offset, h_offset, w_offset, c_offset) = cube.offset
            (batch_size, h_size, w_size, c_size) = cube.dims

            in_cube, padding_tuple = Conv2DTileConstraint.compute_input_cube((kernel_shape[0], kernel_shape[1]), pads,
                                                                             strides, c_size, cube,
                                                                             ctxt.lookup(var_out).shape)
            padding_left, padding_right, padding_top, padding_bottom = padding_tuple

            replacements['dim_im_in_x'].append(in_cube.dims[1])
            replacements['dim_im_in_y'].append(in_cube.dims[2])
            replacements['dim_im_out_x'].append(h_size)
            replacements['dim_im_out_y'].append(w_size)
            replacements['ch_im_in'].append(c_size)

            replacements['padding_y_top'].append(padding_top)
            replacements['padding_y_bottom'].append(padding_bottom)
            replacements['padding_x_left'].append(padding_left)
            replacements['padding_x_right'].append(padding_right)

            input_in_cubes.append(in_cube)

        input_load_schedule = []
        output_load_schedule = []

        for a in input_in_cubes:
            input_load_schedule.append({"data_in": a})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule


# RW: This constraint tiles the channels of maxpool, which avoids issues with padding margin calculations
#  when the default memory level is L3.


class MaxPoolCTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        num_dims = len(ctxt.lookup(input_buffer_name).shape)

        for buffer_name in [input_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # RW: Apply constraints only to the Channel dimension
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = num_dims - 1) ==
            tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = num_dims - 1))

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']
        num_dims = len(ctxt.lookup(input_buffer_name).shape)

        for idx in range(num_dims):
            if idx != num_dims - 1:  # RW: Keep all dimensions except C (index 1 in NCHW) fixed
                tiler_model.add_constraint(
                    tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = idx) == ctxt.lookup(
                        output_buffer_name).shape[idx])
                tiler_model.add_constraint(
                    tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = idx) == ctxt.lookup(
                        input_buffer_name).shape[idx])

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

        input_in_cubes = []
        replacement_types = {}
        replacements: dict[str, list[int]] = {}

        num_dims = len(ctxt.lookup(op_repr['data_in']).shape)
        replacement_types["ch_im_in"] = pointer_class(uint16_t)
        replacements["ch_im_in"] = []

        input_shape = ctxt.lookup(op_repr['data_in']).shape
        output_shape = ctxt.lookup(op_repr['data_out']).shape

        for cube in output_cubes:
            input_offset = list(cube.offset)
            input_dims = list(input_shape)
            input_dims[-1] = cube.dims[-1]
            in_cube = HyperRectangle(tuple(input_offset), tuple(input_dims))
            input_in_cubes.append(in_cube)

            replacements["ch_im_in"].append(input_dims[-1])

        input_load_schedule = []
        output_load_schedule = []

        for a in input_in_cubes:
            input_load_schedule.append({"data_in": a})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
