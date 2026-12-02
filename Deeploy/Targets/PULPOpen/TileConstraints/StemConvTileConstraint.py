# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint8_t, uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme

from .ConvTileConstraint import Conv2DTileConstraint


class RQStemConv2DTileConstraint(TileConstraint):
    """Convolution that both reads and writes channels-first.

    Used for a network's first layer, whose input arrives channels-first and
    whose consumer, the depthwise kernel, reads channels-first: leaving the node
    in that layout removes a transpose on either side of it. The reduction runs
    over all input channels, so only the output channels and the spatial axes
    are tiled.
    """

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        mul_buffer_name = parse_dict['mul']
        add_buffer_name = parse_dict['add']
        output_buffer_name = parse_dict['data_out']

        strides = parse_dict["strides"]
        padding = parse_dict["pads"]

        for buffer_name in [
                input_buffer_name, weight_buffer_name, mul_buffer_name, add_buffer_name, output_buffer_name
        ]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)

        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 3)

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

        input_buffer = ctxt.lookup(input_buffer_name)
        effective_height = input_height_var + ((padding[0] + padding[2]) * (input_height_var == input_buffer.shape[2]))
        effective_width = input_width_var + ((padding[1] + padding[3]) * (input_width_var == input_buffer.shape[3]))

        tiler_model.add_constraint(
            (output_height_var == (effective_height - (weight_height_var - 1) - 1) // strides[0] + 1))
        tiler_model.add_constraint(
            (output_width_var == (effective_width - (weight_width_var - 1) - 1) // strides[1] + 1))

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 3)

        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 1)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 2)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 3)

        strides = parse_dict["strides"]
        pads = parse_dict["pads"]

        # the kernel accumulates over every input channel, so that axis stays whole
        tiler_model.add_constraint(input_channel_var == parse_dict['ch_im_in'])
        tiler_model.add_constraint(weight_in_channel_var == parse_dict['ch_im_in'])
        tiler_model.add_constraint(weight_height_var == parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(weight_width_var == parse_dict['dim_kernel_y'])

        tiler_model.add_constraint(input_height_var >= parse_dict['dim_kernel_x'] + pads[0], strategy = None)
        tiler_model.add_constraint(input_width_var >= parse_dict['dim_kernel_y'] + pads[1], strategy = None)

        tiler_model.add_constraint((input_height_var % strides[0]) == 0)
        tiler_model.add_constraint((input_width_var % strides[1]) == 0)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        symbolic_parse_dict = parse_dict.copy()
        # the accumulator column above follows the output tile's height
        symbolic_parse_dict['dim_im_out_x'] = tiler_model.get_tensor_dim_var(output_buffer.name, 2)
        symbolic_parse_dict['dim_im_in_x'] = tiler_model.get_tensor_dim_var(input_buffer.name, 2)
        symbolic_parse_dict['dim_kernel_x'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 2)
        symbolic_parse_dict['dim_kernel_y'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 3)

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

        var_weight = op_repr['weight']
        var_in = op_repr['data_in']
        var_out = op_repr['data_out']

        weight_shape = ctxt.lookup(var_weight).shape
        weight_c, weight_h, weight_w = weight_shape[1], weight_shape[2], weight_shape[3]
        in_shape = ctxt.lookup(var_in).shape
        out_shape = ctxt.lookup(var_out).shape

        pads = op_repr['pads']
        strides = op_repr['strides']

        replacements: dict[str, list[int]] = {
            "dim_im_in_x": [],
            "dim_im_in_y": [],
            "dim_im_out_x": [],
            "dim_im_out_y": [],
            "ch_im_out": [],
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
            "ch_im_out": pointer_class(uint16_t),
            "padding_y_top": pointer_class(uint8_t),
            "padding_y_bottom": pointer_class(uint8_t),
            "padding_x_left": pointer_class(uint8_t),
            "padding_x_right": pointer_class(uint8_t)
        }

        input_in_cubes = []
        input_add_cubes = []
        input_mul_cubes = []
        input_weight_cubes = []

        for cube in output_cubes:
            (batch_offset, c_offset, h_offset, w_offset) = cube.offset
            (batch_size, c_size, h_size, w_size) = cube.dims

            # computeInputCube speaks channels-last, so hand it the same tile in
            # that order and put the result back
            nhwc_out_cube = HyperRectangle((batch_offset, h_offset, w_offset, c_offset),
                                           (batch_size, h_size, w_size, c_size))
            nhwc_in_cube, padding_tuple = Conv2DTileConstraint.compute_input_cube(
                kernel_shape = (weight_h, weight_w),
                pads = pads,
                strides = strides,
                input_c_size = weight_c,
                output_cube = nhwc_out_cube,
                output_dims = (out_shape[0], out_shape[2], out_shape[3]),
                input_dims = (in_shape[0], in_shape[2], in_shape[3]),
            )
            padding_left, padding_right, padding_top, padding_bottom = padding_tuple

            nchw_in_cube = HyperRectangle((nhwc_in_cube.offset[0], 0, nhwc_in_cube.offset[1], nhwc_in_cube.offset[2]),
                                          (nhwc_in_cube.dims[0], weight_c, nhwc_in_cube.dims[1], nhwc_in_cube.dims[2]))

            replacements['dim_im_in_x'].append(nchw_in_cube.dims[2])
            replacements['dim_im_in_y'].append(nchw_in_cube.dims[3])
            replacements['dim_im_out_x'].append(h_size)
            replacements['dim_im_out_y'].append(w_size)
            replacements['ch_im_out'].append(c_size)
            replacements['padding_y_top'].append(padding_top)
            replacements['padding_y_bottom'].append(padding_bottom)
            replacements['padding_x_left'].append(padding_left)
            replacements['padding_x_right'].append(padding_right)

            requant_cube = HyperRectangle((c_offset,), (c_size,))
            input_in_cubes.append(nchw_in_cube)
            input_weight_cubes.append(HyperRectangle((c_offset, 0, 0, 0), (c_size, weight_c, weight_h, weight_w)))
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
