# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint8_t, uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.Targets.PULPOpen.TileConstraints.ConvTileConstraint import Conv2DTileConstraint
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import PerformanceHint, TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class RQDWConv2DTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        '''
        This function add geometrical constraints for a PULP Im2Col Convolution Tilling.
        '''

        # Get to-be-tiled tensor's buffers
        input_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        mul_buffer_name = parse_dict['mul']
        add_buffer_name = parse_dict['add']
        output_buffer_name = parse_dict['data_out']

        strides = parse_dict["strides"]
        padding = parse_dict["pads"]
        dilation = parse_dict["dilations"]

        # Add I/O dimensions to the model as variables
        for buffer_name in [
                input_buffer_name, weight_buffer_name, mul_buffer_name, add_buffer_name, output_buffer_name
        ]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # SCHEREMO: NCHW layout

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)

        # SCHEREMO: CHW layout

        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 1)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)

        # SCHEREMO: NHWC layout

        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        add_channel_var = tiler_model.get_tensor_dim_var(tensor_name = add_buffer_name, dim_idx = 0)
        mul_channel_var = tiler_model.get_tensor_dim_var(tensor_name = mul_buffer_name, dim_idx = 0)

        # map output dims to inputs dims
        tiler_model.add_constraint(output_batch_var == input_batch_var)  # Batch
        tiler_model.add_constraint(output_channel_var == weight_out_channel_var)  # Output Channel
        tiler_model.add_constraint(output_channel_var == input_channel_var)  # Input Channel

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

        # Get to-be-tiled tensor's buffers
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name, dim_idx = 1)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name, dim_idx = 2)

        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 3)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)

        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 1)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 2)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 0)

        # SCHEREMO: Work around tiling issue with non-wordaligned accesses
        if "L3" in ctxt.lookup(parse_dict['data_in'])._memoryLevel:
            tiler_model.add_tile_size_divisible_constraint(parse_dict, 'ch_im_in', input_channel_var, 4)

        strides = parse_dict["strides"]
        pads = parse_dict["pads"]

        tiler_model.add_constraint(weight_height_var == parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(weight_width_var == parse_dict['dim_kernel_y'])

        # VIC: Constraint the minimum tile size such that we can apply at least one kernel on it
        # SCHEREMO: Account for padding - needed for MobileNetv1
        tiler_model.add_constraint(output_height_var >= 1 + max([pads[0], pads[2]]))
        tiler_model.add_constraint(output_width_var >= 1 + max([pads[1], pads[3]]))

        tiler_model.add_constraint(input_height_var >= parse_dict['dim_kernel_x'] + pads[0],
                                   strategy = PerformanceHint(1))
        tiler_model.add_constraint(input_height_var >= parse_dict['dim_kernel_y'] + pads[1],
                                   strategy = PerformanceHint(1))

        tiler_model.add_constraint((input_height_var % strides[0]) == 0)
        tiler_model.add_constraint((input_width_var % strides[1]) == 0)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['ch_im_in'] = tiler_model.get_tensor_dim_var(input_buffer.name, 1)
        symbolic_parse_dict['dim_kernel_x'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 1)
        symbolic_parse_dict['dim_kernel_y'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 2)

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
        var_out = op_repr['data_out']

        input_in_cubes = []
        input_add_cubes = []
        input_mul_cubes = []
        input_weight_cubes = []
        replacements: dict[str, list[int]] = {
            "dim_im_in_x": [],
            "dim_im_in_y": [],
            "dim_im_out_x": [],
            "dim_im_out_y": [],
            "ch_im_out": [],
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
            "ch_im_out": pointer_class(uint16_t),
            "ch_im_in": pointer_class(uint16_t),
            "padding_y_top": pointer_class(uint8_t),
            "padding_y_bottom": pointer_class(uint8_t),
            "padding_x_left": pointer_class(uint8_t),
            "padding_x_right": pointer_class(uint8_t)
        }

        weight_h = ctxt.lookup(var_weight).shape[1]
        weight_w = ctxt.lookup(var_weight).shape[2]

        pads = op_repr['pads']
        strides = op_repr['strides']

        for cube in output_cubes:

            (batch_offset, h_offset, w_offset, c_offset) = cube.offset
            (batch_size, h_size, w_size, c_size) = cube.dims

            nhwc_in_cube, padding_tuple = Conv2DTileConstraint.compute_input_cube((weight_h, weight_w), pads, strides,
                                                                                  c_size, cube,
                                                                                  ctxt.lookup(var_out).shape)
            padding_left, padding_right, padding_top, padding_bottom = padding_tuple

            nchw_in_cube = HyperRectangle(
                (nhwc_in_cube.offset[0], c_offset, nhwc_in_cube.offset[1], nhwc_in_cube.offset[2]),
                (nhwc_in_cube.dims[0], c_size, nhwc_in_cube.dims[1], nhwc_in_cube.dims[2]))

            requant_cube = HyperRectangle((c_offset,), (c_size,))
            weight_cube = HyperRectangle((c_offset, 0, 0, 0), (c_size, weight_h, weight_w, 1))

            replacements['dim_im_in_x'].append(nchw_in_cube.dims[2])
            replacements['dim_im_in_y'].append(nchw_in_cube.dims[3])
            replacements['dim_im_out_x'].append(h_size)
            replacements['dim_im_out_y'].append(w_size)
            replacements['ch_im_out'].append(c_size)
            replacements['ch_im_in'].append(c_size)

            replacements['padding_y_top'].append(padding_top)
            replacements['padding_y_bottom'].append(padding_bottom)
            replacements['padding_x_left'].append(padding_left)
            replacements['padding_x_right'].append(padding_right)

            input_in_cubes.append(nchw_in_cube)
            input_add_cubes.append(requant_cube)
            input_mul_cubes.append(requant_cube)
            input_weight_cubes.append(weight_cube)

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


class DWConv2DTileConstraint(Conv2DTileConstraint):

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        # Inherit from regular Conv2D policy constraints
        tiler_model = Conv2DTileConstraint.add_policy_constraint(tiler_model, parse_dict, ctxt)

        # Add constraint for relationship between in and out number of channels
        # TODO: Fix DW kernel to include group info and support channel tiling
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        tiler_model.add_constraint((input_channel_var == parse_dict['ch_im_in']))
        tiler_model.add_constraint((output_channel_var == parse_dict['ch_im_out']))

        return tiler_model
