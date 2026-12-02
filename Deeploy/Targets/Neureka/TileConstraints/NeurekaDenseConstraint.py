# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.CommonExtensions.DataTypes import uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation, VariableBuffer
from Deeploy.Targets.Neureka.Templates.ConvTemplate import Neureka2DDenseConvTemplate
from Deeploy.Targets.Neureka.TileConstraints.NeurekaConvTileConstraint import NeurekaConvTileConstraint, \
    NeurekaRQSConvTileConstraint, PerTileReplacements
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TilerModel import PerformanceHint, TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, calculate_flat_offset_in_bytes


class NeurekaDenseConv2DTileConstraint(NeurekaConvTileConstraint):

    _conv_template = Neureka2DDenseConvTemplate

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        output_buffer_name = parse_dict['data_out']

        strides = parse_dict["strides"]
        padding = parse_dict["pads"]
        dilation = parse_dict["dilations"]

        for buffer_name in [input_buffer_name, weight_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)

        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_in_channel_major_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 1)
        weight_bits_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)
        weight_bandwidth_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 3)

        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        # Map output dims to inputs dims
        tiler_model.add_constraint(output_batch_var == input_batch_var)

        weight_buffer = ctxt.lookup(weight_buffer_name)
        if hasattr(weight_buffer, "_memoryLevel") and weight_buffer._memoryLevel == "WeightMemory_SRAM":
            # No tiling. Weight tensor is a constant statically placed in the weight memory (wmem)
            tiler_model.add_constraint(weight_out_channel_var == weight_out_channel_var.Max())
        else:
            tiler_model.add_constraint(weight_out_channel_var == output_channel_var)

        input_buffer = ctxt.lookup(input_buffer_name)

        effective_height = input_height_var + ((padding[0] + padding[2]) * (input_height_var == input_buffer.shape[1]))
        effective_width = input_width_var + ((padding[1] + padding[3]) * (input_width_var == input_buffer.shape[2]))

        tiler_model.add_constraint((output_height_var == (effective_height - (3 - 1) - 1) // strides[0] + 1))
        tiler_model.add_constraint((output_width_var == (effective_width - (3 - 1) - 1) // strides[1] + 1))

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['data_in'], dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['data_in'], dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['data_in'], dim_idx = 3)

        weight_in_channel_major_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['weight'], dim_idx = 1)
        weight_bits_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['weight'], dim_idx = 2)
        weight_bandwidth_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['weight'], dim_idx = 3)

        strides = parse_dict["strides"]

        tiler_model.add_constraint((input_height_var % strides[0]) == 0)
        tiler_model.add_constraint((input_width_var % strides[1]) == 0)

        tiler_model.add_constraint(input_channel_var == input_channel_var.Max())

        # Force the weight tensor's non-tiled dims to their full size
        tiler_model.add_constraint(weight_in_channel_major_var == weight_in_channel_major_var.Max())
        tiler_model.add_constraint(weight_bits_var == weight_bits_var.Max())
        tiler_model.add_constraint(weight_bandwidth_var == weight_bandwidth_var.Max())

        tiler_model.add_constraint(input_height_var == input_height_var.Max(), strategy = PerformanceHint(1))
        tiler_model.add_constraint(input_width_var == input_width_var.Max(), strategy = PerformanceHint(1))

        tiler_model.add_constraint(input_height_var >= parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(input_width_var >= parse_dict['dim_kernel_y'])

        return tiler_model

    @classmethod
    def _add_weight_schedule(cls, rep: PerTileReplacements, input_load_schedule: list[dict[str, HyperRectangle]],
                             input_base_offsets: dict[str, list[int]], output_base_offsets: dict[str, list[int]],
                             absolute_output_cubes: list[AbsoluteHyperRectangle], tiling_solution: NodeMemoryConstraint,
                             target_mem_level: str, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> None:

        weight_buffer = ctxt.lookup(op_repr['weight'])
        assert isinstance(weight_buffer, VariableBuffer)
        weight_shape = weight_buffer.shape

        if hasattr(weight_buffer, "_memoryLevel") and weight_buffer._memoryLevel == "WeightMemory_SRAM":
            for absolute_cube in absolute_output_cubes:
                c_offset, c_size = absolute_cube.absolute_offset[-1], absolute_cube.rectangle.dims[-1]
                weight_cube = HyperRectangle((c_offset, 0, 0, 0),
                                             (c_size, weight_shape[-3], weight_shape[-2], weight_shape[-1]))
                rep.append('weight_addr_offset', uint32_t, calculate_flat_offset_in_bytes(weight_cube, weight_buffer))
        else:
            input_weight_base_offsets, output_weight_base_offsets = cls.extract_base_addr(
                tiling_solution, target_mem_level, op_repr, ['weight'])
            input_base_offsets.update(input_weight_base_offsets)
            output_base_offsets.update(output_weight_base_offsets)

            for absolute_cube, load in zip(absolute_output_cubes, input_load_schedule):
                c_offset, c_size = absolute_cube.absolute_offset[-1], absolute_cube.rectangle.dims[-1]
                load['weight'] = HyperRectangle((c_offset, 0, 0, 0),
                                                (c_size, weight_shape[-3], weight_shape[-2], weight_shape[-1]))


class NeurekaRQSDenseConv2DTileConstraint(NeurekaRQSConvTileConstraint, NeurekaDenseConv2DTileConstraint):
    pass
