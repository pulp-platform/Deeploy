# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.CommonExtensions.DataTypes import uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation, VariableBuffer
from Deeploy.Targets.Neureka.Templates.ConvTemplate import Neureka2DDWConvTemplate
from Deeploy.Targets.Neureka.TileConstraints.NeurekaConvTileConstraint import NeurekaConvTileConstraint, \
    NeurekaRQSConvTileConstraint, PerTileReplacements
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TilerModel import PerformanceHint, TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, calculate_flat_offset_in_bytes

# Neureka packs depthwise weights into "cinMajor" blocks of this many channels (see
# NeurekaAdjustWeightMemoryLayoutPass). A channel tile can therefore only start on a boundary that
# is a multiple of this value.
_neureka_cin_subtile_3x3 = 28
_NEUREKA_KERNEL_HEIGHT_3x3 = 3
_NEUREKA_KERNEL_WIDTH_3x3 = 3


class NeurekaDWConv2DTileConstraint(NeurekaConvTileConstraint):

    _conv_template = Neureka2DDWConvTemplate

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        output_buffer_name = parse_dict['data_out']

        strides = parse_dict["strides"]
        pads = parse_dict["pads"]

        for buffer_name in [input_buffer_name, weight_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)

        # In depthwise this axis is degenerate (cout == 1): the actual channels are folded into `cinMajor`,
        # not into cout. it is just the size-1 output-channel axis of the weight blob.
        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)

        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        # Map output dims to inputs dims
        tiler_model.add_constraint(output_batch_var == input_batch_var)
        tiler_model.add_constraint(output_channel_var == input_channel_var)

        tiler_model.add_constraint(weight_out_channel_var == weight_out_channel_var.Max())  # dummy since cout=1

        # Since channels are packed in blocks of _NEUREKA_CIN_SUBTILE_3x3 channels, either
        # - channels are not tiled (single tile == full size) or
        # - channels are tiles with a tile size multiple of _NEUREKA_CIN_SUBTILE_3x3
        tiler_model.add_constraint((output_channel_var == output_channel_var.Max()) +
                                   ((output_channel_var % _neureka_cin_subtile_3x3) == 0) >= 1)

        tiler_model.add_constraint(input_height_var >= _NEUREKA_KERNEL_HEIGHT_3x3)
        tiler_model.add_constraint(input_width_var >= _NEUREKA_KERNEL_WIDTH_3x3)

        _, hin, win, _ = ctxt.lookup(input_buffer_name).shape
        effective_height = input_height_var + ((pads[0] + pads[2]) * (input_height_var == hin))
        effective_width = input_width_var + ((pads[1] + pads[3]) * (input_width_var == win))
        output_height = (effective_height - (_NEUREKA_KERNEL_HEIGHT_3x3 - 1) - 1) // strides[0] + 1
        output_width = (effective_width - (_NEUREKA_KERNEL_WIDTH_3x3 - 1) - 1) // strides[1] + 1
        tiler_model.add_constraint(output_height_var == output_height)
        tiler_model.add_constraint(output_width_var == output_width)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['data_in'], dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['data_in'], dim_idx = 2)

        weight_in_channel_major_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['weight'], dim_idx = 1)
        weight_bits_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['weight'], dim_idx = 2)
        weight_bandwidth_var = tiler_model.get_tensor_dim_var(tensor_name = parse_dict['weight'], dim_idx = 3)

        strides = parse_dict["strides"]

        tiler_model.add_constraint((input_height_var % strides[0]) == 0)
        tiler_model.add_constraint((input_width_var % strides[1]) == 0)

        # Force the weight tensor's non-tiled dims to their full size
        tiler_model.add_constraint(weight_in_channel_major_var == weight_in_channel_major_var.Max())
        tiler_model.add_constraint(weight_bits_var == weight_bits_var.Max())
        tiler_model.add_constraint(weight_bandwidth_var == weight_bandwidth_var.Max())

        tiler_model.add_constraint(input_height_var == input_height_var.Max(), strategy = PerformanceHint(1))
        tiler_model.add_constraint(input_width_var == input_width_var.Max(), strategy = PerformanceHint(1))

        return tiler_model

    @classmethod
    def _adjust_input_cube(cls, in_cube: HyperRectangle, output_cube: HyperRectangle) -> HyperRectangle:
        # In DW, each output channel only depends on the corresponding input channel.
        # Therefore we can tile the input channels exactly as the output channels.
        c_offset = output_cube.offset[-1]
        c_size = output_cube.dims[-1]
        return HyperRectangle(in_cube.offset[:-1] + (c_offset,), in_cube.dims[:-1] + (c_size,))

    @classmethod
    def _add_weight_schedule(cls, rep: PerTileReplacements, input_load_schedule: list[dict[str, HyperRectangle]],
                             input_base_offsets: dict[str, list[int]], output_base_offsets: dict[str, list[int]],
                             absolute_output_cubes: list[AbsoluteHyperRectangle], tiling_solution: NodeMemoryConstraint,
                             target_mem_level: str, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> None:
        weight_buffer = ctxt.lookup(op_repr['weight'])
        assert isinstance(weight_buffer, VariableBuffer)
        weight_shape = weight_buffer.shape

        # The DW weight is never tiled: it is always resident in full (in SRAM for the wmem case, or DMA'd
        # whole into L1 otherwise). It is packed as (cout=1, cinMajor, bits, bandwidthBytes), where the
        # channels live in the cinMajor dimension in blocks of _NEUREKA_CIN_SUBTILE_3x3. A channel tile
        # starting at COffset (guaranteed to be a multiple of _NEUREKA_CIN_SUBTILE_3x3 by the geometrical
        # constraint) therefore starts at cinMajor block COffset // _NEUREKA_CIN_SUBTILE_3x3, so we offset
        # the weight base to that block.
        for absolute_cube in absolute_output_cubes:
            c_offset = absolute_cube.absolute_offset[-1]
            cin_major_offset = c_offset // _neureka_cin_subtile_3x3
            weight_cube = HyperRectangle((0, cin_major_offset, 0, 0),
                                         (weight_shape[0], 1, weight_shape[-2], weight_shape[-1]))
            rep.append('weight_addr_offset', uint32_t, calculate_flat_offset_in_bytes(weight_cube, weight_buffer))

        if not (hasattr(weight_buffer, "_memoryLevel") and weight_buffer._memoryLevel == "WeightMemory_SRAM"):
            input_weight_base_offsets, output_weight_base_offsets = cls.extract_base_addr(
                tiling_solution, target_mem_level, op_repr, ['weight'])
            input_base_offsets.update(input_weight_base_offsets)
            output_base_offsets.update(output_weight_base_offsets)

            for load in input_load_schedule:
                load['weight'] = HyperRectangle((0,) * len(weight_shape), tuple(weight_shape))


class NeurekaRQSDWConv2DTileConstraint(NeurekaRQSConvTileConstraint, NeurekaDWConv2DTileConstraint):
    pass
