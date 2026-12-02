# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint8_t, uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class ConvTranspose2DTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        # Register all tensors that participate in the tiled operator. The tiler will
        # create symbolic variables for each tensor dimension and solve over them.
        input_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        output_buffer_name = parse_dict['data_out']

        for buffer_name in [input_buffer_name, weight_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # Symbolic dimensions for NCHW input and output, and [Cin, Cout/group, Kh, Kw] weights.
        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)

        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 1)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 3)

        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        # Geometrical constraints: batch is preserved, the weight Cin must match input Cin,
        # and in this first implementation H/W are not tiled, so they stay equal to the
        # full tensor shapes known from the context.
        tiler_model.add_constraint(output_batch_var == input_batch_var)
        tiler_model.add_constraint(weight_in_channel_var == input_channel_var)
        tiler_model.add_constraint(output_height_var == ctxt.lookup(output_buffer_name).shape[2])
        tiler_model.add_constraint(output_width_var == ctxt.lookup(output_buffer_name).shape[3])
        tiler_model.add_constraint(input_height_var == ctxt.lookup(input_buffer_name).shape[2])
        tiler_model.add_constraint(input_width_var == ctxt.lookup(input_buffer_name).shape[3])
        tiler_model.add_constraint(weight_height_var == ctxt.lookup(weight_buffer_name).shape[2])
        tiler_model.add_constraint(weight_width_var == ctxt.lookup(weight_buffer_name).shape[3])

        if parse_dict['group'] == 1:
            # For the regular case, the only tiled dimension is Cout, so the output tile
            # channel count must match the weight tile channel count.
            tiler_model.add_constraint(output_channel_var == weight_out_channel_var)
        else:
            # Grouped ConvTranspose is kept conservative for now: no real Cout slicing is
            # enforced on the weight tensor because the grouped layout needs dedicated handling.
            tiler_model.add_constraint(output_channel_var == ctxt.lookup(output_buffer_name).shape[1])
            tiler_model.add_constraint(weight_out_channel_var == ctxt.lookup(weight_buffer_name).shape[1])

        if parse_dict.get('has_bias', "false") == "true":
            # Bias follows the tiled output channels one-to-one.
            bias_buffer_name = parse_dict['bias']
            tiler_model.add_tensor_dim_to_model(ctxt, bias_buffer_name)
            bias_channel_var = tiler_model.get_tensor_dim_var(tensor_name = bias_buffer_name, dim_idx = 0)
            tiler_model.add_constraint(bias_channel_var == output_channel_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        input_shape = ctxt.lookup(input_buffer_name).shape
        output_shape = ctxt.lookup(output_buffer_name).shape

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)

        # Policy constraints: keep the full input resident and tile only along output
        # channels. This is the simplest correct strategy for ConvTranspose because it
        # avoids the inverse spatial dependency problem on H/W tiles.
        tiler_model.add_constraint(input_batch_var == input_shape[0])
        tiler_model.add_constraint(input_channel_var == input_shape[1])
        tiler_model.add_constraint(output_batch_var == output_shape[0])

        if parse_dict['group'] == 1 and parse_dict["ch_im_out"] >= 8:
            # Do not create tiny channel tiles unless necessary. This reduces overhead
            # from DMA/codegen and keeps the kernel granularity reasonable.
            tiler_model.add_min_tile_size_constraint(parse_dict, 'ch_im_out', output_channel_var, 8)

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        # The solver gives us output tiles. For each output tile we must reconstruct the
        # exact input/weight/bias tiles that must be transferred into the target memory.
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in', 'weight', 'data_out']
        has_bias = op_repr.get('has_bias', "false") == "true"
        if has_bias:
            addr_names.append('bias')

        # Resolve base addresses in the target memory level (typically L1) for all tensors
        # used by this tiled operator.
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        input_shape = ctxt.lookup(op_repr['data_in']).shape
        weight_shape = ctxt.lookup(op_repr['weight']).shape

        input_in_cubes = []
        input_weight_cubes = []
        input_bias_cubes = []

        replacements = {
            "ch_im_out": [],
            "batch": [],
        }
        replacement_types = {
            "ch_im_out": pointer_class(uint16_t),
            "batch": pointer_class(uint8_t),
        }

        for cube in output_cubes:
            # Output tiles are NCHW. Since we only tile along C_out, only the channel
            # offset/size are relevant here.
            _, c_offset, _, _ = cube.offset
            n_size, c_size, _, _ = cube.dims

            # Input is kept whole for every tile in this first implementation.
            input_in_cubes.append(HyperRectangle((0, 0, 0, 0), tuple(input_shape)))

            if op_repr['group'] == 1:
                # Slice the weight tensor along the output-channel axis so the kernel sees
                # only the filters needed for the current output tile.
                weight_offset = (0, c_offset, 0, 0)
                weight_dims = (weight_shape[0], c_size, weight_shape[2], weight_shape[3])
            else:
                # Conservative grouped fallback: use full weights until grouped slicing is
                # implemented explicitly for ConvTranspose tiling.
                weight_offset = (0, 0, 0, 0)
                weight_dims = tuple(weight_shape)

            input_weight_cubes.append(HyperRectangle(weight_offset, weight_dims))

            if has_bias:
                if op_repr['group'] == 1:
                    # Bias is sliced exactly like the output channels.
                    input_bias_cubes.append(HyperRectangle((c_offset,), (c_size,)))
                else:
                    input_bias_cubes.append(HyperRectangle((0,), (ctxt.lookup(op_repr['bias']).shape[0],)))

            # These replacements are injected into the template so each kernel invocation
            # uses the tile-local shape instead of the global layer shape.
            replacements["ch_im_out"].append(c_size)
            replacements["batch"].append(n_size)

        input_load_schedule = []
        output_load_schedule = []

        # Build the per-tile DMA/load schedule: which tensor cubes must be present before
        # computing each output cube.
        if has_bias:
            for in_cube, weight_cube, bias_cube in zip(input_in_cubes, input_weight_cubes, input_bias_cubes):
                input_load_schedule.append({"data_in": in_cube, "weight": weight_cube, "bias": bias_cube})
        else:
            for in_cube, weight_cube in zip(input_in_cubes, input_weight_cubes):
                input_load_schedule.append({"data_in": in_cube, "weight": weight_cube})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule, output_load_schedule)
        return VariableReplacementScheme(replacements, replacement_types), schedule
