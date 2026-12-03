# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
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


class RQConv2DTileConstraint(TileConstraint):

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

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)

        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 1)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 3)

        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        add_channel_var = tiler_model.get_tensor_dim_var(tensor_name = add_buffer_name, dim_idx = 0)
        mul_channel_var = tiler_model.get_tensor_dim_var(tensor_name = mul_buffer_name, dim_idx = 0)

        # Map output dims to inputs dims
        tiler_model.add_constraint(output_batch_var == input_batch_var)  # Batch
        tiler_model.add_constraint(output_channel_var == weight_out_channel_var)  # Output Channel

        tiler_model.add_constraint(output_channel_var == add_channel_var)
        tiler_model.add_constraint(output_channel_var == mul_channel_var)

        input_buffer = ctxt.lookup(input_buffer_name)

        effective_height = input_height_var + ((padding[0] + padding[2]) * (input_height_var == input_buffer.shape[1]))
        effective_width = input_width_var + ((padding[1] + padding[3]) * (input_width_var == input_buffer.shape[2]))

        tiler_model.add_constraint(
            (output_height_var == (effective_height - (weight_height_var - 1) - 1) // strides[0] + 1))
        tiler_model.add_constraint(
            (output_width_var == (effective_width - (weight_width_var - 1) - 1) // strides[1] + 1))

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # Get to-be-tiled tensor's buffers
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 3)

        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 0)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 1)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 2)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 3)

        strides = parse_dict["strides"]
        padding = parse_dict["pads"]

        # VIC: Force at least one row of A and one col of B in the GEMM (since it's a im2col Conv) to avoid partial results
        tiler_model.add_constraint(input_channel_var == parse_dict['ch_im_in'])

        if (parse_dict["ch_im_out"] >= 8):
            tiler_model.add_min_tile_size_constraint(parse_dict, 'ch_im_out', output_channel_var, 8)

        tiler_model.add_constraint(input_height_var >= parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(input_width_var >= parse_dict['dim_kernel_y'])
        tiler_model.add_constraint(weight_in_channel_var == parse_dict['ch_im_in'])

        # VIC: Constraint the minimum tile size such that we can apply at least one kernel on it
        tiler_model.add_constraint(input_height_var >= parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(input_width_var >= parse_dict['dim_kernel_y'])

        tiler_model.add_constraint(weight_height_var == parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(weight_width_var == parse_dict['dim_kernel_y'])

        tiler_model.add_constraint((input_height_var % strides[0]) == 0)
        tiler_model.add_constraint((input_width_var % strides[1]) == 0)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['dim_im_in_x'] = tiler_model.get_tensor_dim_var(input_buffer.name, 1)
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
        var_in = op_repr["data_in"]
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

        weight_h = ctxt.lookup(var_weight).shape[1]
        weight_w = ctxt.lookup(var_weight).shape[2]
        weight_c = ctxt.lookup(var_weight).shape[3]

        pads = op_repr['pads']
        strides = op_repr['strides']

        for cube in output_cubes:
            (batch_offset, h_offset, w_offset, c_offset) = cube.offset
            (batch_size, h_size, w_size, c_size) = cube.dims

            in_cube, padding_tuple = Conv2DTileConstraint.compute_input_cube(
                kernel_shape = (weight_h, weight_w),
                pads = pads,
                strides = strides,
                input_c_size = weight_c,
                output_cube = cube,
                input_dims = ctxt.lookup(var_in).shape,
                output_dims = ctxt.lookup(var_out).shape,
            )

            padding_left, padding_right, padding_top, padding_bottom = padding_tuple

            replacements['dim_im_in_x'].append(in_cube.dims[1])
            replacements['dim_im_in_y'].append(in_cube.dims[2])
            replacements['dim_im_out_x'].append(h_size)
            replacements['dim_im_out_y'].append(w_size)
            replacements['ch_im_out'].append(c_size)

            replacements['padding_y_top'].append(padding_top)
            replacements['padding_y_bottom'].append(padding_bottom)
            replacements['padding_x_left'].append(padding_left)
            replacements['padding_x_right'].append(padding_right)

            input_in_cubes.append(in_cube)

            requant_cube = HyperRectangle((c_offset,), (c_size,))
            weight_cube = HyperRectangle((c_offset, 0, 0, 0), (c_size, weight_h, weight_w, weight_c))

            input_weight_cubes.append(weight_cube)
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


class Conv2DTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        """
        Add geometrical constraints for Conv2D tiling.

        For spatial tiling, input tiles require extra memory for overlap regions
        at tile boundaries (kernel receptive field). This method accounts for worst-case
        overlap on all sides.

        Future optimization: Currently uses worst-case memory allocation (kernel_size - 1
        on all sides). A more memory-efficient approach would compute exact
        per-tile memory requirements during serialize_tiling_solution based on actual tile
        positions, but this requires more extensive framework changes.
        """

        # ===== GET NECESSARY INFORMATION =====
        #   Get to-be-tiled tensor buffers
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        weight_buffer_name = parse_dict['weight']
        bias_buffer_name = parse_dict['bias']

        input_buffer = ctxt.lookup(input_buffer_name)

        #   Get other information
        has_bias = False if parse_dict['has_bias'] == "false" else True

        pads = parse_dict["pads"]
        strides = parse_dict["strides"]
        dilations = parse_dict["dilations"]
        group = parse_dict["group"]

        # ===== ADD I/O DIMS TO MODEL AS VARS =====
        buffers_of_interest = [input_buffer_name, output_buffer_name, weight_buffer_name]
        if has_bias:
            buffers_of_interest.append(bias_buffer_name)

        for buffer_name in buffers_of_interest:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # ===== EXTRACT TENSOR DIMS AS VARS =====
        #   Input
        #   NHWC layout
        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 3)

        #   Output
        #   NHWC layout
        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_height_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_width_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

        #   Weight
        #   C_out - H - W layout - C_in
        #   (with c_in used for grouping different than number of channels)
        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 1)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 3)

        #   Bias (C_out)
        if has_bias:
            bias_dim_var = tiler_model.get_tensor_dim_var(tensor_name = bias_buffer_name, dim_idx = 0)

        # ===== COMPUTE EFFECTIVE INPUT HEIGHT AND WIDTH =====
        #   Assume worst case scenario (data padding on all sides) when tiling on a ceratin dimension.
        effective_input_height = input_height_var + ((pads[0] + pads[2]) *
                                                     (input_height_var == input_buffer.shape[1])) - (
                                                         (weight_height_var - 1) *
                                                         (input_height_var != input_buffer.shape[1]))
        effective_input_width = input_width_var + ((pads[1] + pads[3]) * (input_width_var == input_buffer.shape[2])) - (
            (weight_width_var - 1) * (input_width_var != input_buffer.shape[2]))

        # ===== ADD CONSTRAINTS =====
        #   Add constraint for batch size match between input and output
        tiler_model.add_constraint(output_batch_var == input_batch_var)

        #   Add constraint for input width and height sizes match
        #   (Depends on output height and width, kernel size, padding, dilations, and strides.
        #   For more information on the connections, see ONNX and/or Torch Conv2D documentation).
        tiler_model.add_constraint((output_height_var == (effective_input_height - dilations[0] *
                                                          (weight_height_var - 1) - 1) // strides[0] + 1))
        tiler_model.add_constraint(
            (output_width_var == (effective_input_width - dilations[1] * (weight_width_var - 1) - 1) // strides[1] + 1))

        #   Add constraint for input channel size match
        #   (Depends on weight output channel and conv grouping)
        tiler_model.add_constraint(input_channel_var == (weight_in_channel_var * group))

        #   Add constraint for weight output channels to match
        #   output number of channels
        tiler_model.add_constraint(weight_out_channel_var == output_channel_var)

        #   Add constraint for bias size to match number of output channels
        if has_bias:
            tiler_model.add_constraint(bias_dim_var == output_channel_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # ===== GET NECESSARY INFORMATION =====
        #   Get to-be-tiled tensor buffers
        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        #   Get other information
        pads = parse_dict["pads"]
        strides = parse_dict["strides"]

        # ===== EXTRACT TENSOR DIMS AS VARS =====
        #   Input
        #   NHWC layout
        input_height_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)
        input_width_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 3)

        #   Weight
        #   C_out - H - W layout - C_in
        #   (with c_in used for grouping different than number of channels)
        weight_height_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 1)
        weight_width_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 2)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 3)

        # ===== COMPUTE EFFECTIVE INPUT HEIGHT AND WIDTH =====
        #   Assume worst case scenario (data padding on all sides) when tiling on a ceratin dimension.
        effective_input_height = input_height_var + ((pads[0] + pads[2]) *
                                                     (input_height_var == input_buffer.shape[1])) - (
                                                         (weight_height_var - 1) *
                                                         (input_height_var != input_buffer.shape[1]))
        effective_input_width = input_width_var + ((pads[1] + pads[3]) * (input_width_var == input_buffer.shape[2])) - (
            (weight_width_var - 1) * (input_width_var != input_buffer.shape[2]))

        # ===== ADD CONSTRAINTS =====
        #   Keep whole input channels (required for im2col algorithm)
        tiler_model.add_constraint(input_channel_var == parse_dict['ch_im_in'])

        #   Require minimum input spatial dimensions to be at least kernel size for proper convolution application
        tiler_model.add_constraint(effective_input_height >= parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(effective_input_width >= parse_dict['dim_kernel_y'])

        #   Ensure input tiles are compatible with stride
        tiler_model.add_constraint((effective_input_height % strides[0]) == 0)
        tiler_model.add_constraint((effective_input_width % strides[1]) == 0)

        #   Weight should not be tiled
        tiler_model.add_constraint(weight_height_var == parse_dict['dim_kernel_x'])
        tiler_model.add_constraint(weight_width_var == parse_dict['dim_kernel_y'])
        tiler_model.add_constraint(weight_in_channel_var * parse_dict['group'] == parse_dict['ch_im_in'])

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        symbolic_parse_dict = parse_dict.copy()

        symbolic_parse_dict['dim_im_in_x'] = tiler_model.get_tensor_dim_var(input_buffer.name, 1)
        symbolic_parse_dict['dim_im_in_y'] = tiler_model.get_tensor_dim_var(input_buffer.name, 2)

        symbolic_parse_dict['dim_kernel_x'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 1)
        symbolic_parse_dict['dim_kernel_y'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 2)

        symbolic_parse_dict['dim_im_out_x'] = tiler_model.get_tensor_dim_var(output_buffer.name, 1)
        symbolic_parse_dict['dim_im_out_y'] = tiler_model.get_tensor_dim_var(output_buffer.name, 2)

        return symbolic_parse_dict

    @staticmethod
    def compute_input_cube(
        kernel_shape: tuple[int, int],
        pads: tuple[int, int, int, int],
        strides: tuple[int, int],
        input_c_size: int,
        output_cube: HyperRectangle,
        output_dims: tuple[int, int, int],
        input_dims: tuple[int, int, int] | None = None,
        output_absolute_offsets: tuple[int, int, int, int] | None = None,
    ) -> tuple[HyperRectangle, tuple[int, int, int, int]]:

        # Obtain relative and absolute information about the output tile
        (output_batch_offset, output_h_offset, output_w_offset, _) = output_cube.offset
        (output_batch_size, output_h_size, output_w_size, _) = output_cube.dims
        (_, output_h_absolute_offset, output_w_absolute_offset,
         _) = output_absolute_offsets if output_absolute_offsets is not None else output_cube.offset

        # Extract individual pads and strides
        pad_top, pad_left, pad_bottom, pad_right = pads
        stride_h, stride_w = strides

        # Compute actuale tile padding, depending on tile position (keep padding only for margins situated at the edge).
        # Required for the Im2Col kernel that handles 0-padding internally.
        tile_pad_top = pad_top if (output_h_absolute_offset == 0) else 0
        tile_pad_left = pad_left if (output_w_absolute_offset == 0) else 0
        tile_pad_bottom = pad_bottom if (output_h_absolute_offset + output_h_size == output_dims[1]) else 0
        tile_pad_right = pad_right if (output_w_absolute_offset + output_w_size == output_dims[2]) else 0

        # LMACAN: Calculating the per-dimension relative tile offset without padding
        #         The offset is relative to the upstream bigger tile, and represents the offset to
        #         "useful" data, so padding is not included.
        input_h_offset = max(output_h_offset * stride_h - pad_top, 0)
        input_w_offset = max(output_w_offset * stride_w - pad_left, 0)

        # Compute input dimensions according to procedure described in PyTorch's Conv2D documentation
        # Assuming worst case (cutting of (stride - 1) elements at the end of each dimension)
        input_h_size = output_h_size * stride_h + (kernel_shape[0] - 1) - (tile_pad_top + tile_pad_bottom)
        input_w_size = output_w_size * stride_w + (kernel_shape[1] - 1) - (tile_pad_left + tile_pad_right)

        if input_dims is not None:
            # Clamp to remaining input size from the current offset
            # This prevents reading beyond input boundaries for edge tiles
            input_h_size = min(input_h_size, input_dims[1] - input_h_offset)
            input_w_size = min(input_w_size, input_dims[2] - input_w_offset)

        # Generate input tile object
        in_cube = HyperRectangle((output_batch_offset, input_h_offset, input_w_offset, 0),
                                 (output_batch_size, input_h_size, input_w_size, input_c_size))

        return in_cube, (tile_pad_left, tile_pad_right, tile_pad_top, tile_pad_bottom)

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        # Extract rectangle information (offsets and dimensions) from output cubes
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        # Extract required component information from operator representation
        var_in = op_repr["data_in"]
        var_weight = op_repr['weight']
        var_bias = op_repr['bias']
        var_out = op_repr['data_out']

        group = op_repr["group"]

        # Prepare address names, also handling bias
        if var_bias != "NULL":
            addr_names = ['data_in', 'weight', 'bias', 'data_out']
        else:
            addr_names = ['data_in', 'weight', 'data_out']

        # Extract memory base addresses for each of the required components,
        # based on the computed memory configuration
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        # Prepare cube lists for components
        input_in_cubes = []
        input_weight_cubes = []
        input_bias_cubes = []

        # Prepare replacement lists for the elements inside the operator representation,
        # for the cubes to be computed further down in this function
        replacements: dict[str, list[int]] = {
            "dim_im_in_x": [],
            "dim_im_in_y": [],
            "dim_im_out_x": [],
            "dim_im_out_y": [],
            "ch_im_in": [],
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
            "ch_im_in": pointer_class(uint16_t),
            "ch_im_out": pointer_class(uint16_t),
            "padding_y_top": pointer_class(uint8_t),
            "padding_y_bottom": pointer_class(uint8_t),
            "padding_x_left": pointer_class(uint8_t),
            "padding_x_right": pointer_class(uint8_t)
        }

        # Obtain weight dimensions
        (_, weight_h, weight_w, weight_cin) = ctxt.lookup(var_weight).shape

        # Obtain padding and striding information
        pads = op_repr['pads']
        strides = op_repr['strides']

        # Iterate throught the cubes in which the output will be split for tiling
        for idx, cube in enumerate(output_cubes):
            # Obtain current cube offsets and dimensions
            c_offset = cube.offset[3]
            (_, h_size, w_size, c_size) = cube.dims

            # Compute input cube
            in_cube, padding_tuple = Conv2DTileConstraint.compute_input_cube(
                kernel_shape = (weight_h, weight_w),
                pads = pads,
                strides = strides,
                input_c_size = weight_cin * group,
                output_cube = cube,
                input_dims = ctxt.lookup(var_in).shape,
                output_dims = ctxt.lookup(var_out).shape,
                output_absolute_offsets = absolute_output_cubes[idx].absolute_offset)

            # Extract individual padding
            padding_left, padding_right, padding_top, padding_bottom = padding_tuple

            # Add element information for the operator representation
            replacements['dim_im_in_x'].append(in_cube.dims[1])
            replacements['dim_im_in_y'].append(in_cube.dims[2])

            replacements['dim_im_out_x'].append(h_size)
            replacements['dim_im_out_y'].append(w_size)

            replacements['ch_im_in'].append(weight_cin * group)
            replacements['ch_im_out'].append(c_size)

            replacements['padding_y_top'].append(padding_top)
            replacements['padding_y_bottom'].append(padding_bottom)
            replacements['padding_x_left'].append(padding_left)
            replacements['padding_x_right'].append(padding_right)

            # Add input cube with tiling information to the corresponding list
            input_in_cubes.append(in_cube)

            # Obtain and add weight cube with tiling information to the corresponding list
            weight_cube = HyperRectangle((c_offset, 0, 0, 0), (c_size, weight_h, weight_w, weight_cin))
            input_weight_cubes.append(weight_cube)

            # Obtain and add bias cube with tiling information to the corresponding list,
            # if bias exists
            if var_bias != "NULL":
                bias_cube = HyperRectangle((c_offset,), (c_size,))
                input_bias_cubes.append(bias_cube)

        # Prepare loading schedule lists
        input_load_schedule = []
        output_load_schedule = []

        # Create input schedule lists, with bias handling
        if var_bias == "NULL":
            for a, b in zip(input_in_cubes, input_weight_cubes):
                input_load_schedule.append({"data_in": a, "weight": b})
        else:
            for a, b, c in zip(input_in_cubes, input_weight_cubes, input_bias_cubes):
                input_load_schedule.append({"data_in": a, "weight": b, "bias": c})

        # Create output schedule list
        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        # Prepare containing objects with information computed in this function regarding tiling schedule
        # and variable replacement inside operator representation
        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule


class RQConv1DTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        '''
        Add geometrical constraints for a PULP Im2Col Convolution Tiling.
        '''

        # Get to-be-tiled tensor's buffers
        input_buffer_name = parse_dict['data_in']
        weight_buffer_name = parse_dict['weight']
        mul_buffer_name = parse_dict['mul']
        add_buffer_name = parse_dict['add']
        output_buffer_name = parse_dict['data_out']

        pads = parse_dict["pads"]
        stride = parse_dict["strides"][0]
        dilation = parse_dict["dilations"][0]

        # Add I/O dimensions to the model as variables
        for buffer_name in [
                input_buffer_name, weight_buffer_name, mul_buffer_name, add_buffer_name, output_buffer_name
        ]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_length_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)

        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_length_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 1)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)

        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_length_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)

        add_channel_var = tiler_model.get_tensor_dim_var(tensor_name = add_buffer_name, dim_idx = 0)
        mul_channel_var = tiler_model.get_tensor_dim_var(tensor_name = mul_buffer_name, dim_idx = 0)

        # Map output dims to inputs dims
        tiler_model.add_constraint(output_batch_var == input_batch_var)  # Batch
        tiler_model.add_constraint(output_channel_var == weight_out_channel_var)  # Output Channel
        tiler_model.add_constraint(output_channel_var == add_channel_var)
        tiler_model.add_constraint(output_channel_var == mul_channel_var)

        input_buffer = ctxt.lookup(input_buffer_name)
        effective_length = input_length_var + (sum(pads) * (input_length_var == input_buffer.shape[1]))
        tiler_model.add_constraint(
            (output_length_var == (effective_length - (weight_length_var - 1) - 1) // stride + 1))

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        pads = parse_dict["pads"]
        stride = parse_dict["strides"][0]

        input_length_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)

        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 0)
        weight_length_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 1)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 2)

        # VIC: Force at least one row of A and one col of B in GEMM (since it's a im2col Conv) to avoid partial results
        tiler_model.add_constraint(input_channel_var == parse_dict['ch_im_in'])

        if (parse_dict["ch_im_out"] >= 8):
            tiler_model.add_min_tile_size_constraint(parse_dict, 'ch_im_out', output_channel_var, 8)

        tiler_model.add_constraint(input_length_var >= parse_dict['dim_kernel_y'])
        tiler_model.add_constraint(weight_in_channel_var == parse_dict['ch_im_in'])
        tiler_model.add_constraint(weight_length_var == parse_dict['dim_kernel_y'])
        tiler_model.add_constraint((input_length_var % stride) == 0)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['dim_im_in_y'] = tiler_model.get_tensor_dim_var(input_buffer.name, 1)
        symbolic_parse_dict['dim_kernel_y'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 1)
        symbolic_parse_dict['dim_im_out_y'] = tiler_model.get_tensor_dim_var(output_buffer.name, 1)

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
        var_in = op_repr["data_in"]
        var_out = op_repr['data_out']

        input_in_cubes = []
        input_add_cubes = []
        input_mul_cubes = []
        input_weight_cubes = []
        replacements: dict[str, list[int]] = {
            "dim_im_in_y": [],
            "dim_im_out_y": [],
            "ch_im_out": [],
            "padding_y_top": [],
            "padding_y_bottom": [],
        }

        replacement_types = {
            "dim_im_in_y": pointer_class(uint16_t),
            "dim_im_out_y": pointer_class(uint16_t),
            "ch_im_out": pointer_class(uint16_t),
            "padding_y_top": pointer_class(uint8_t),
            "padding_y_bottom": pointer_class(uint8_t),
        }

        weight_l = ctxt.lookup(var_weight).shape[1]
        weight_c = ctxt.lookup(var_weight).shape[2]

        pads = op_repr['pads']
        stride = op_repr['strides'][0]

        for cube in output_cubes:
            (_, _, c_offset) = cube.offset
            (_, l_size, c_size) = cube.dims

            in_cube, (pad_top, pad_bottom) = Conv1DTileConstraint.compute_input_cube(
                kernel_length = weight_l,
                pads = pads,
                stride = stride,
                input_c_size = weight_c,
                output_cube = cube,
                input_dims = ctxt.lookup(var_in).shape,
                output_dims = ctxt.lookup(var_out).shape,
            )

            replacements['dim_im_in_y'].append(in_cube.dims[1])
            replacements['dim_im_out_y'].append(l_size)
            replacements['ch_im_out'].append(c_size)
            replacements['padding_y_top'].append(pad_top)
            replacements['padding_y_bottom'].append(pad_bottom)

            input_in_cubes.append(in_cube)

            requant_cube = HyperRectangle((c_offset,), (c_size,))
            weight_cube = HyperRectangle((c_offset, 0, 0), (c_size, weight_l, weight_c))

            input_weight_cubes.append(weight_cube)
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


class Conv1DTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        """
        Add geometrical constraints for Conv1D tiling.
        """

        # ===== GET NECESSARY INFORMATION =====
        #   Get to-be-tiled tensor buffers
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        weight_buffer_name = parse_dict['weight']
        bias_buffer_name = parse_dict['bias']

        input_buffer = ctxt.lookup(input_buffer_name)

        #   Get other information
        has_bias = False if parse_dict['has_bias'] == "false" else True

        pads = parse_dict["pads"]
        stride = parse_dict["strides"][0]
        dilation = parse_dict["dilations"][0]
        group = parse_dict["group"]

        # ===== ADD I/O DIMS TO MODEL AS VARS =====
        buffers_of_interest = [input_buffer_name, output_buffer_name, weight_buffer_name]
        if has_bias:
            buffers_of_interest.append(bias_buffer_name)

        for buffer_name in buffers_of_interest:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # ===== EXTRACT TENSOR DIMS AS VARS =====
        #   Input
        #   NLC layout
        input_batch_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 0)
        input_length_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 1)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = 2)

        #   Output
        #   NLC layout
        output_batch_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        output_length_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 2)

        #   Weight
        #   C_out - L - C_in
        weight_out_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 0)
        weight_length_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 1)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer_name, dim_idx = 2)

        #   Bias (C_out)
        if has_bias:
            bias_dim_var = tiler_model.get_tensor_dim_var(tensor_name = bias_buffer_name, dim_idx = 0)

        # ===== ADD CONSTRAINTS =====

        #   Assume worst case scenario (data padding on all sides) when tiling on a ceratin dimension.
        effective_input_length_var = input_length_var \
            + (sum(pads) * (input_length_var == input_buffer.shape[1])) \
            - ((weight_length_var - 1) * (input_length_var != input_buffer.shape[1]))

        _output_length_var = (effective_input_length_var - dilation * (weight_length_var - 1) - 1) // stride + 1

        tiler_model.add_constraint(output_batch_var == input_batch_var)
        tiler_model.add_constraint(input_channel_var == (weight_in_channel_var * group))
        tiler_model.add_constraint(weight_out_channel_var == output_channel_var)
        tiler_model.add_constraint(output_length_var == _output_length_var)
        if has_bias:
            tiler_model.add_constraint(bias_dim_var == output_channel_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])

        pads = parse_dict["pads"]
        stride = parse_dict["strides"][0]
        group = parse_dict['group']

        input_length_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 1)
        input_channel_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer.name, dim_idx = 2)

        weight_length_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 1)
        weight_in_channel_var = tiler_model.get_tensor_dim_var(tensor_name = weight_buffer.name, dim_idx = 2)

        effective_input_length = input_length_var \
            + (sum(pads) * (input_length_var == input_buffer.shape[1])) \
            - (weight_length_var - 1) * (input_length_var != input_buffer.shape[1])

        tiler_model.add_constraint(input_channel_var == parse_dict['ch_im_in'])
        tiler_model.add_constraint(effective_input_length >= parse_dict['dim_kernel_y'])
        tiler_model.add_constraint((effective_input_length % stride) == 0)
        tiler_model.add_constraint(weight_length_var == parse_dict['dim_kernel_y'])
        tiler_model.add_constraint(weight_in_channel_var * group == parse_dict['ch_im_in'])

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer = ctxt.lookup(name = parse_dict['data_in'])
        weight_buffer = ctxt.lookup(name = parse_dict['weight'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['dim_im_in_y'] = tiler_model.get_tensor_dim_var(input_buffer.name, 1)
        symbolic_parse_dict['dim_kernel_y'] = tiler_model.get_tensor_dim_var(weight_buffer.name, 1)
        symbolic_parse_dict['dim_im_out_y'] = tiler_model.get_tensor_dim_var(output_buffer.name, 1)

        return symbolic_parse_dict

    @staticmethod
    def compute_input_cube(
        kernel_length: int,
        pads: tuple[int, int],
        stride: int,
        input_c_size: int,
        output_cube: HyperRectangle,
        output_dims: tuple[int, int],
        input_dims: tuple[int, int] | None = None,
        output_absolute_offsets: tuple[int, int, int] | None = None,
    ) -> tuple[HyperRectangle, tuple[int, int]]:

        if output_absolute_offsets is None:
            output_absolute_offsets = output_cube.offset

        # Obtain relative and absolute information about the output tile
        (output_batch_offset, output_l_offset, _) = output_cube.offset
        (output_batch_size, output_l_size, _) = output_cube.dims
        (_, output_l_absolute_offset, _) = output_absolute_offsets

        # Extract individual pads and strides
        pad_top, pad_bottom = pads

        # Compute actual tile padding, depending on tile position (keep padding only for margins situated at the edge).
        # Required for the Im2Col kernel that handles 0-padding internally.
        tile_pad_top = pad_top if (output_l_absolute_offset == 0) else 0
        tile_pad_bottom = pad_bottom if (output_l_absolute_offset + output_l_size == output_dims[1]) else 0

        # LMACAN: Calculating the per-dimension relative tile offset without padding
        #         The offset is relative to the upstream bigger tile, and represents the offset to
        #         "useful" data, so padding is not included.
        input_l_offset = max(output_l_offset * stride - pad_top, 0)

        # Compute input dimensions according to procedure described in PyTorch's Conv2D documentation
        # Assuming worst case (cutting of (stride - 1) elements at the end of each dimension)
        input_l_size = output_l_size * stride + (kernel_length - 1) - (tile_pad_top + tile_pad_bottom)

        if input_dims is not None:
            # Clamp to remaining input size from the current offset
            # This prevents reading beyond input boundaries for edge tiles
            input_l_size = min(input_l_size, input_dims[1] - input_l_offset)

        # Generate input tile object
        in_cube = HyperRectangle((output_batch_offset, input_l_offset, 0),
                                 (output_batch_size, input_l_size, input_c_size))

        return in_cube, (tile_pad_top, tile_pad_bottom)

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        # Extract rectangle information (offsets and dimensions) from output cubes
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        # Extract required component information from operator representation
        var_in = op_repr["data_in"]
        var_weight = op_repr['weight']
        var_bias = op_repr['bias']
        var_out = op_repr['data_out']
        group = op_repr["group"]

        # Prepare address names, also handling bias
        if var_bias != "NULL":
            addr_names = ['data_in', 'weight', 'bias', 'data_out']
        else:
            addr_names = ['data_in', 'weight', 'data_out']

        # Extract memory base addresses for each of the required components,
        # based on the computed memory configuration
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        # Prepare cube lists for components
        input_in_cubes = []
        input_weight_cubes = []
        input_bias_cubes = []

        # Prepare replacement lists for the elements inside the operator representation,
        # for the cubes to be computed further down in this function
        replacements: dict[str, list[int]] = {
            "dim_im_in_y": [],
            "dim_im_out_y": [],
            "ch_im_in": [],
            "ch_im_out": [],
            "padding_y_top": [],
            "padding_y_bottom": [],
        }

        replacement_types = {
            "dim_im_in_y": pointer_class(uint16_t),
            "dim_im_out_y": pointer_class(uint16_t),
            "ch_im_in": pointer_class(uint16_t),
            "ch_im_out": pointer_class(uint16_t),
            "padding_y_top": pointer_class(uint8_t),
            "padding_y_bottom": pointer_class(uint8_t),
        }

        # Obtain weight dimensions
        (_, weight_l, weight_cin) = ctxt.lookup(var_weight).shape

        # Obtain padding and striding information
        pads = op_repr['pads']
        stride = op_repr['strides'][0]

        # Iterate throught the cubes in which the output will be split for tiling
        for idx, cube in enumerate(output_cubes):
            # Obtain current cube offsets and dimensions
            (_, _, c_offset) = cube.offset
            (_, l_size, c_size) = cube.dims

            # Compute input cube
            in_cube, (pad_top, pad_bottom) = Conv1DTileConstraint.compute_input_cube(
                kernel_length = weight_l,
                pads = pads,
                stride = stride,
                input_c_size = weight_cin * group,
                output_cube = cube,
                input_dims = ctxt.lookup(var_in).shape,
                output_dims = ctxt.lookup(var_out).shape,
                output_absolute_offsets = absolute_output_cubes[idx].absolute_offset)

            # Add element information for the operator representation
            replacements['dim_im_in_y'].append(in_cube.dims[1])
            replacements['dim_im_out_y'].append(l_size)
            replacements['ch_im_in'].append(weight_cin * group)
            replacements['ch_im_out'].append(c_size)
            replacements['padding_y_top'].append(pad_top)
            replacements['padding_y_bottom'].append(pad_bottom)

            # Add input cube with tiling information to the corresponding list
            input_in_cubes.append(in_cube)

            # Obtain and add weight cube with tiling information to the corresponding list
            weight_cube = HyperRectangle((c_offset, 0, 0), (c_size, weight_l, weight_cin))
            input_weight_cubes.append(weight_cube)

            # Obtain and add bias cube with tiling information to the corresponding list,
            # if bias exists
            if var_bias != "NULL":
                bias_cube = HyperRectangle((c_offset,), (c_size,))
                input_bias_cubes.append(bias_cube)

        # Prepare loading schedule lists
        input_load_schedule = []
        output_load_schedule = []

        # Create input schedule lists, with bias handling
        if var_bias == "NULL":
            for a, b in zip(input_in_cubes, input_weight_cubes):
                input_load_schedule.append({"data_in": a, "weight": b})
        else:
            for a, b, c in zip(input_in_cubes, input_weight_cubes, input_bias_cubes):
                input_load_schedule.append({"data_in": a, "weight": b, "bias": c})

        # Create output schedule list
        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        # Prepare containing objects with information computed in this function regarding tiling schedule
        # and variable replacement inside operator representation
        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
