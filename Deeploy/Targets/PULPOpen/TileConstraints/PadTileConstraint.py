# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t, uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class Pad2DTileConstraint(TileConstraint):

    @staticmethod
    def _layout_dims(channels_first: bool) -> tuple[int, int, int, int]:
        """Return the ``(batch, channel, height, width)`` axis indices of a 4D NCHW or NHWC tensor."""
        return (0, 1, 2, 3) if channels_first else (0, 3, 1, 2)

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        for buffer_name in [input_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        batch_dim, channel_dim, height_dim, width_dim = Pad2DTileConstraint._layout_dims(
            bool(parse_dict.get('channels_first', 1)))

        input_batch_var = tiler_model.get_tensor_dim_var(input_buffer_name, batch_dim)
        input_height_var = tiler_model.get_tensor_dim_var(input_buffer_name, height_dim)
        input_width_var = tiler_model.get_tensor_dim_var(input_buffer_name, width_dim)
        input_channel_var = tiler_model.get_tensor_dim_var(input_buffer_name, channel_dim)

        output_batch_var = tiler_model.get_tensor_dim_var(output_buffer_name, batch_dim)
        output_height_var = tiler_model.get_tensor_dim_var(output_buffer_name, height_dim)
        output_width_var = tiler_model.get_tensor_dim_var(output_buffer_name, width_dim)
        output_channel_var = tiler_model.get_tensor_dim_var(output_buffer_name, channel_dim)

        tiler_model.add_constraint(output_batch_var == input_batch_var)
        # pads is in ONNX order [N, C, H, W begin, N, C, H, W end] for both layouts. W padding may be asymmetric.
        pads = parse_dict['pads']
        tiler_model.add_constraint(output_width_var == input_width_var + int(pads[3]) + int(pads[7]))
        tiler_model.add_constraint(output_channel_var == input_channel_var)

        # The input buffer must hold the input rows of every output tile. A tile of height T can lie entirely in
        # the data region and then needs T rows, so only the full-tensor bound H_in (the upper bound of the variable)
        # allows fewer: inputHeight == min(T, H_in). This disjunction says inputHeight >= T or inputHeight == H_in;
        # the second constraint caps it at T.
        input_height_total = ctxt.lookup(input_buffer_name).shape[height_dim]
        tiler_model.add_constraint((input_height_var >= output_height_var) +
                                   (input_height_var == input_height_total) >= 1)
        tiler_model.add_constraint(output_height_var >= input_height_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        batch_dim, channel_dim, height_dim, width_dim = Pad2DTileConstraint._layout_dims(
            bool(parse_dict.get('channels_first', 1)))

        input_buffer = ctxt.lookup(input_buffer_name)
        output_buffer = ctxt.lookup(output_buffer_name)

        # Keep batch, width and channels whole to preserve contiguous NHWC row copies.
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(input_buffer_name, batch_dim) == input_buffer.shape[batch_dim])
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(output_buffer_name, batch_dim) == output_buffer.shape[batch_dim])
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(input_buffer_name, width_dim) == input_buffer.shape[width_dim])
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(output_buffer_name, width_dim) == output_buffer.shape[width_dim])
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(input_buffer_name, channel_dim) == input_buffer.shape[channel_dim])
        tiler_model.add_constraint(
            tiler_model.get_tensor_dim_var(output_buffer_name, channel_dim) == output_buffer.shape[channel_dim])

        # A tile taller than pad_y always contains input data unless it is the remainder (tail) tile of its parent:
        # the first tile covers the pad_y top rows plus at least one data row, and a full-size tile that started in
        # the bottom padding would end beyond the output. A tail tile made only of bottom padding is handled in
        # _computeInputCube.
        output_height_var = tiler_model.get_tensor_dim_var(output_buffer_name, height_dim)
        tiler_model.add_constraint(output_height_var >= (parse_dict['pad_y'] + 1))

        return tiler_model

    @staticmethod
    def _compute_input_cube(output_cube: HyperRectangle, parse_dict: dict,
                            input_shape: tuple[int, ...]) -> tuple[HyperRectangle, int, int]:
        """Return the input cube of ``output_cube`` and its tile-local top and bottom padding.

        ``output_cube.offset`` must be in full-output coordinates, and the returned cube is in full-input
        coordinates. The input sizes come from ``input_shape`` (the full input tensor), not from ``parse_dict``:
        ``TilingVariableReplacementUpdate`` serializes again after ``dim_im_in_*`` have been replaced by per-tile
        reference names.

        The local padding is clamped so that ``local_pad_top + local_pad_bottom <= output_h_size``; the kernel copies
        ``output_h_size - local_pad_top - local_pad_bottom`` input rows.

        A tile that contains no input row (only the remainder tile of a parent can, and only in the bottom padding)
        gets ``local_pad_top + local_pad_bottom == output_h_size``, so the kernel copies nothing and only fills the pad
        value. The DMA still needs a non-empty transfer, so its input cube is one row clamped into
        ``[0, dim_im_in_x)`` (the last input row for bottom padding). That row is never read by the kernel and fits
        the input buffer, whose height variable has a lower bound of 1.
        """
        batch_dim, _, height_dim, _ = Pad2DTileConstraint._layout_dims(bool(parse_dict.get('channels_first', 1)))

        batch_offset, output_h_offset = output_cube.offset[batch_dim], output_cube.offset[height_dim]
        batch_size, output_h_size = output_cube.dims[batch_dim], output_cube.dims[height_dim]
        input_height_total = input_shape[height_dim]

        pad_top = parse_dict['pad_y']

        data_start = pad_top
        data_end = pad_top + input_height_total
        tile_end = output_h_offset + output_h_size

        local_pad_top = min(max(data_start - output_h_offset, 0), output_h_size)
        local_pad_bottom = min(max(tile_end - data_end, 0), output_h_size - local_pad_top)

        input_start = max(output_h_offset, data_start) - data_start
        input_end = min(tile_end, data_end) - data_start
        if input_end > input_start:
            input_height = input_end - input_start
        else:
            # Padding-only tile: load one in-bounds dummy row instead of the row past the end of the input.
            input_start = min(input_start, input_height_total - 1)
            input_height = 1

        # Batch and height follow the output tile; channels and width are always whole.
        in_offset = [0] * len(input_shape)
        in_offset[batch_dim], in_offset[height_dim] = batch_offset, input_start
        in_dims = list(input_shape)
        in_dims[batch_dim], in_dims[height_dim] = batch_size, input_height
        in_cube = HyperRectangle(tuple(in_offset), tuple(in_dims))

        return in_cube, local_pad_top, local_pad_bottom

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        """Serialize the output tiles of one parent tile.

        ``wrap_tiling_solution`` calls this once per parent output tile with that parent's children.
        ``cube.rectangle.offset`` is relative to the parent output tile, ``cube.absoluteOffset`` to the full output
        tensor. The padding only depends on where a tile lies in the full output, so the tile-local padding and the
        input rows are always computed from the absolute offset (:meth:`_computeInputCube`). The input cube is then
        expressed relative to the parent ``data_in`` buffer:

        * First tiling level (the parent buffer is the full input tensor): the global cube is used as is.
        * Nested tiling (e.g. L3 -> L2 -> L1): the parent buffer holds the global input cube of the parent output
          tile, produced by this method one level up. The child cube is shifted by that cube's offset; it lies
          inside it because the input rows of a sub-range of the parent are a sub-range of the parent's rows (a
          padding-only child of a padding-only parent maps onto the same clamped dummy row).
        * ``data_in`` is not transferred to ``target_mem_level`` (e.g. ``TilingVariableReplacement("L2")`` when L2 is
          the home level, where ``wrap_tiling_solution`` serializes the L1 tiles): the global cube is kept, as at the
          first level.
        """
        input_level_idx = cls.input_level_index(tiling_solution, target_mem_level, op_repr)
        full_input_shape = tuple(ctxt.lookup(op_repr['data_in']).shape)

        parent_input_offset = None
        if input_level_idx >= 2:
            first_cube = absolute_output_cubes[0]
            parent_offset = tuple(a - r for a, r in zip(first_cube.absolute_offset, first_cube.rectangle.offset))
            # The children partition the parent (computeTileHyperRectangles), so this is its extent.
            parent_dims = tuple(
                max(cube.rectangle.offset[axis] + cube.rectangle.dims[axis]
                    for cube in absolute_output_cubes)
                for axis in range(len(parent_offset)))
            parent_in_cube, _, _ = cls._compute_input_cube(HyperRectangle(parent_offset, parent_dims), op_repr,
                                                           full_input_shape)
            parent_input_offset, parent_input_dims = parent_in_cube.offset, parent_in_cube.dims

        addr_names = ['data_in', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements: dict[str, list[int]] = {
            "batch": [],
            "dim_im_in_x": [],
            "dim_im_in_y": [],
            "dim_im_in_ch": [],
            "dim_im_out_x": [],
            "dim_im_out_y": [],
            "dim_im_out_ch": [],
            "pad_y_top": [],
            "pad_y_bottom": [],
            "data_out_size": [],
        }

        replacement_types = {
            "batch": pointer_class(uint16_t),
            "dim_im_in_x": pointer_class(uint16_t),
            "dim_im_in_y": pointer_class(uint16_t),
            "dim_im_in_ch": pointer_class(uint16_t),
            "dim_im_out_x": pointer_class(uint16_t),
            "dim_im_out_y": pointer_class(uint16_t),
            "dim_im_out_ch": pointer_class(uint16_t),
            "pad_y_top": pointer_class(uint16_t),
            "pad_y_bottom": pointer_class(uint16_t),
            # Elements per output tile; can exceed 65535 (e.g. int8 tiles in a large L1).
            "data_out_size": pointer_class(uint32_t),
        }

        _, channel_dim, height_dim, width_dim = cls._layout_dims(bool(op_repr.get('channels_first', 1)))

        input_load_schedule = []
        output_load_schedule = []

        for absolute_cube in absolute_output_cubes:
            out_cube = absolute_cube.rectangle
            global_out_cube = HyperRectangle(tuple(absolute_cube.absolute_offset), tuple(out_cube.dims))
            in_cube, local_pad_top, local_pad_bottom = cls._compute_input_cube(global_out_cube, op_repr,
                                                                               full_input_shape)

            if parent_input_offset is not None:
                local_offset = tuple(o - p for o, p in zip(in_cube.offset, parent_input_offset))
                assert all(0 <= o and o + d <= p for o, d, p in zip(local_offset, in_cube.dims, parent_input_dims)), \
                    f"Pad2D input tile {in_cube} exceeds its parent input tile {parent_in_cube}"
                in_cube = HyperRectangle(local_offset, in_cube.dims)

            replacements["batch"].append(out_cube.dims[0])
            replacements["pad_y_top"].append(local_pad_top)
            replacements["pad_y_bottom"].append(local_pad_bottom)
            replacements["data_out_size"].append(int(np.prod(out_cube.dims)))

            # dim_im_*_x is the height axis and dim_im_*_y the width axis in both layouts.
            replacements["dim_im_in_ch"].append(in_cube.dims[channel_dim])
            replacements["dim_im_in_x"].append(in_cube.dims[height_dim])
            replacements["dim_im_in_y"].append(in_cube.dims[width_dim])
            replacements["dim_im_out_ch"].append(out_cube.dims[channel_dim])
            replacements["dim_im_out_x"].append(out_cube.dims[height_dim])
            replacements["dim_im_out_y"].append(out_cube.dims[width_dim])

            input_load_schedule.append({"data_in": in_cube})
            output_load_schedule.append({"data_out": out_cube})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
