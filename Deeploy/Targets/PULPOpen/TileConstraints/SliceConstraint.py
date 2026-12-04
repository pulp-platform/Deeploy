# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class SliceTileConstraint(TileConstraint):

    @staticmethod
    def _resolve_immediate(value, ctxt: NetworkContext):
        if isinstance(value, str):
            return np.asarray(ctxt.lookup(value).values).astype(np.int64).reshape(-1)
        return np.asarray(value).astype(np.int64).reshape(-1)

    @classmethod
    def normalized_parameters(cls, parse_dict: dict, ctxt: NetworkContext):
        """Resolve constant names and normalize ONNX indices against the full input shape."""
        shape = parse_dict['data_in_shape']
        axes, starts, ends, steps = [
            cls._resolve_immediate(parse_dict[key], ctxt) for key in ('axes', 'starts', 'ends', 'steps')
        ]
        if not (len(axes) == len(starts) == len(ends) == len(steps)):
            raise ValueError("Slice parameter lengths must match")
        normalized_starts = [0] * len(shape)
        normalized_steps = [1] * len(shape)
        seen = set()
        for axis, start, end, step in zip(axes, starts, ends, steps):
            axis = int(axis)
            if axis < 0:
                axis += len(shape)
            if axis < 0 or axis >= len(shape) or axis in seen or step == 0:
                raise ValueError("Invalid Slice axis or step")
            seen.add(axis)
            start, end, step = slice(int(start), int(end), int(step)).indices(shape[axis])
            if not range(start, end, step):
                raise ValueError("PULP Slice does not support empty outputs")
            normalized_starts[axis] = start
            normalized_steps[axis] = step
        return normalized_starts, normalized_steps

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # ===== GET NECESSARY INFORMATION =====
        #   Get I/O buffer names
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        #   Get I/O shapes
        input_shape = parse_dict['data_in_shape']

        #   Get other necessary information
        _, slice_steps = SliceTileConstraint.normalized_parameters(parse_dict, ctxt)

        # ===== ADD I/O DIMENSIONS TO THE MODEL AS VARIABLES =====
        for buffer_name in [input_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # ===== ADD CONSTRAINTS =====
        #   Add constraints for the I/O dimensions
        for idx in range(len(input_shape)):
            # Get current dimension variables
            input_dimension_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = idx)
            output_dimension_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = idx)

            step = abs(slice_steps[idx])
            tiler_model.add_constraint(input_dimension_var == ((output_dimension_var - 1) * step + 1))

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:
        symbolic_parse_dict = parse_dict.copy()

        return symbolic_parse_dict

    @staticmethod
    def compute_input_cube_from_output_cube(output_cube: HyperRectangle, parse_dict: dict) -> HyperRectangle:
        """Return the input bounding box of ``output_cube`` in **full-tensor** coordinates.

        ``output_cube.offset`` must be expressed in full output coordinates. For every axis the selected
        input elements are ``first, first + step, ..., last`` with ``first = start + offset * step`` and
        ``last = first + (size - 1) * step``; the box spans ``min(first, last)`` and ``|last - first| + 1``.
        """
        starts, steps = parse_dict['slice_starts'], parse_dict['slice_steps']
        offsets, dims = [], []
        for offset, size, start, step in zip(output_cube.offset, output_cube.dims, starts, steps):
            first = start + offset * step
            last = first + (size - 1) * step
            offsets.append(min(first, last))
            dims.append(abs(last - first) + 1)
        return HyperRectangle(tuple(offsets), tuple(dims))

    @staticmethod
    def compute_local_input_cube_from_output_cube(output_cube: HyperRectangle, parent_output_dims: tuple[int, ...],
                                                  parse_dict: dict) -> HyperRectangle:
        """Return the input bounding box of ``output_cube`` relative to its parent **input tile**.

        ``output_cube.offset`` is relative to a parent output tile of extent ``parent_output_dims``, and the
        parent input buffer holds exactly the bounding box of that parent output tile (it was produced by
        :meth:`compute_input_cube_from_output_cube` or by this method one level up). The slice start is therefore
        already contained in the parent buffer and must not be applied again:

        * ``step > 0``: the parent box starts at the parent's first selected element, so the local offset is
          ``off * step``.
        * ``step < 0``: the parent box starts at the parent's *last* selected element, so the local offset is
          measured from the end of the parent output tile: ``(P - off - size) * |step|``.

        The extent is ``(size - 1) * |step| + 1`` in both cases.
        """
        steps = parse_dict['slice_steps']
        offsets, dims = [], []
        for offset, size, parent_size, step in zip(output_cube.offset, output_cube.dims, parent_output_dims, steps):
            assert 0 <= offset and offset + size <= parent_size, "Output tile exceeds its parent tile"
            if step > 0:
                offsets.append(offset * step)
            else:
                offsets.append((parent_size - offset - size) * -step)
            dims.append((size - 1) * abs(step) + 1)
        return HyperRectangle(tuple(offsets), tuple(dims))

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        """Serialize the output tiles of one parent tile.

        ``wrap_tiling_solution`` calls this once per parent output tile, with that parent's children in
        ``absolute_output_cubes``. ``cube.rectangle.offset`` is relative to the parent output tile and
        ``cube.absoluteOffset`` is relative to the full output tensor. Two cases:

        * The parent ``data_in`` buffer is the full input tensor (first tiling level): the input cube is the
          global bounding box computed from the absolute output offset, which includes the slice start.
        * The parent ``data_in`` buffer is itself a tile (nested tiling, e.g. L3 -> L2 -> L1): it is the
          bounding box of the parent output tile, so the input cube is computed relative to it and the start
          is not added again. The parent output extent per axis is ``max(offset + dims)`` over the children,
          since they partition the parent (``compute_tile_hyper_rectangles``), including partial edge tiles.

        In both cases ``slice_start_k`` is local to the transferred input tile: ``0`` for ``step > 0`` (the
        box starts at the first selected element) and ``dims - 1`` for ``step < 0`` (it ends there). If the
        input is not transferred at all (resident at the target level), the kernel indexes the full tensor, so
        the full input shape and the global first index are used instead.
        """
        starts, steps = cls.normalized_parameters(op_repr, ctxt)
        # Keep the original representation intact: other passes still need its buffer names.
        immediate_parameters = {'slice_starts': starts, 'slice_steps': steps}
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        ['data_in', 'data_out'])

        input_level_idx = cls.input_level_index(tiling_solution, target_mem_level, op_repr)
        input_resident = input_level_idx <= 0
        global_input = input_level_idx <= 1
        full_input_shape = tuple(op_repr['data_in_shape'])
        parent_output_dims = tuple(
            max(cube.rectangle.offset[axis] + cube.rectangle.dims[axis]
                for cube in absolute_output_cubes)
            for axis in range(len(starts)))

        replacements = {
            f'{name}_{axis}': [] for axis in range(len(starts))
            for name in ('slice_in_dim', 'slice_out_dim', 'slice_start')
        }
        replacement_types = {key: pointer_class(uint32_t) for key in replacements}
        input_load_schedule, output_load_schedule = [], []
        for absolute_cube in absolute_output_cubes:
            out_cube = absolute_cube.rectangle
            if global_input:
                global_out_cube = HyperRectangle(tuple(absolute_cube.absolute_offset), tuple(out_cube.dims))
                in_cube = cls.compute_input_cube_from_output_cube(global_out_cube, immediate_parameters)
            else:
                in_cube = cls.compute_local_input_cube_from_output_cube(out_cube, parent_output_dims,
                                                                        immediate_parameters)
            for axis, step in enumerate(steps):
                replacements[f'slice_out_dim_{axis}'].append(out_cube.dims[axis])
                if input_resident:
                    # No transfer: the kernel reads the full tensor, so use global coordinates.
                    replacements[f'slice_in_dim_{axis}'].append(full_input_shape[axis])
                    replacements[f'slice_start_{axis}'].append(starts[axis] +
                                                               absolute_cube.absolute_offset[axis] * step)
                else:
                    # The DMA already applied the tile offset. Reverse slices start at the last element of
                    # the local bounding box.
                    replacements[f'slice_in_dim_{axis}'].append(in_cube.dims[axis])
                    replacements[f'slice_start_{axis}'].append(0 if step > 0 else in_cube.dims[axis] - 1)
            input_load_schedule.append({'data_in': in_cube})
            output_load_schedule.append({'data_out': out_cube})
        return (VariableReplacementScheme(replacements, replacement_types),
                TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule, output_load_schedule))
