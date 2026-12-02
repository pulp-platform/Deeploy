# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, TilingSchedule, VariableReplacementScheme


class ReduceSumTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        input_buffer = ctxt.lookup(input_buffer_name)
        output_buffer = ctxt.lookup(output_buffer_name)

        input_shape_len = len(input_buffer.shape)
        output_shape_len = len(output_buffer.shape)

        # Add I/O dimensions to the model as variables
        for buffer_name in [input_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        # For ReduceSum, we need to handle dimension reduction
        # If keepdims=True, all dimensions should match (reduced dims become 1)
        # If keepdims=False, reduced dimensions are removed from output

        keepdims = parse_dict.get('keepdims', True)  # Default to True if not specified

        if keepdims:
            # keepdims=True: output has same number of dimensions as input
            if input_shape_len == output_shape_len:
                for idx in range(input_shape_len):
                    output_dim = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = idx)
                    input_dim = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = idx)

                    # For reduced dimensions, output should be 1
                    if 'axis' in parse_dict:
                        axis = parse_dict['axis']
                        if isinstance(axis, int):
                            axis = [axis]

                        # Handle negative axis indexing
                        normalized_axis = []
                        for ax in axis:
                            if ax < 0:
                                ax = input_shape_len + ax
                            normalized_axis.append(ax)

                        if idx in normalized_axis:
                            # This dimension is reduced, output should be 1
                            tiler_model.add_constraint(output_dim == 1)
                        else:
                            # This dimension is preserved
                            tiler_model.add_constraint(output_dim == input_dim)
                    else:
                        # No axis specified, all dimensions are reduced to 1
                        tiler_model.add_constraint(output_dim == 1)
            else:
                raise ValueError("With keepdims=True, input and output should have same number of dimensions")

        else:
            # keepdims=False: reduced dimensions are removed from output
            if 'axis' in parse_dict:
                axis = parse_dict['axis']
                if isinstance(axis, int):
                    axis = [axis]

                # Handle negative axis indexing
                normalized_axis = []
                for ax in axis:
                    if ax < 0:
                        ax = input_shape_len + ax
                    normalized_axis.append(ax)
                normalized_axis = sorted(normalized_axis)

                # Expected output shape length
                expected_output_len = input_shape_len - len(normalized_axis)

                if output_shape_len != expected_output_len:
                    raise ValueError(f"With keepdims=False and axis={axis}, expected output to have "
                                     f"{expected_output_len} dimensions, but got {output_shape_len}")

                # Map input dimensions to output dimensions (skipping reduced ones)
                output_idx = 0
                for input_idx in range(input_shape_len):
                    if input_idx not in normalized_axis:
                        # This dimension is preserved
                        output_dim = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name,
                                                                    dim_idx = output_idx)
                        input_dim = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = input_idx)
                        tiler_model.add_constraint(output_dim == input_dim)
                        output_idx += 1

            else:
                # No axis specified - global reduction, output should be scalar
                # In many frameworks, scalar outputs are represented as 1D tensors with size 1
                # or as 0D tensors (empty shape)
                if output_shape_len == 0:
                    # True scalar (0D tensor) - nothing to constrain
                    pass
                elif output_shape_len == 1:
                    # 1D tensor with size 1 representing scalar
                    output_dim = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
                    tiler_model.add_constraint(output_dim == 1)
                else:
                    # Allow other representations but warn about potential issues
                    # Some frameworks might represent scalars differently
                    # For now, just ensure all output dimensions are 1
                    for idx in range(output_shape_len):
                        output_dim = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = idx)
                        tiler_model.add_constraint(output_dim == 1)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        # No constraints - let the tiler handle dimensions normally
        # We'll handle the actual ReduceSum logic in serializeTilingSolution
        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer_name = parse_dict['data_in']
        input_buffer = ctxt.lookup(input_buffer_name)

        symbolic_parse_dict = parse_dict.copy()

        # Since we force all dimensions to be full size, we can use the actual shape
        # This ensures the template gets the correct dimensions for the single cube
        symbolic_parse_dict['data_in_shape'] = list(input_buffer.shape)

        # Add axes information (normalized)
        if 'axis' in parse_dict:
            axis = parse_dict['axis']
            if isinstance(axis, int):
                axes = [axis]
            else:
                axes = list(axis)

            # Handle negative axis indexing
            normalized_axes = []
            for ax in axes:
                if ax < 0:
                    ax = len(input_buffer.shape) + ax
                normalized_axes.append(ax)

            symbolic_parse_dict['axes'] = normalized_axes
        else:
            # Global reduction - all axes
            symbolic_parse_dict['axes'] = list(range(len(input_buffer.shape)))

        # Add keepdims information
        symbolic_parse_dict['keepdims'] = parse_dict.get('keepdims', True)

        return symbolic_parse_dict

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        # Get original tensor shapes from context
        input_buffer_name = op_repr['data_in']
        output_buffer_name = op_repr['data_out']
        input_buffer = ctxt.lookup(input_buffer_name)
        output_buffer = ctxt.lookup(output_buffer_name)

        # Use original dimensions for ReduceSum computation
        original_input_shape = list(input_buffer.shape)
        original_output_shape = list(output_buffer.shape)

        addr_names = ['data_in', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"data_in_shape": [], "axes": [], "keepdims": [], "reduceLength": []}
        replacement_types = {
            "data_in_shape": pointer_class(uint32_t),
            "axes": pointer_class(uint32_t),
            "keepdims": pointer_class(uint32_t),
            "reduceLength": pointer_class(uint32_t)
        }

        # Get axis and keepdims information from operator representation
        # Note: the key might be 'axes' (plural) instead of 'axis' (singular)
        axis = op_repr.get('axis', op_repr.get('axes', None))
        keepdims = op_repr.get('keepdims', True)

        # Calculate axes (normalize negative indices)
        if axis is not None:
            if isinstance(axis, int):
                axes = [axis]
            else:
                axes = list(axis)

            # Handle negative axis indexing
            normalized_axes = []
            for ax in axes:
                if ax < 0:
                    ax = len(original_input_shape) + ax
                normalized_axes.append(ax)
            axes = normalized_axes
        else:
            # Global reduction - all axes
            axes = list(range(len(original_input_shape)))

        # Calculate reduceLength (product of dimensions being reduced)
        reduce_length = 1
        for ax in axes:
            reduce_length *= original_input_shape[ax]

        # For ReduceSum, we always use the original tensor dimensions
        # regardless of how the tiler decides to split them
        replacements['data_in_shape'].append(tuple(original_input_shape))
        replacements['axes'].append(tuple(axes))
        replacements['keepdims'].append(1 if keepdims else 0)
        replacements['reduceLength'].append(reduce_length)

        # Create scheduling based on original dimensions
        input_load_schedule = []
        output_load_schedule = []

        # Create HyperRectangles with original dimensions
        from Deeploy.TilingExtension.TilingCodegen import HyperRectangle

        input_cube = HyperRectangle(dims = original_input_shape, offset = [0] * len(original_input_shape))

        output_cube = HyperRectangle(dims = original_output_shape, offset = [0] * len(original_output_shape))

        input_load_schedule.append({"data_in": input_cube})
        output_load_schedule.append({"data_out": output_cube})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
