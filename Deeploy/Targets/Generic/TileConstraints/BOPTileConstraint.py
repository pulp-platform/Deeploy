# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class BOPTileConstraint(TileConstraint):
    """Tile constraint class for binary operators, i.e. operators that have exactly 2 inputs and 1 output.

    When the second input is a scalar (total size 1), it is kept full-size and only
    the first input and the output are tiled together. This supports ONNX
    broadcasting in operators that have a corresponding scalar kernel.

    Warning:
        Broadcasting support is partial -- only the case of a fully-scalar
        second input (np.prod(input2.shape) == 1) is handled. Other ONNX
        broadcasting patterns -- input1 scalar, partial broadcasting such
        as (N, 1) + (1, M), single-dim broadcasting such as (N, M, K) +
        (N, 1, K), or rank-mismatched shapes such as (N, M) + (M,) --
        fall through to the non-scalar branch, where the dim-equality
        constraints will fail to satisfy. Operators that need full ONNX
        broadcasting must use a different tile constraint.
    """

    data_in1_name = 'data_in_1'  #: str: Name of the first input tensor as defined by the operator's parser
    data_in2_name = 'data_in_2'  #: str: Name of the second input tensor as defined by the operator's parser
    data_out_name = 'data_out'  #: str: Name of the output tensor as defined by the operator's parser

    @classmethod
    def add_geometrical_constraint(cls, tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        input_buffer1_name = parse_dict[cls.data_in1_name]
        input_buffer2_name = parse_dict[cls.data_in2_name]
        output_buffer_name = parse_dict[cls.data_out_name]

        for buffer_name in [input_buffer1_name, input_buffer2_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        input1_shape = ctxt.lookup(input_buffer1_name).shape
        input2_shape = list(ctxt.lookup(input_buffer2_name).shape)
        input2_is_scalar = (np.prod(input2_shape) == 1)

        if input2_is_scalar:
            # Scalar broadcasting: tile input1 and output together; input2 stays full-size.
            for dim in range(len(input1_shape)):
                input_dim1_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer1_name, dim_idx = dim)
                output_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = dim)
                tiler_model.add_constraint(input_dim1_var == output_dim_var)
            for dim in range(len(input2_shape)):
                input_dim2_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer2_name, dim_idx = dim)
                tiler_model.add_constraint(input_dim2_var == input2_shape[dim])
        else:
            # Element-wise: all three tensors tiled identically.
            for dim in range(len(input1_shape)):
                input_dim1_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer1_name, dim_idx = dim)
                input_dim2_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer2_name, dim_idx = dim)
                output_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = dim)

                tiler_model.add_constraint(input_dim1_var == input_dim2_var)
                tiler_model.add_constraint(input_dim1_var == output_dim_var)

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = [cls.data_in1_name, cls.data_in2_name, cls.data_out_name]
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"size": []}

        replacement_types = {"size": pointer_class(uint16_t)}

        for cube in output_cubes:
            new_size = np.prod(cube.dims)
            replacements["size"].append(new_size)

        input2_shape = list(ctxt.lookup(op_repr[cls.data_in2_name]).shape)
        input2_is_scalar = (np.prod(input2_shape) == 1)

        input_load_schedule = []
        output_load_schedule = []

        for cube in output_cubes:
            if input2_is_scalar:
                in2_cube = HyperRectangle(tuple([0] * len(input2_shape)), tuple(input2_shape))
                input_load_schedule.append({cls.data_in1_name: cube, cls.data_in2_name: in2_cube})
            else:
                input_load_schedule.append({cls.data_in1_name: cube, cls.data_in2_name: cube})

        for out in output_cubes:
            output_load_schedule.append({cls.data_out_name: out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
