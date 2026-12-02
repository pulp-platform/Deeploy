# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle


def requant_add_geometrical_constraint(tiler_model: TilerModel, op_repr: OperatorRepresentation,
                                       ctxt: NetworkContext) -> TilerModel:
    output_buffer_name = op_repr['data_out']
    mul_buffer_name = op_repr['mul']
    add_buffer_name = op_repr['add']

    # Add I/O dimensions to the model as variables
    for buffer_name in [mul_buffer_name, add_buffer_name]:
        tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

    output_channel_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 3)

    add_buffer = ctxt.lookup(add_buffer_name)
    add_channel_var = tiler_model.get_tensor_dim_var(tensor_name = add_buffer_name, dim_idx = len(add_buffer.shape) - 1)
    mul_buffer = ctxt.lookup(mul_buffer_name)
    mul_channel_var = tiler_model.get_tensor_dim_var(tensor_name = mul_buffer_name, dim_idx = len(mul_buffer.shape) - 1)

    tiler_model.add_constraint(output_channel_var == add_channel_var)
    tiler_model.add_constraint(output_channel_var == mul_channel_var)

    return tiler_model


def requant_load_schedule(
    absolute_output_cubes: list[AbsoluteHyperRectangle],
    ctxt: NetworkContext,
    op_repr: OperatorRepresentation,
) -> list[dict[str, HyperRectangle]]:
    output_cubes = [cube.rectangle for cube in absolute_output_cubes]

    shape_mul = ctxt.lookup(op_repr["mul"]).shape
    shape_add = ctxt.lookup(op_repr["add"]).shape

    schedule = []
    for cube in output_cubes:
        (_, _, _, c_offset) = cube.offset
        (_, _, _, c_size) = cube.dims
        mul_cube = HyperRectangle((0,) * (len(shape_mul) - 1) + (c_offset,), (1,) * (len(shape_mul) - 1) + (c_size,))
        add_cube = HyperRectangle((0,) * (len(shape_add) - 1) + (c_offset,), (1,) * (len(shape_add) - 1) + (c_size,))
        schedule.append({"mul": mul_cube, "add": add_cube})

    return schedule
