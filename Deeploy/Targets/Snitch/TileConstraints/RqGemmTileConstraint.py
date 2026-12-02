# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint32_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import PerformanceHint, TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class RqGemmTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # Get to-be-tiled tensor's buffers
        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_b = ctxt.lookup(name = parse_dict['B'])
        buffer_y = ctxt.lookup(name = parse_dict['data_out'])

        # Add I/O dimensions to the model as variables
        for buffer_name in [buffer_a.name, buffer_b.name, buffer_y.name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        dim_count_a = len(buffer_a.shape)
        if parse_dict['transA'] == 0:
            height_idx_a, width_idx_a = dim_count_a - 2, dim_count_a - 1
        else:
            height_idx_a, width_idx_a = dim_count_a - 1, dim_count_a - 2
        a_height_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name, dim_idx = height_idx_a)
        a_width_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name, dim_idx = width_idx_a)

        dim_count_b = len(buffer_b.shape)
        if parse_dict['transB'] == 0:
            height_idx_b, width_idx_b = dim_count_b - 2, dim_count_b - 1
        else:
            height_idx_b, width_idx_b = dim_count_b - 1, dim_count_b - 2
        b_height_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name, dim_idx = height_idx_b)
        b_width_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name, dim_idx = width_idx_b)

        dim_count_y = len(buffer_y.shape)
        height_idx_y, width_idx_y = dim_count_y - 2, dim_count_y - 1
        y_height_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_y.name, dim_idx = height_idx_y)
        y_width_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_y.name, dim_idx = width_idx_y)

        tiler_model.add_constraint(y_height_dim_var == a_height_dim_var)
        tiler_model.add_constraint(y_width_dim_var == b_width_dim_var)
        tiler_model.add_constraint(a_width_dim_var == b_height_dim_var)

        if 'C' in parse_dict:
            buffer_c = ctxt.lookup(name = parse_dict['C'])

            tiler_model.add_tensor_dim_to_model(ctxt, buffer_c.name)

            dim_count_c = len(buffer_c.shape)
            height_idx_c, width_idx_c = dim_count_c - 2, dim_count_c - 1
            c_height_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_c.name, dim_idx = height_idx_c)
            c_width_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_c.name, dim_idx = width_idx_c)

            tiler_model.add_constraint(c_height_dim_var == y_height_dim_var)
            tiler_model.add_constraint(c_width_dim_var == y_width_dim_var)

        buffer_mul = ctxt.lookup(name = parse_dict['mul'])
        buffer_add = ctxt.lookup(name = parse_dict['add'])

        # Add I/O dimensions to the model as variables
        for buffer_name in [buffer_mul.name, buffer_add.name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        mul_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_mul.name, dim_idx = 0)
        add_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_add.name, dim_idx = 0)

        tiler_model.add_constraint(mul_dim_var == y_height_dim_var)
        tiler_model.add_constraint(mul_dim_var == add_dim_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_y = ctxt.lookup(name = parse_dict['data_out'])

        dim_count_a = len(buffer_a.shape)
        if parse_dict['transA'] == 0:
            height_idx_a, width_idx_a = dim_count_a - 2, dim_count_a - 1
        else:
            height_idx_a, width_idx_a = dim_count_a - 1, dim_count_a - 2
        a_height_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name, dim_idx = height_idx_a)
        a_width_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name, dim_idx = width_idx_a)

        dim_count_y = len(buffer_y.shape)
        height_idx_y, width_idx_y = dim_count_y - 2, dim_count_y - 1
        y_height_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_y.name, dim_idx = height_idx_y)
        y_width_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_y.name, dim_idx = width_idx_y)

        # Full inner dimension
        tiler_model.add_constraint(a_width_dim_var == a_width_dim_var.Max())

        # We parallelize over the output height dimension so try to keep it divisible by the number of cores (8)
        if parse_dict["M"] > 8:
            tiler_model.add_tile_size_divisible_constraint(parse_dict,
                                                           "M",
                                                           y_height_dim_var,
                                                           8,
                                                           strategy = PerformanceHint(priority = 1))

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['A', 'B', 'C', 'mul', 'add', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        n_offset = 0
        n_size = op_repr["N"]

        replacements = {
            "M": [],
            "O": [],
            "batch": [],
        }

        replacement_types = {
            "M": pointer_class(uint32_t),
            "O": pointer_class(uint32_t),
            "batch": pointer_class(uint32_t),
        }

        input_load_schedule = []
        output_load_schedule = []

        for y_cube in output_cubes:
            assert len(y_cube.offset) >= 2 or len(
                y_cube.offset) <= 3, f"Unsupported YCube dimensionality: {len(y_cube.offset)}"

            m_offset, o_offset = y_cube.offset[-2:]
            m_size, o_size = y_cube.dims[-2:]

            replacements["M"].append(m_size)
            replacements["O"].append(o_size)

            if len(y_cube.offset) == 3:
                batch_offset = y_cube.offset[0]
                batch_size = y_cube.dims[0]
            else:
                batch_offset = 0
                batch_size = 1

            replacements["batch"].append(batch_size)

            if op_repr['transA'] == 0:
                a_cube = HyperRectangle((batch_offset, m_offset, n_offset), (batch_size, m_size, n_size))
            else:
                a_cube = HyperRectangle((batch_offset, n_offset, m_offset), (batch_size, n_size, m_size))

            if op_repr['transB'] == 0:
                b_cube = HyperRectangle((batch_offset, n_offset, o_offset), (batch_size, n_size, o_size))
            else:
                b_cube = HyperRectangle((batch_offset, o_offset, n_offset), (batch_size, o_size, n_size))

            mul_cube = HyperRectangle((m_offset,), (m_size,))
            add_cube = HyperRectangle((m_offset,), (m_size,))

            input_load_schedule.append({"A": a_cube, "B": b_cube, "C": y_cube, "mul": mul_cube, "add": add_cube})
            output_load_schedule.append({"data_out": y_cube})

        schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule, output_load_schedule)

        return VariableReplacementScheme(replacements, replacement_types), schedule
