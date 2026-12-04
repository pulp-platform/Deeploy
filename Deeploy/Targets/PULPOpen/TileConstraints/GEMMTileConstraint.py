# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint8_t, uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class GEMMTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # Get to-be-tiled tensor's buffers
        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_b = ctxt.lookup(name = parse_dict['B'])
        buffer_c = ctxt.lookup(name = parse_dict['C'])  # Add from RequantShift
        mul_buffer = ctxt.lookup(name = parse_dict['mul'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        # Add I/O dimensions to the model as variables
        for buffer_name in [buffer_a.name, buffer_b.name, buffer_c.name, mul_buffer.name, output_buffer.name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        dim_offset_a = len(buffer_a.shape) - 2
        dim_offset_b = len(buffer_b.shape) - 2
        dim_offset_out = len(output_buffer.shape) - 2

        a_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                         dim_idx = dim_offset_a + parse_dict['transA'])
        a_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                          dim_idx = dim_offset_a + 1 - parse_dict['transA'])
        b_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                         dim_idx = dim_offset_b + parse_dict['transB'])
        b_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                          dim_idx = dim_offset_b + 1 - parse_dict['transB'])
        output_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                              dim_idx = dim_offset_out)
        output_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                               dim_idx = dim_offset_out + 1)

        # Map output dims to inputs dims
        tiler_model.add_constraint(output_first_dim_var == a_first_dim_var)
        tiler_model.add_constraint(output_second_dim_var == b_second_dim_var)

        # Add GEMM Geometrical constraints
        tiler_model.add_constraint(a_second_dim_var == b_first_dim_var)

        mul_dim_var = tiler_model.get_tensor_dim_var(tensor_name = mul_buffer.name, dim_idx = 0)
        add_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_c.name, dim_idx = 0)

        tiler_model.add_constraint(output_second_dim_var == mul_dim_var)
        tiler_model.add_constraint(output_second_dim_var == add_dim_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_b = ctxt.lookup(name = parse_dict['B'])

        dim_offset_a = len(buffer_a.shape) - 2
        dim_offset_b = len(buffer_b.shape) - 2

        a_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                         dim_idx = dim_offset_a + parse_dict['transA'])

        a_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                          dim_idx = dim_offset_a + 1 - parse_dict['transA'])
        b_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                         dim_idx = dim_offset_b + parse_dict['transB'])
        b_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                          dim_idx = dim_offset_b + 1 - parse_dict['transB'])

        # VIC: We don't want to deal with intermediate results between kernel calls
        tiler_model.add_constraint(a_second_dim_var == parse_dict['N'])
        tiler_model.add_constraint(b_first_dim_var == parse_dict['N'])

        if (parse_dict["O"] >= 16):
            #modulus = tilerModel.addMinTileSizeConstraint(parseDict, 'O', BSecondDimVar, 8, prefix = "8_")
            modulus = tiler_model.add_tile_size_divisible_constraint(parse_dict,
                                                                     'O',
                                                                     b_second_dim_var,
                                                                     16,
                                                                     prefix = "16_")

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['A', 'B', 'mul', 'C', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)
        trans_a = op_repr['transA']
        trans_b = op_repr['transB']

        buff_a = ctxt.lookup(op_repr['A'])
        buff_b = ctxt.lookup(op_repr['B'])

        n_size = buff_a.shape[-1]
        n_offset = 0

        input_a_cubes = []
        input_b_cubes = []
        input_mul_cubes = []
        input_add_cubes = []

        replacements = {"M": [], "O": [], "batch": []}

        # Every output is constructed by a pair of inputs. Reconstruct this pair.
        for cube in output_cubes:
            m_offset, o_offset = cube.offset[-2:]
            m_size, o_size = cube.dims[-2:]

            if len(cube.offset) > 2:
                batch_size = math.prod(cube.dims[:-2])

                if len(cube.offset) > 3:
                    assert all(off == 0 for off in cube.offset[:-3]), (
                        f"Unsupported tiling across leading batch dims: offsets={cube.offset}. "
                        "Only the last batch dim (besides M/O) may be tiled.")
            else:
                batch_size = 1

            replacements["M"].append(m_size)
            replacements["O"].append(o_size)
            replacements["batch"].append(batch_size)

            if trans_a == 0:
                a_matrix_offsets = (m_offset, n_offset)
                a_matrix_shape = (m_size, n_size)
            else:
                a_matrix_offsets = (n_offset, m_offset)
                a_matrix_shape = (n_size, m_size)

            if len(buff_a.shape) > 2:
                batch_dim_count = len(buff_a.shape) - 2
                a_matrix_offsets = tuple(cube.offset[:-2][-batch_dim_count:]) + a_matrix_offsets
                a_matrix_shape = tuple(cube.dims[:-2][-batch_dim_count:]) + a_matrix_shape

            a_cube = HyperRectangle(a_matrix_offsets, a_matrix_shape)
            input_a_cubes.append(a_cube)

            if trans_b == 0:
                b_matrix_offsets = (n_offset, o_offset)
                b_matrix_shape = (n_size, o_size)
            else:
                b_matrix_offsets = (o_offset, n_offset)
                b_matrix_shape = (o_size, n_size)

            if len(buff_b.shape) > 2:
                batch_dim_count = len(buff_b.shape) - 2
                b_matrix_offsets = tuple(cube.offset[:-2][-batch_dim_count:]) + b_matrix_offsets
                b_matrix_shape = tuple(cube.dims[:-2][-batch_dim_count:]) + b_matrix_shape

            b_cube = HyperRectangle(b_matrix_offsets, b_matrix_shape)
            input_b_cubes.append(b_cube)

            requant_cube = HyperRectangle((o_offset,), (o_size,))
            input_mul_cubes.append(requant_cube)
            input_add_cubes.append(requant_cube)

        input_load_schedule = []
        output_load_schedule = []

        replacements["N"] = [n_size] * len(output_cubes)

        replacement_types = {
            "M": pointer_class(uint16_t),
            "N": pointer_class(uint16_t),
            "O": pointer_class(uint16_t),
            "batch": pointer_class(uint8_t)
        }

        for a, b, c, mul in zip(input_a_cubes, input_b_cubes, input_add_cubes, input_mul_cubes):
            input_load_schedule.append({"A": a, "B": b, "C": c, "mul": mul})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule, output_load_schedule)

        return VariableReplacementScheme(replacements, replacement_types), schedule


class FloatGEMMTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        # Get to-be-tiled tensor's buffers
        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_b = ctxt.lookup(name = parse_dict['B'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        # Add I/O dimensions to the model as variables
        has_bias = 'C' in parse_dict and parse_dict['C'] is not None
        buffer_c = None
        if has_bias:
            buffer_c = ctxt.lookup(name = parse_dict['C'])

        buffer_names = [buffer_a.name, buffer_b.name, output_buffer.name]
        if has_bias:
            buffer_names.append(buffer_c.name)

        for buffer_name in buffer_names:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        dim_offset_a = len(buffer_a.shape) - 2
        dim_offset_b = len(buffer_b.shape) - 2
        dim_offset_out = len(output_buffer.shape) - 2

        a_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                         dim_idx = dim_offset_a + parse_dict['transA'])
        a_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                          dim_idx = dim_offset_a + 1 - parse_dict['transA'])
        b_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                         dim_idx = dim_offset_b + parse_dict['transB'])
        b_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                          dim_idx = dim_offset_b + 1 - parse_dict['transB'])
        output_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                              dim_idx = dim_offset_out)
        output_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                               dim_idx = dim_offset_out + 1)

        # Map output dims to inputs dims
        tiler_model.add_constraint(output_first_dim_var == a_first_dim_var)
        tiler_model.add_constraint(output_second_dim_var == b_second_dim_var)

        # Add GEMM Geometrical constraints
        tiler_model.add_constraint(a_second_dim_var == b_first_dim_var)

        # Add bias constraints only if bias is present
        if has_bias:
            dim_offset_c = len(buffer_c.shape) - 2
            add_dim_var_1 = tiler_model.get_tensor_dim_var(tensor_name = buffer_c.name, dim_idx = dim_offset_c)
            add_dim_var_2 = tiler_model.get_tensor_dim_var(tensor_name = buffer_c.name, dim_idx = dim_offset_c + 1)
            tiler_model.add_constraint(output_first_dim_var == add_dim_var_1)
            tiler_model.add_constraint(output_second_dim_var == add_dim_var_2)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_b = ctxt.lookup(name = parse_dict['B'])

        dim_offset_a = len(buffer_a.shape) - 2
        dim_offset_b = len(buffer_b.shape) - 2

        a_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                         dim_idx = dim_offset_a + parse_dict['transA'])

        a_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                          dim_idx = dim_offset_a + 1 - parse_dict['transA'])
        b_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                         dim_idx = dim_offset_b + parse_dict['transB'])
        b_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                          dim_idx = dim_offset_b + 1 - parse_dict['transB'])

        # VIC: We don't want to deal with intermediate results between kernel calls
        tiler_model.add_constraint(a_second_dim_var == parse_dict['N'])
        tiler_model.add_constraint(b_first_dim_var == parse_dict['N'])

        if (parse_dict["O"] >= 16):
            # modulus = tilerModel.addMinTileSizeConstraint(parseDict, 'O', BSecondDimVar, 8, prefix="8_")
            modulus = tiler_model.add_tile_size_divisible_constraint(parse_dict,
                                                                     'O',
                                                                     b_second_dim_var,
                                                                     16,
                                                                     prefix = "16_")

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        output_cubes = [
            HyperRectangle(tuple(cube.rectangle.offset), tuple(cube.rectangle.dims)) for cube in absolute_output_cubes
        ]

        has_bias = 'C' in op_repr and op_repr['C'] is not None

        addr_names = ['A', 'B', 'data_out']
        if has_bias:
            addr_names.insert(2, 'C')

        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        trans_a = op_repr['transA']
        trans_b = op_repr['transB']

        var_a = op_repr['A']

        if trans_a == 0:
            n_size = ctxt.lookup(var_a).shape[-1]
        else:
            n_size = ctxt.lookup(var_a).shape[-2]

        n_offset = 0

        input_a_cubes = []
        input_b_cubes = []
        input_add_cubes = []

        replacements = {"M": [], "O": [], "batch": []}

        for cube in output_cubes:

            b_size = 1
            b_offset = 0
            batch_size = 1
            batch_offset = 0

            if len(cube.offset) == 2:
                (m_offset, o_offset) = cube.offset
                (m_size, o_size) = cube.dims
            elif len(cube.offset) == 3:
                (batch_offset, m_offset, o_offset) = cube.offset
                (batch_size, m_size, o_size) = cube.dims
            else:
                (batch_offset, b_offset, m_offset, o_offset) = cube.offset
                (batch_size, b_size, m_size, o_size) = cube.dims

            replacements["M"].append(m_size)
            replacements["O"].append(o_size)
            replacements["batch"].append(b_size)

            if trans_a == 0:
                a_cube = HyperRectangle((batch_offset, b_offset, m_offset, n_offset),
                                        (batch_size, b_size, m_size, n_size))
            else:
                a_cube = HyperRectangle((batch_offset, b_offset, n_offset, m_offset),
                                        (batch_size, b_size, n_size, m_size))

            if trans_b == 0:
                b_cube = HyperRectangle((batch_offset, b_offset, n_offset, o_offset),
                                        (batch_size, b_size, n_size, o_size))
            else:
                b_cube = HyperRectangle((batch_offset, b_offset, o_offset, n_offset),
                                        (batch_size, b_size, o_size, n_size))

            input_a_cubes.append(a_cube)
            input_b_cubes.append(b_cube)

            if has_bias:
                c_cube = HyperRectangle(tuple(cube.offset), tuple(cube.dims))
                input_add_cubes.append(c_cube)

        input_load_schedule = []
        output_load_schedule = []

        replacements["N"] = [n_size] * len(output_cubes)

        replacement_types = {
            "M": pointer_class(uint16_t),
            "N": pointer_class(uint16_t),
            "O": pointer_class(uint16_t),
            "batch": pointer_class(uint8_t)
        }

        if has_bias:
            for a, b, c in zip(input_a_cubes, input_b_cubes, input_add_cubes):
                input_load_schedule.append({"A": a, "B": b, "C": c})
        else:
            for a, b in zip(input_a_cubes, input_b_cubes):
                input_load_schedule.append({"A": a, "B": b})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule, output_load_schedule)

        return VariableReplacementScheme(replacements, replacement_types), schedule
