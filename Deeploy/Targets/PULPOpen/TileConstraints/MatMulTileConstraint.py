# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class MatMulTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        # ===== GET NECESSARY INFORMATION =====
        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_b = ctxt.lookup(name = parse_dict['B'])
        output_buffer = ctxt.lookup(name = parse_dict['data_out'])

        tensors_shape_len_a = len(buffer_a.shape)
        tensors_shape_len_b = len(buffer_b.shape)
        tensors_shape_len_output = len(output_buffer.shape)

        # ===== ADD I/O DIMS TO MODEL AS VARS =====
        for _buffer in [buffer_a, buffer_b, output_buffer]:
            tiler_model.add_tensor_dim_to_model(ctxt, _buffer.name)

        # ===== EXTRACT TENSOR DIMS AS VARS =====
        # *Checks on wether dimesnions are reversed via the transA and transB flags
        #   A dims
        a_matrix_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                                dim_idx = (tensors_shape_len_a - 2) +
                                                                parse_dict['transA'])
        a_matrix_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                                 dim_idx = (tensors_shape_len_a - 1) -
                                                                 parse_dict['transA'])

        #   B dims
        b_matrix_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                                dim_idx = (tensors_shape_len_b - 2) +
                                                                parse_dict['transB'])
        b_matrix_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                                 dim_idx = (tensors_shape_len_b - 1) -
                                                                 parse_dict['transB'])

        #   Output dims
        output_matrix_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                                     dim_idx = (tensors_shape_len_output - 2))
        output_matrix_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                                      dim_idx = (tensors_shape_len_output - 1))

        # ===== ADD CONSTRAINTS =====
        #   Add batch constraints
        if (buffer_a.shape[:-2] == buffer_b.shape[:-2]):
            for idx in range(tensors_shape_len_a - 2):
                tiler_model.add_constraint(
                    tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                   dim_idx = tensors_shape_len_output - 3 - idx) ==
                    tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name, dim_idx = tensors_shape_len_a - 3 -
                                                   idx))

            for idx in range(tensors_shape_len_b - 2):
                tiler_model.add_constraint(
                    tiler_model.get_tensor_dim_var(tensor_name = output_buffer.name,
                                                   dim_idx = tensors_shape_len_output - 3 - idx) ==
                    tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name, dim_idx = tensors_shape_len_b - 3 -
                                                   idx))

        #   Add GEMM geometrical constraints
        tiler_model.add_constraint(output_matrix_first_dim_var == a_matrix_first_dim_var)
        tiler_model.add_constraint(output_matrix_second_dim_var == b_matrix_second_dim_var)

        tiler_model.add_constraint(a_matrix_second_dim_var == b_matrix_first_dim_var)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        # ===== GET NECESSARY INFORMATION =====
        buffer_a = ctxt.lookup(name = parse_dict['A'])
        buffer_b = ctxt.lookup(name = parse_dict['B'])

        # ===== EXTRACT TENSOR DIMS AS VARS =====
        a_second_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_a.name,
                                                          dim_idx = (len(buffer_a.shape) - 1) - parse_dict['transA'])
        b_first_dim_var = tiler_model.get_tensor_dim_var(tensor_name = buffer_b.name,
                                                         dim_idx = (len(buffer_b.shape) - 2) + parse_dict['transB'])

        # ===== ADD CONSTRAINTS =====
        # VIC: We don't want to deal with intermediate results between kernel calls
        tiler_model.add_constraint(a_second_dim_var == parse_dict['N'])
        tiler_model.add_constraint(b_first_dim_var == parse_dict['N'])

        return tiler_model

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        # Get output cubes
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        # Get names, optimizer variables, buffers, and other information for elements of interest
        addr_names = ['A', 'B', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        buff_a = ctxt.lookup(op_repr['A'])
        buff_b = ctxt.lookup(op_repr['B'])
        buff_out = ctxt.lookup(op_repr['data_out'])

        trans_a = op_repr['transA']
        trans_b = op_repr['transB']

        tensors_shape_len_a = len(buff_a.shape)
        tensors_shape_len_b = len(buff_b.shape)
        tensors_shape_output = len(buff_out.shape)

        # NSize depends on transA: if transA=0, N is last dim; if transA=1, N is second-to-last
        n_size = buff_a.shape[-1] if trans_a == 0 else buff_a.shape[-2]
        n_offset = 0

        # Prepare input cubes lists
        input_a_cubes = []
        input_b_cubes = []

        # Prepare replacements lists
        replacements = {"M": [], "O": [], "batch": []}

        # Every output tile is constructed by a pair of input tiles. Reconstruct this pair.
        for cube in output_cubes:
            # Get output dimensions
            m_offset, o_offset = cube.offset[-2:]
            m_size, o_size = cube.dims[-2:]

            # Check that batch tiling is set up properly
            if len(cube.offset) > 2:
                batch_size = math.prod(cube.dims[:-2])

                if len(cube.offset) > 3:
                    assert all(off == 0 for off in cube.offset[:-3]), (
                        f"Unsupported tiling across leading batch dims: offsets={cube.offset}. "
                        "Only the last batch dim (besides M/O) may be tiled.")
            else:
                batch_size = 1

            # Prepare cube dimensions replacements
            replacements["M"].append(m_size)
            replacements["O"].append(o_size)
            replacements["batch"].append(batch_size)

            # ===== Compute A cube information =====
            #   Matrix offsets and shape (swap based on transA)
            if trans_a == 0:
                a_matrix_offsets = (m_offset, n_offset)
                a_matrix_shape = (m_size, n_size)
            else:
                a_matrix_offsets = (n_offset, m_offset)
                a_matrix_shape = (n_size, m_size)

            #   Batch offset and shape (with broadcasting handling)
            a_batch_offsets = list()
            a_batch_shape = list()

            for idx in range(tensors_shape_len_a - 2):
                if buff_a.shape[tensors_shape_len_a - 3 - idx] == buff_out.shape[tensors_shape_output - 3 - idx]:
                    a_batch_offsets.append(cube.offset[len(cube.offset) - 3 - idx])
                    a_batch_shape.append(cube.dims[len(cube.dims) - 3 - idx])
                else:
                    a_batch_offsets.append(0)
                    a_batch_shape.append(1)

            a_cube = HyperRectangle(
                tuple(reversed(a_batch_offsets)) + tuple(a_matrix_offsets),
                tuple(reversed(a_batch_shape)) + tuple(a_matrix_shape))
            input_a_cubes.append(a_cube)

            # ===== Compute B cube information =====
            #   Matrix offsets and shape (swap based on transB)
            if trans_b == 0:
                b_matrix_offsets = (n_offset, o_offset)
                b_matrix_shape = (n_size, o_size)
            else:
                b_matrix_offsets = (o_offset, n_offset)
                b_matrix_shape = (o_size, n_size)

            #   Batch offset and shape (with broadcasting handling)
            b_batch_offsets = list()
            b_batch_shape = list()

            for idx in range(tensors_shape_len_b - 2):
                if buff_b.shape[tensors_shape_len_b - 3 - idx] == buff_out.shape[tensors_shape_output - 3 - idx]:
                    b_batch_offsets.append(cube.offset[len(cube.offset) - 3 - idx])
                    b_batch_shape.append(cube.dims[len(cube.dims) - 3 - idx])
                else:
                    b_batch_offsets.append(0)
                    b_batch_shape.append(1)

            b_cube = HyperRectangle(
                tuple(reversed(b_batch_offsets)) + tuple(b_matrix_offsets),
                tuple(reversed(b_batch_shape)) + tuple(b_matrix_shape))
            input_b_cubes.append(b_cube)

        # Prepare load schedule lists for computed cubes
        input_load_schedule = []
        output_load_schedule = []

        # Prepare replacements
        replacements["N"] = [n_size] * len(output_cubes)

        replacement_types = {
            "M": pointer_class(uint16_t),
            "N": pointer_class(uint16_t),
            "O": pointer_class(uint16_t),
            "batch": pointer_class(uint16_t)
        }

        # Update load schedule lists
        # *With strict=True to fail fast if different list lenghts
        for a, b in zip(input_a_cubes, input_b_cubes, strict = True):
            input_load_schedule.append({"A": a, "B": b})

        for out in output_cubes:
            output_load_schedule.append({"data_out": out})

        # Prepare tiling schedule object
        schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule, output_load_schedule)

        return VariableReplacementScheme(replacements, replacement_types), schedule
