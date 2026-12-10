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
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, TilingSchedule, VariableReplacementScheme


class iSoftmaxTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        output_buffer_name = parse_dict['data_out']

        shape_len = len(ctxt.lookup(input_buffer_name).shape)

        # Add I/O dimensions to the model as variables
        for buffer_name in [input_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        for idx in range(shape_len):
            output_dim = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = idx)
            input_dim = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = idx)
            tiler_model.add_constraint(output_dim == input_dim)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict['data_in']
        input_buffer = ctxt.lookup(input_buffer_name)

        last_dim_length = input_buffer.shape[-1]
        last_dim_idx = len(input_buffer.shape) - 1
        last_dim_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = last_dim_idx)

        # tilerModel.addTensorNumOfEltToModel(ctxt, inputBufferName)
        # numVars = tilerModel.getTensorNumberOfEltVar(inputBufferName)

        # tilerModel.addMinTileSizeConstraint(parseDict, 'size', numVars, 8*lastDimLength)

        tiler_model.add_constraint(last_dim_var == last_dim_length)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer_name = parse_dict['data_in']
        input_buffer = ctxt.lookup(input_buffer_name)

        last_dim_idx = len(input_buffer.shape) - 1

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['lastDimLength'] = tiler_model.get_tensor_dim_var(input_buffer.name, last_dim_idx)

        return symbolic_parse_dict

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['data_in', 'data_out']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"lastDimLength": [], "size": []}

        replacement_types = {"lastDimLength": pointer_class(uint32_t), "size": pointer_class(uint32_t)}

        for cube in output_cubes:
            last_dim_length = cube.dims[-1]
            size = np.prod(cube.dims)

            replacements['lastDimLength'].append(last_dim_length)
            replacements['size'].append(size)

        input_load_schedule = []
        output_load_schedule = []

        for out in output_cubes:
            input_load_schedule.append({"data_in": out})
            output_load_schedule.append({"data_out": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule


class SoftmaxGradTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        upstream_grad = parse_dict['upstream_grad']
        softmax_output = parse_dict['softmax_output']
        softmax_grad = parse_dict['softmax_grad']

        shape_len = len(ctxt.lookup(upstream_grad).shape)

        for buffer_name in [upstream_grad, softmax_output, softmax_grad]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        for idx in range(shape_len):
            upstream_dim = tiler_model.get_tensor_dim_var(tensor_name = upstream_grad, dim_idx = idx)
            softmax_out_dim = tiler_model.get_tensor_dim_var(tensor_name = softmax_output, dim_idx = idx)
            softmax_grad_dim = tiler_model.get_tensor_dim_var(tensor_name = softmax_grad, dim_idx = idx)

            tiler_model.add_constraint(upstream_dim == softmax_out_dim)
            tiler_model.add_constraint(upstream_dim == softmax_grad_dim)

        return tiler_model

    @staticmethod
    def add_policy_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        upstream_grad = parse_dict['upstream_grad']
        input_buffer = ctxt.lookup(upstream_grad)

        last_dim_length = input_buffer.shape[-1]
        last_dim_idx = len(input_buffer.shape) - 1
        last_dim_var = tiler_model.get_tensor_dim_var(tensor_name = upstream_grad, dim_idx = last_dim_idx)

        tiler_model.add_constraint(last_dim_var == last_dim_length)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        upstream_grad = parse_dict['upstream_grad']
        input_buffer = ctxt.lookup(upstream_grad)

        last_dim_idx = len(input_buffer.shape) - 1

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['lastDimLength'] = tiler_model.get_tensor_dim_var(upstream_grad, last_dim_idx)

        return symbolic_parse_dict

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = ['upstream_grad', 'softmax_output', 'softmax_grad']
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"lastDimLength": [], "size": []}

        replacement_types = {"lastDimLength": pointer_class(uint32_t), "size": pointer_class(uint32_t)}

        for cube in output_cubes:
            last_dim_length = cube.dims[-1]
            size = np.prod(cube.dims)

            replacements['lastDimLength'].append(last_dim_length)
            replacements['size'].append(size)

        input_load_schedule = []
        output_load_schedule = []

        for out in output_cubes:
            input_load_schedule.append({"upstream_grad": out, "softmax_output": out})
            output_load_schedule.append({"softmax_grad": out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule
