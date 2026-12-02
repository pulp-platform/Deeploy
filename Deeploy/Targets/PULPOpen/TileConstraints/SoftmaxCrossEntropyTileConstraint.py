# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import uint16_t
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class SoftmaxCrossEntropyTileConstraint(TileConstraint):

    data_in1_name = 'logits'
    data_in2_name = 'labels'
    data_out_name = 'log_prob'

    @classmethod
    def add_geometrical_constraint(cls, tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input1_buffer_name = parse_dict[cls.data_in1_name]
        input2_buffer_name = parse_dict[cls.data_in2_name]
        output_buffer_name = parse_dict[cls.data_out_name]

        for buffer_name in [input1_buffer_name, input2_buffer_name, output_buffer_name]:
            tiler_model.add_tensor_dim_to_model(ctxt, buffer_name)

        output_dim0 = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 0)
        input1_dim0 = tiler_model.get_tensor_dim_var(tensor_name = input1_buffer_name, dim_idx = 0)
        tiler_model.add_constraint(output_dim0 == input1_dim0)
        output_dim1 = tiler_model.get_tensor_dim_var(tensor_name = output_buffer_name, dim_idx = 1)
        input1_dim1 = tiler_model.get_tensor_dim_var(tensor_name = input1_buffer_name, dim_idx = 1)
        tiler_model.add_constraint(output_dim1 == input1_dim1)
        input2_dim = tiler_model.get_tensor_dim_var(tensor_name = input2_buffer_name, dim_idx = 0)
        tiler_model.add_constraint(output_dim0 == input2_dim)

        return tiler_model

    @classmethod
    def add_policy_constraint(cls, tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:
        input_buffer_name = parse_dict[cls.data_in1_name]
        input_buffer = ctxt.lookup(input_buffer_name)

        last_dim_length = input_buffer.shape[-1]
        last_dim_idx = len(input_buffer.shape) - 1
        last_dim_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = last_dim_idx)

        tiler_model.add_constraint(last_dim_var == last_dim_length)

        return tiler_model

    @classmethod
    def construct_symbolic_node_rep(cls, tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        input_buffer_name = parse_dict[cls.data_in1_name]
        input_buffer = ctxt.lookup(input_buffer_name)

        last_dim_idx = len(input_buffer.shape) - 1

        symbolic_parse_dict = parse_dict.copy()
        symbolic_parse_dict['num_classes'] = tiler_model.get_tensor_dim_var(input_buffer.name, last_dim_idx)

        return symbolic_parse_dict

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:
        output_cubes = [cube.rectangle for cube in absolute_output_cubes]

        addr_names = [cls.data_in1_name, cls.data_in2_name, cls.data_out_name]
        input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                        addr_names)

        replacements = {"num_classes": [], "batch": []}

        replacement_types = {"num_classes": pointer_class(uint16_t), "batch": pointer_class(uint16_t)}

        inputlabel_cubes = []

        for cube in output_cubes:
            batch = cube.dims[0]
            num_classes = cube.dims[1]

            replacements['num_classes'].append(num_classes)
            replacements['batch'].append(batch)

            label_cube = HyperRectangle((cube.offset[0],), (batch,))
            inputlabel_cubes.append(label_cube)

        input_load_schedule = []
        output_load_schedule = []

        for out, label in zip(output_cubes, inputlabel_cubes):
            input_load_schedule.append({cls.data_in1_name: out, cls.data_in2_name: label})
            output_load_schedule.append({cls.data_out_name: out})

        tiling_schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule,
                                         output_load_schedule)
        variable_replacement_schedule = VariableReplacementScheme(replacements, replacement_types)

        return variable_replacement_schedule, tiling_schedule


class SoftmaxCrossEntropyGradTileConstraint(SoftmaxCrossEntropyTileConstraint):
    data_in1_name = 'log_prob'
    data_in2_name = 'labels'
    data_out_name = 'grad'
