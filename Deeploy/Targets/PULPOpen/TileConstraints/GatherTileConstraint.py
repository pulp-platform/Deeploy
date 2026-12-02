# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation, TransientBuffer
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, TilingSchedule, VariableReplacementScheme


class GatherTileConstraint(TileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: dict, ctxt: NetworkContext) -> TilerModel:

        pointer: list[str] = []

        for key, value in parse_dict.items():
            if not isinstance(value, str):
                continue

            if ctxt.is_global(value) or ctxt.is_local(value):
                pointer.append(value)

        for tensor_name in pointer:

            _buffer = ctxt.lookup(tensor_name)
            if isinstance(_buffer, TransientBuffer):
                continue

            tiler_model.add_tensor_dim_to_model(ctxt, tensor_name)

            for idx, shape_dim in enumerate(_buffer.shape):
                tiler_model.add_constraint(
                    tiler_model.get_tensor_dim_var(tensor_name = tensor_name, dim_idx = idx) == shape_dim)

        return tiler_model

    @staticmethod
    def construct_symbolic_node_rep(tiler_model: TilerModel, parse_dict: dict,
                                    ctxt: NetworkContext) -> dict[str, int | IntVar]:

        symbolic_parse_dict = parse_dict.copy()

        return symbolic_parse_dict

    @classmethod
    def serialize_tiling_solution(cls, tiling_solution: NodeMemoryConstraint,
                                  absolute_output_cubes: list[AbsoluteHyperRectangle], target_mem_level: str,
                                  ctxt: NetworkContext,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, TilingSchedule]:

        schedule = TilingSchedule({}, {}, [], [])
        rep_scheme = VariableReplacementScheme({}, {})

        return rep_scheme, schedule
