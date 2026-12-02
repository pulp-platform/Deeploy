# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation, TransientBuffer
from Deeploy.TilingExtension.MemoryConstraints import NodeMemoryConstraint
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel
from Deeploy.TilingExtension.TilingCodegen import AbsoluteHyperRectangle, HyperRectangle, TilingSchedule, \
    VariableReplacementScheme


class UntiledTileConstraint(TileConstraint):

    @staticmethod
    def _normalized_shape(shape) -> tuple[int, ...]:
        normalized = tuple(shape)
        if len(normalized) == 0:
            return (1,)

        return normalized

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
        rep_scheme = VariableReplacementScheme({}, {})

        # "Untiled" describes the tensor geometry, not its memory placement. A full-shape tensor
        # can still travel through multiple memory levels (for example L3 -> L2 -> L1), so it needs
        # one schedule step containing the complete input and output rectangles.
        input_load_schedule: list[dict[str, HyperRectangle]] = [{}]
        output_load_schedule: list[dict[str, HyperRectangle]] = [{}]
        input_base_offsets: dict[str, list[int]] = {}
        output_base_offsets: dict[str, list[int]] = {}

        addr_names: list[str] = []
        for key, value in op_repr.items():
            if not isinstance(value, str):
                continue

            if (value not in tiling_solution.input_tensor_memory_constraints
                    and value not in tiling_solution.output_tensor_memory_constraints):
                continue

            _buffer = ctxt.lookup(value)
            if isinstance(_buffer, TransientBuffer):
                continue

            addr_names.append(key)

        for key, value in tiling_solution.tensor_memory_constraints.items():
            _buffer = ctxt.lookup(key)
            if isinstance(_buffer, TransientBuffer):
                continue

            full_shape = cls._normalized_shape(_buffer.shape)
            memory_constraints = list(value.memory_constraints.values())

            # Multiple full-shape copies represent memory transfers, not geometric tiling. Reject
            # only solutions in which a memory level changes the tensor geometry.
            assert all(cls._normalized_shape(mem_value.shape) == full_shape for mem_value in memory_constraints), \
                f"{cls} should be untiled, but {value} carries multiple shapes across memory levels!"

        if len(addr_names) > 0:
            input_base_offsets, output_base_offsets = cls.extract_base_addr(tiling_solution, target_mem_level, op_repr,
                                                                            addr_names)

        for addr_name in input_base_offsets:
            buffer = ctxt.lookup(op_repr[addr_name])
            shape = cls._normalized_shape(buffer.shape)
            input_load_schedule[0][addr_name] = HyperRectangle((0,) * len(shape), shape)

        for addr_name in output_base_offsets:
            buffer = ctxt.lookup(op_repr[addr_name])
            shape = cls._normalized_shape(buffer.shape)
            output_load_schedule[0][addr_name] = HyperRectangle((0,) * len(shape), shape)

        schedule = TilingSchedule(input_base_offsets, output_base_offsets, input_load_schedule, output_load_schedule)

        return rep_scheme, schedule
