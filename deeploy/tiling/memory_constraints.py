# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Literal

from ortools.constraint_solver.pywrapcp import IntVar

from deeploy.deeploy_types import NetworkContext


class MemoryConstraint():
    __slots__ = ["memory_level", "size", "multi_buffer_coefficient", "shape", "addr_space"]

    def __init__(self, memory_level: str, size: IntVar | int):
        self.memory_level: str = memory_level
        self.size: int | IntVar = size
        self.multi_buffer_coefficient: int | IntVar = 1

        self.shape: tuple[int, ...] | None = None
        self.addr_space: tuple[int, int] | None = None

    def __repr__(self) -> str:
        ret_str = f"MemoryLevel: {self.memory_level}, Size: {self.size}, MultiBuffer: {self.multi_buffer_coefficient}"

        if self.shape is not None:
            ret_str += f" Shape: {self.shape}"

        if self.addr_space is not None:
            ret_str += f" Address Space: {self.addr_space}"

        return ret_str

    def __deepcopy__(self, memo = {}):
        new = self.__class__(self.memory_level, self.size)
        new.multi_buffer_coefficient = self.multi_buffer_coefficient
        new.shape = self.shape
        new.addr_space = self.addr_space
        memo[id(self)] = new
        return new


class TensorMemoryConstraint():
    __slots__ = ["tensor_name", "memory_constraints"]

    def __init__(self, tensor_name: str, constraints: dict[str, MemoryConstraint], ctxt: NetworkContext):
        # SCHEREMO: Asserts the tensor is registered in the context
        _ = ctxt.lookup(tensor_name)
        self.tensor_name: str = tensor_name
        self.memory_constraints: OrderedDict[str, MemoryConstraint] = copy.deepcopy(
            constraints)  # Lists are mutable, so copy for persistence

    def _amend_memory_constraints(self, memory_constraints: dict[str, MemoryConstraint]):

        _clean_constraints = []
        for key, new in memory_constraints.items():

            if not key in self.memory_constraints.keys():
                _clean_constraints.append(new)
                continue

            old = self.memory_constraints[key]

            if old.memory_level == new.memory_level:
                assert old.size == new.size, "Tried to override existing constraints!"
                continue

            _clean_constraints.append(new)

        for constraint in _clean_constraints:
            self.add_memory_constraint(constraint)

    def add_memory_constraint(self, memory_constraint: MemoryConstraint):
        name = memory_constraint.memory_level
        self.memory_constraints[name] = memory_constraint

    def __repr__(self) -> str:
        ret_str = f"{self.tensor_name}: "
        ret_str += "{\n"
        for i in self.memory_constraints.values():
            line = str(i)
            ret_lines = line.split("\n")
            ret_line = ""
            for line in ret_lines:
                ret_line += ("\t" + line + "\n")
            ret_str += ret_line
        ret_str += "}"
        return ret_str


class NodeMemoryConstraint():
    __slots__ = [
        "input_tensor_memory_constraints", "intermediate_tensor_memory_constraints", "output_tensor_memory_constraints"
    ]

    def __init__(self):
        self.input_tensor_memory_constraints: dict[str, TensorMemoryConstraint] = {}
        self.intermediate_tensor_memory_constraints: dict[str, TensorMemoryConstraint] = {}
        self.output_tensor_memory_constraints: dict[str, TensorMemoryConstraint] = {}

    @property
    def tensor_memory_constraints(self):
        return {
            **self.input_tensor_memory_constraints,
            **self.intermediate_tensor_memory_constraints,
            **self.output_tensor_memory_constraints
        }

    def _amend_tensor_constraint(self, tensor_memory_constraint: TensorMemoryConstraint):
        name = tensor_memory_constraint.tensor_name
        if name in self.tensor_memory_constraints.keys():
            self.tensor_memory_constraints[name]._amend_memory_constraints(tensor_memory_constraint.memory_constraints)

    def get_io(self, tensor_name: str) -> Literal["input", "intermediate", "output"] | None:
        if tensor_name in self.input_tensor_memory_constraints.keys():
            return "input"
        elif tensor_name in self.output_tensor_memory_constraints.keys():
            return "output"
        elif tensor_name in self.intermediate_tensor_memory_constraints.keys():
            return "intermediate"
        else:
            return None

    def add_tensor_constraint(self, tensor_memory_constraint: TensorMemoryConstraint, io: Literal["input", "output",
                                                                                                  "intermediate"]):
        name = tensor_memory_constraint.tensor_name
        if name in self.tensor_memory_constraints.keys():
            self._amend_tensor_constraint(tensor_memory_constraint)
            return

        if io == "input":
            _dict = self.input_tensor_memory_constraints
        elif io == "output":
            _dict = self.output_tensor_memory_constraints
        else:
            _dict = self.intermediate_tensor_memory_constraints

        _dict[name] = tensor_memory_constraint

    def __add__(self, other):
        assert isinstance(other, NodeMemoryConstraint), f"Can't add {other} to {self}, expected NodeMemoryConstraint!"

        new = NodeMemoryConstraint()
        new.input_tensor_memory_constraints = copy.deepcopy(self.input_tensor_memory_constraints)
        new.intermediate_tensor_memory_constraints = copy.deepcopy(self.intermediate_tensor_memory_constraints)
        new.output_tensor_memory_constraints = copy.deepcopy(self.output_tensor_memory_constraints)

        for key, constraint in other.tensor_memory_constraints.items():
            io_dir = other.get_io(key)
            new.add_tensor_constraint(constraint, io_dir)

        return new

    def __repr__(self) -> str:
        ret_str = ""
        ret_str += "{\n"
        for i in self.tensor_memory_constraints.values():
            line = str(i)
            ret_lines = line.split("\n")
            ret_line = ""
            for line in ret_lines:
                ret_line += ("\t" + line + "\n")
            ret_str += ret_line
        ret_str += "}"
        return ret_str


class PatternMemoryConstraints():
    __slots__ = ["node_constraints"]

    def __init__(self):
        self.node_constraints: list[NodeMemoryConstraint] = []

    def add_constraint(self, node_constraint: NodeMemoryConstraint):
        self.node_constraints.append(node_constraint)

    def __add__(self, other):

        assert isinstance(other,
                          PatternMemoryConstraints), f"Can't add {other} to {self}, expected PatternMemoryConstraints!"

        new_const = PatternMemoryConstraints()
        for old, new in zip(self.node_constraints, other.node_constraints):
            new_const.add_constraint(old + new)
        return new_const

    def __repr__(self) -> str:
        ret_str = ""
        ret_str += "{\n"
        for i in self.node_constraints:
            line = str(i)
            ret_lines = line.split("\n")
            ret_line = ""
            for line in ret_lines:
                ret_line += ("\t" + line + "\n")
            ret_str += ret_line
        ret_str += "}"
        return ret_str
