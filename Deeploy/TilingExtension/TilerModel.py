# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import dataclass
from pprint import pformat
from typing import Literal

import numpy as np
from ortools.constraint_solver.pywrapcp import IntExpr, IntVar, SolutionCollector, Solver

from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.Logging import DEFAULT_LOGGER as log
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryLevel

_COPYIDXSUFFIX = "_copyIdx_"
_SOLVERTIMEOUT = 60000


@dataclass
class AddConstraintStrategy:
    """Base class for strategies of adding constraints"""


@dataclass
class PerformanceHint(AddConstraintStrategy):
    """Constraints marked with PerformanceHint will be added only if the TilerModel is still valid after adding them.
       Constraints with higher priority will be tried first.
    """
    priority: int = 0


class TilerModel():

    def __init__(self,
                 copy_idx_suffix: str | None = None,
                 search_strategy: Literal['min', 'max', 'random-max'] = 'random-max'):

        self._model: Solver = Solver('CPSimple')
        self._objectives: list[tuple[IntVar, bool]] = []
        self._constraints: list[IntExpr] = []
        self._memory_constraints: list[tuple[MemoryLevel, IntExpr]] = []
        self._performance_constraints: list[tuple[int, IntExpr]] = []
        self._performance_memory_constraints: list[tuple[int, tuple[MemoryLevel, IntExpr]]] = []
        self._variables: dict[str, IntVar] = {}

        self.copy_idx: int = 0
        self._copy_idx_suffix: str = copy_idx_suffix if copy_idx_suffix is not None else _COPYIDXSUFFIX
        self._collector: SolutionCollector | None = None

        self.search_strategy: Literal['min', 'max', 'random-max'] = search_strategy

    def _resolve_variable(self, var) -> int:
        if isinstance(var, int):
            return var

        if self._collector is None:
            return 0

        return self._collector.Value(self._collector.SolutionCount() - 1, var)

    def _add_variable(self, name: str, lower_bound: int, upper_bound: int) -> IntVar:

        assert name not in self._variables.keys(), \
            f"Error while adding {name} variable in {self}, variable already exists."

        self._variables[name] = self._model.IntVar(int(lower_bound), int(upper_bound), name)
        return self._variables[name]

    def _get_suffix(self, copy_idx: int | None) -> str:
        if copy_idx is not None:
            var_name = f"{self._copy_idx_suffix}{copy_idx}"
        else:
            var_name = f"{self._copy_idx_suffix}{self.copy_idx}"
        return var_name

    def get_name_copy_idx(self, variable_name: str) -> tuple[str, int]:
        split_list = variable_name.split(self._copy_idx_suffix)
        var_name = split_list[0]
        copy_idx = split_list[1]

        return (var_name, int(copy_idx))

    def exists_copy_idx(self, name: str, copy_idx: int | None = None) -> bool:

        if copy_idx is None:
            _copy_idx = self.copy_idx
        else:
            _copy_idx = copy_idx

        var_name1 = name + "_num_elements" + self._get_suffix(_copy_idx)
        var_name2 = name + "_dim_0" + self._get_suffix(_copy_idx)
        ret = (var_name1 in self._variables) or (var_name2 in self._variables)
        return ret

    def add_objective(self, objective: IntVar, objective_type: Literal['maximize'] | Literal['minimize']):
        if objective_type == 'maximize':
            self._objectives.append((objective, False))
        else:
            self._objectives.append((objective, True))

    def add_constraint(self,
                       constraint_expression: IntExpr,
                       memory_level: MemoryLevel | None = None,
                       strategy: AddConstraintStrategy | None = None):
        # Skip TrueConstraints
        if constraint_expression.DebugString() == "TrueConstraint()":
            return

        if isinstance(strategy, PerformanceHint):
            if memory_level is None:
                self._performance_constraints.append((strategy.priority, constraint_expression))
            else:
                self._performance_memory_constraints.append((strategy.priority, (memory_level, constraint_expression)))
        else:
            if memory_level is None:
                self._constraints.append(constraint_expression)
            else:
                self._memory_constraints.append((memory_level, constraint_expression))

    def add_variable(self, name: str, lower_bound: int, upper_bound: int, copy_idx: int | None = None) -> IntVar:

        var_name = name + self._get_suffix(copy_idx)
        return self._add_variable(var_name, lower_bound, upper_bound)

    def get_variable(self, name: str, copy_idx: int | None = None) -> IntVar:
        var_name = name + self._get_suffix(copy_idx)
        return self._variables[var_name]

    def get_tensor_dim_var(self, tensor_name: str, dim_idx: int, copy_idx: int | None = None):

        var_name = f"{tensor_name}_dim_{dim_idx}" + self._get_suffix(copy_idx)

        return self._variables[var_name]

    def get_tensor_number_of_elt_var(self, tensor_name: str, copy_idx: int | None = None):

        var_name = f"{tensor_name}_num_elements" + self._get_suffix(copy_idx)

        return self._variables[var_name]

    def add_tensor_dim_to_model(self, ctxt: NetworkContext, tensor_name: str, copy_idx: int | None = None):
        '''
        Add every dimensions of an unseen tensors in the given list as Integer Variable of the Model and the context.
        Namespace of added variables is: f"{tensor.name}_dim_{idx}".
        '''
        tensor = ctxt.lookup(tensor_name)

        for idx, dim in enumerate([
                tensor.shape,
        ] if isinstance(tensor.shape, int) else tensor.shape):

            var_name = f"{tensor.name}_dim_{idx}" + self._get_suffix(copy_idx)

            if var_name in self._variables:
                continue

            self._add_variable(name = var_name, lower_bound = 1, upper_bound = dim)

    def add_tensor_num_of_elt_to_model(self, ctxt: NetworkContext, tensor_name: str, copy_idx: int | None = None):
        '''
        For each tensor in the given list, add a variable equal to the product of dimension variables of this tensor.
        Namespace of those new variables are f"{tensor.name}_num_elements".
        '''

        var_name_num_elt = f"{tensor_name}_num_elements" + self._get_suffix(copy_idx)
        if var_name_num_elt in self._variables:
            return

        tensor = ctxt.lookup(tensor_name)

        tensor_dim_product_expr = 1

        for idx, _ in enumerate([
                tensor.shape,
        ] if isinstance(tensor.shape, int) else tensor.shape):

            var_name_idx = f"{tensor.name}_dim_{idx}" + self._get_suffix(copy_idx)
            tensor_dim_product_expr *= self._variables[var_name_idx]

        tensor_dim_product_var = self._add_variable(name = var_name_num_elt,
                                                    lower_bound = 1,
                                                    upper_bound = np.prod(tensor.shape))

        self._model.Add(tensor_dim_product_var == tensor_dim_product_expr)

    def add_transient_buffer_size_to_model(self, tensor_name: str, memory_size_expr: IntExpr | IntVar | int) -> IntVar:

        transient_name = tensor_name

        if isinstance(memory_size_expr, int):
            lower_bound = memory_size_expr
            upper_bound = memory_size_expr
        else:
            lower_bound = memory_size_expr.Min()
            upper_bound = memory_size_expr.Max()

        transient_size = self._add_variable(name = transient_name, lower_bound = lower_bound, upper_bound = upper_bound)
        self._model.Add(transient_size == memory_size_expr)

        return transient_size

    def add_min_tile_size_constraint(self,
                                     op_repr: OperatorRepresentation,
                                     variable_name: str,
                                     intvar: IntVar,
                                     modulo: int,
                                     prefix: str = "",
                                     strategy: AddConstraintStrategy | None = None) -> IntVar:

        tile_size_var = self.add_variable(prefix + op_repr["nodeName"] + f"_{variable_name}" + "_tileSize", 1,
                                          op_repr[variable_name])
        mul_var = self.add_variable(prefix + op_repr["nodeName"] + f"_{variable_name}" + "_mul", 1,
                                    op_repr[variable_name])
        add_var = self.add_variable(prefix + op_repr["nodeName"] + f"_{variable_name}" + "_add", 0,
                                    op_repr[variable_name])
        self.add_constraint(add_var <= tile_size_var, strategy = strategy)
        self.add_constraint(add_var >= (modulo * (tile_size_var < intvar.Max())), strategy = strategy)
        self.add_constraint(op_repr[variable_name] == mul_var * tile_size_var + add_var, strategy = strategy)
        self.add_constraint(intvar == tile_size_var, strategy = strategy)

        return add_var

    def add_tile_size_divisible_constraint(self,
                                           op_repr: OperatorRepresentation,
                                           variable_name: str,
                                           intvar: IntVar,
                                           modulo: int,
                                           prefix: str = "",
                                           strategy: AddConstraintStrategy | None = None) -> IntVar:

        tile_size_var = self.add_variable(prefix + op_repr["nodeName"] + f"_{variable_name}" + "_tileSize", 1,
                                          op_repr[variable_name])
        mul_var = self.add_variable(prefix + op_repr["nodeName"] + f"_{variable_name}" + "_mul", 1,
                                    op_repr[variable_name])

        mul_mul_var = self.add_variable(prefix + op_repr["nodeName"] + f"_{variable_name}" + "_mulmul", 1,
                                        op_repr[variable_name])

        add_var = self.add_variable(prefix + op_repr["nodeName"] + f"_{variable_name}" + "_add", 0,
                                    op_repr[variable_name])

        self.add_constraint(add_var <= tile_size_var,
                            strategy = strategy)  # Reminder tile has to be smaller than the regular tile
        self.add_constraint(tile_size_var == mul_mul_var * modulo, strategy = strategy)
        self.add_constraint(op_repr[variable_name] == mul_var * tile_size_var + add_var, strategy = strategy)
        self.add_constraint(intvar == tile_size_var, strategy = strategy)

        return add_var

    def debug_constraints(self) -> bool:

        offending_geometrical_constraints: list[IntExpr] = []
        offending_memory_constraints: list[tuple[MemoryLevel, IntVar, IntExpr]] = []

        for constraint in self._constraints:
            if self._model.CheckConstraint(constraint):
                self._model.Add(constraint)
                continue

            offending_geometrical_constraints.append(constraint)

        if offending_geometrical_constraints != []:

            error_msg = [""]
            error_msg += ["ERROR: Some geometrical constraints are infeasible. A minimal set is this one:"]
            error_msg += [pformat(offending_geometrical_constraints, indent = 2)]
            raise RuntimeError(("\n").join(error_msg))

        self.copy_idx = 0

        for idx, (memory_level, constraint) in enumerate(self._memory_constraints):
            constr_expr = constraint <= memory_level.size

            if self._model.CheckConstraint(constr_expr):
                self._model.Add(constr_expr)
                continue

            self.copy_idx += 1

            offending_constraint = self.add_variable(name = f"constraint", lower_bound = 0, upper_bound = 2**63 - 1)
            self._model.Add(offending_constraint == constraint)

            offending_memory_constraints.append((memory_level, offending_constraint, constraint))

        collector = self._solve_model('min')

        minimum_requirement: dict[str, int] = {}
        for mem_level, mem_requirement, _ in offending_memory_constraints:
            value = collector.Value(collector.SolutionCount() - 1, mem_requirement)

            if mem_level.name in minimum_requirement.keys():
                minimum_requirement[mem_level.name] = max(minimum_requirement[mem_level.name], value)
            else:
                minimum_requirement[mem_level.name] = value

        error_msg = [""]

        for key, val in minimum_requirement.items():
            level_error = ""
            level_error += f"ERROR: minimal memory requirement violated, please increase {key} to at least {val} or change constraints"
            error_msg.append(level_error)

        error_msg.append(f"Offending constraints were")
        for mem_level, _, constr in offending_memory_constraints:
            error_msg.append(f"{mem_level.size} >= {str(constr)}")

        if len(error_msg) > 1:
            raise RuntimeError(("\n").join(error_msg))

        return True

    def _try_setup_constraints(self,) -> bool:
        for constraint in self._constraints:
            self._model.Add(constraint)

        for mem_level, constraint in self._memory_constraints:
            constr_expr = constraint <= mem_level.size
            self._model.Add(constr_expr)

        for _, performance_constraint in sorted(self._performance_constraints, reverse = True):
            if self._model.CheckConstraint(performance_constraint):
                self._model.Add(performance_constraint)

        for _, (mem_level, performance_constraint) in sorted(self._performance_memory_constraints, reverse = True):
            constr_expr = performance_constraint <= mem_level.size
            if self._model.CheckConstraint(constr_expr):
                self._model.Add(constr_expr)

        return self._model.CheckConstraint(self._model.TrueConstraint())

    def _setup_objective(self, pattern_idx: int | None = None):

        _pattern_idx: int

        if pattern_idx is None:
            _pattern_idx = 0
        else:
            _pattern_idx = pattern_idx

        assert _pattern_idx <= len(
            self._objectives), f"patternIdx {_pattern_idx} is larger than list of _objectives, {len(self._objectives)}"

        _objective = self._objectives[_pattern_idx]

        if _objective[1] == False:
            objective = self._model.Maximize(_objective[0], step = 1)
        else:
            objective = self._model.Minimize(_objective[0], step = 1)

        return objective

    def try_solve_model(self):

        solvable: bool = self._try_setup_constraints()
        if not solvable:
            self.debug_constraints()

        return self._solve_model(self.search_strategy)

    def _solve_model(
            self,
            search_strategy: Literal['min'] | Literal['max'] | Literal['random-max'] = 'random-max'
    ) -> SolutionCollector:
        variables_list = [var for var_name, var in self._variables.items()]

        if search_strategy == 'random-max':

            non_permutation_variables = [var for var in variables_list if 'permutationIdx' not in var.Name()]
            permutation_variables = [var for var in variables_list if 'permutationIdx' in var.Name()]

            decision_builder_other_var = self._model.Phase(non_permutation_variables, self._model.CHOOSE_FIRST_UNBOUND,
                                                           self._model.ASSIGN_MAX_VALUE)
            decision_builder_perm_var = self._model.Phase(permutation_variables, self._model.CHOOSE_FIRST_UNBOUND,
                                                          self._model.ASSIGN_RANDOM_VALUE)
            decision_builder = self._model.Compose([decision_builder_perm_var, decision_builder_other_var])

        elif search_strategy == 'max':
            decision_builder = self._model.Phase(variables_list, self._model.CHOOSE_FIRST_UNBOUND,
                                                 self._model.ASSIGN_MAX_VALUE)
        else:
            decision_builder = self._model.Phase(variables_list, self._model.CHOOSE_FIRST_UNBOUND,
                                                 self._model.ASSIGN_MIN_VALUE)

        collector = self._model.LastSolutionCollector()

        for var in variables_list:
            collector.Add(var)

        objective = self._setup_objective()

        time_limit = self._model.TimeLimit(_SOLVERTIMEOUT)

        log.debug(" - Solve Constraint Model")

        if log.getEffectiveLevel() <= logging.DEBUG:
            search_log = self._model.SearchLog(1000000)
            _ = self._model.Solve(decision_builder, [objective, collector, search_log, time_limit])
        else:
            _ = self._model.Solve(decision_builder, [objective, collector, None, time_limit])

        assert collector.SolutionCount() > 0, "Error in Tiler: No solution found"

        self._collector = collector
        return self._collector
