# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import _permute
from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, TransientBuffer
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy
from Deeploy.TilingExtension.MemoryConstraints import PatternMemoryConstraints, TensorMemoryConstraint
from Deeploy.TilingExtension.TilerModel import TilerModel


@dataclass
class MemoryBlock:
    name: str
    level: str
    _lifetime: tuple[int, int]
    _addr_space: tuple[int, int] | None = None

    @property
    def addr_space(self) -> tuple[int, int] | None:
        return self._addr_space

    @addr_space.setter
    def addr_space(self, addr_space: tuple[int, int] | None):
        if addr_space is None:
            self._addr_space = None
            return

        assert addr_space[0] < addr_space[1], "Address space range needs to be ordered from lesser to greater!"
        self._addr_space = addr_space

    @property
    def lifetime(self) -> tuple[int, int]:
        return self._lifetime

    @lifetime.setter
    def lifetime(self, lifetime: tuple[int, int]):
        assert lifetime[0] <= lifetime[1], "Lifetime range needs to be ordered from lesser to greater!"
        self._lifetime = lifetime

    def __init__(self, name: str, level: str, lifetime: tuple[int, int], addr_space: tuple[int, int] | None):
        self.name = name
        self.level = level
        self.lifetime = lifetime

        if addr_space is not None:
            self.addr_space = addr_space

    def collides(self, other: MemoryBlock) -> bool:
        assert (isinstance(other, MemoryBlock)), f"{other} is not a MemoryBlock!"

        if self.addr_space is None or other.addr_space is None:
            return False

        x_collision: bool = False
        y_collision: bool = False

        if self.lifetime[0] <= other.lifetime[1] and self.lifetime[1] >= other.lifetime[0]:
            x_collision = True

        if self.addr_space[0] < other.addr_space[1] and self.addr_space[1] > other.addr_space[0]:
            y_collision = True

        return (x_collision and y_collision)


class MemoryScheduler():
    _ROWSUMNAME = "rowSum"
    _COLSUMNAME = "colSum"
    _PERMUTATIONIDXNAME = "permutationIdx"
    _INTERMEDIATEADJPRODUCTNAME = "intermediateAdjProduct"
    _FINALADJPRODUCTNAME = "AdjProduct"
    _COSTVARIABLENAME = "H"
    _COSTPRODUCTNAME = "costProduct"

    byte_alignment = 4

    @staticmethod
    def overlap(lifetime_a: tuple[int, int], lifetime_b: tuple[int, int]) -> bool:
        overlap: bool = False
        overlap |= (lifetime_a[0] >= lifetime_b[0] and lifetime_a[0] <= lifetime_b[1])
        overlap |= (lifetime_b[0] >= lifetime_a[0] and lifetime_b[0] <= lifetime_a[1])

        return overlap

    def __init__(self, string_suffix: str, tile_scheduler: bool, seed: int = 1996080121):
        self._string_suffix = string_suffix
        self.string_suffix = ""
        self.tile_scheduler = tile_scheduler

        self.seed = seed
        self.memory_map: dict[str, list[list[MemoryBlock]]] = {}

        self._permutation_state: dict[str, list[list[IntVar]] | np.ndarray] = {}

    def _add_permutation_matrix(self, tiler_model: TilerModel, num_vars: int,
                                pattern_idx: int) -> list[list[IntVar | int]]:

        perm_mat: list[list[IntVar | int]] = []

        for i in range(num_vars):
            row_sum_name = f"{self._ROWSUMNAME}_{i}" + self.string_suffix
            j_sum = tiler_model.add_variable(row_sum_name, 0, 1, pattern_idx)
            perm_mat.append([])
            for j in range(num_vars):
                name = f"{self._PERMUTATIONIDXNAME}_{i}_{j}" + self.string_suffix
                j_var = tiler_model.add_variable(name, 0, 1, pattern_idx)
                perm_mat[i].append(j_var)
            tiler_model.add_constraint(tiler_model._model.SumEquality(perm_mat[i], j_sum))
            tiler_model.add_constraint(j_sum == 1)

        for i in range(num_vars):
            col_sum_name = f"{self._COLSUMNAME}_{i}" + self.string_suffix
            j_sum = tiler_model.add_variable(col_sum_name, 0, 1, pattern_idx)
            constraint_vec = []
            for j in range(num_vars):
                name = f"{self._PERMUTATIONIDXNAME}_{j}_{i}" + self.string_suffix
                j_var = tiler_model.get_variable(name, pattern_idx)
                constraint_vec.append(j_var)
            tiler_model.add_constraint(tiler_model._model.SumEquality(constraint_vec, j_sum))
            tiler_model.add_constraint(j_sum == 1)

        return perm_mat

    def _permute_matrices(self, tiler_model: TilerModel, permutation_matrix: list[list[IntVar | int]],
                          adjacency_matrix: list[list[int]], cost_vector: list[int | IntVar], pattern_idx: int):

        def bool_mat_mul_single(a, b, row, col, transpose_b = False):

            constr = 0
            num_vars = len(a)

            for j in range(num_vars):
                if not transpose_b:
                    constr += a[row][j] * b[j][col]
                else:
                    constr += a[row][j] * b[col][j]

            return constr

        def bool_mat_vec_mul_single(a, b, row):

            constr = 0
            num_vars = len(b)

            for j in range(num_vars):
                constr += a[row][j] * b[j]

            return constr

        perm_adj_intermediate: list[list[IntVar | int]] = []
        perm_adj: list[list[IntVar | int]] = []
        perm_cost: list[IntVar | int] = []

        num_vars = len(cost_vector)

        for i in range(num_vars):
            perm_adj_intermediate.append([])
            for j in range(num_vars):
                name = f"{self._INTERMEDIATEADJPRODUCTNAME}_{i}_{j}" + self.string_suffix
                j_var = tiler_model.add_variable(name, 0, 1, pattern_idx)
                constr = bool_mat_mul_single(permutation_matrix, adjacency_matrix, i, j, False)
                tiler_model.add_constraint(j_var == constr)
                perm_adj_intermediate[i].append(j_var)

        for i in range(num_vars):
            perm_adj.append([])
            for j in range(num_vars):
                name = f"{self._FINALADJPRODUCTNAME}_{i}_{j}" + self.string_suffix
                j_var = tiler_model.add_variable(name, 0, 1, pattern_idx)
                constr = bool_mat_mul_single(perm_adj_intermediate, permutation_matrix, i, j, True)
                tiler_model.add_constraint(j_var == constr)
                perm_adj[i].append(j_var)

        cost_max = 0
        for cost in cost_vector:
            if isinstance(cost, int):
                new_cost = cost
            else:
                new_cost = cost.Max()
            cost_max = max(cost_max, new_cost)

        for j in range(num_vars):
            name = f"{self._COSTPRODUCTNAME}_{j}" + self.string_suffix
            j_var = tiler_model.add_variable(name, 0, cost_max, pattern_idx)
            constr = bool_mat_vec_mul_single(permutation_matrix, cost_vector, j)
            tiler_model.add_constraint(j_var == constr)
            perm_cost.append(j_var)

        return perm_adj, perm_cost

    def _generate_cost(self, tiler_model: TilerModel, adj_matrix: list[list[int | IntVar]],
                       cost_vector: list[int | IntVar], pattern_idx: int):

        def max_val(val) -> int:
            if isinstance(val, int):
                return val
            else:
                return val.Max()

        h_vector = []
        num_vars = len(cost_vector)

        name = f"{self._COSTVARIABLENAME}_0" + self.string_suffix

        h_var = tiler_model.add_variable(name, 0, max_val(cost_vector[0]), pattern_idx)
        constr = h_var == cost_vector[0]
        tiler_model.add_constraint(constr)
        h_vector.append(h_var)

        for i in range(1, num_vars):
            name = f"{self._COSTVARIABLENAME}_{i}" + self.string_suffix
            # SCHEREMO: Check for overlap here!
            h_var = tiler_model.add_variable(name, 0, max_val(h_vector[i - 1]) + max_val(cost_vector[i]), pattern_idx)
            prod = []
            for j in range(i):
                name = f"{self._COSTVARIABLENAME}_{i}_maxEntry_{j}" + self.string_suffix
                p_var = tiler_model.add_variable(name, 0, max_val(h_vector[j]) + max_val(cost_vector[i]), pattern_idx)
                constr = (p_var == (adj_matrix[i][j] * h_vector[j] + cost_vector[i]))
                tiler_model.add_constraint(constr)
                prod.append(p_var)
            tiler_model.add_constraint(tiler_model._model.MaxEquality(prod, h_var))
            h_vector.append(h_var)

        name = "cost" + self.string_suffix
        cost_max = max([max_val(entry) for entry in h_vector])
        cost = tiler_model.add_variable(name, 0, cost_max, pattern_idx)
        tiler_model.add_constraint(tiler_model._model.MaxEquality(h_vector, cost))

        return cost

    def _build_interference_graph(self, lifetime_map) -> dict[str, list[str]]:

        interference_graph: dict[str, list[str]] = {}
        for name, lifetime in lifetime_map.items():
            neighbors: list[str] = []
            for neighbor_name, neighbor_lifetime in lifetime_map.items():
                if neighbor_name == name:
                    continue

                if self.overlap(lifetime, neighbor_lifetime):
                    neighbors.append(neighbor_name)

            interference_graph[name] = neighbors

        return interference_graph

    def _calculate_lifetimes(self, ctxt: NetworkContext, pattern_memory_constraint: PatternMemoryConstraints,
                             memory_level: str):

        def filter_tensor_memory_constraint(ctxt: NetworkContext,
                                            tensor_memory_constraint: TensorMemoryConstraint) -> bool:

            if ctxt.lookup(tensor_memory_constraint.tensor_name)._deploy == False:
                return False

            for level in tensor_memory_constraint.memory_constraints.values():

                home_level = ctxt.lookup(tensor_name)._memoryLevel

                if not level.memory_level == memory_level:
                    continue

                # SCHEREMO: Transient buffers are only considered by last-level schedulers
                if isinstance(ctxt.lookup(tensor_memory_constraint.tensor_name),
                              TransientBuffer) and self.tile_scheduler:
                    return True

                elif isinstance(ctxt.lookup(tensor_memory_constraint.tensor_name), TransientBuffer):
                    return False

                # SCHEREMO: The original level is only considered by "home-level" schedulers
                if level.memory_level == home_level and not self.tile_scheduler:

                    if isinstance(ctxt.lookup(tensor_memory_constraint.tensor_name), ConstantBuffer):
                        return False
                    return True

                if level.memory_level != home_level and self.tile_scheduler:
                    return True

            return False

        tensor_map = OrderedDict()
        tensor_lifetime_map: dict[str, tuple[int, int]] = dict()
        max_step_idx = len(pattern_memory_constraint.node_constraints)

        for step_idx, node_constraint in enumerate(pattern_memory_constraint.node_constraints):
            for tensor_name, tensor_memory_constraint in node_constraint.tensor_memory_constraints.items():

                if not filter_tensor_memory_constraint(ctxt, tensor_memory_constraint):
                    continue

                buffer = ctxt.lookup(tensor_name)
                # JUNGVI: Buffer targeted by alias have to say alive as long as their "aliasers"
                if buffer.alias_of:
                    for alias in buffer.alias_of:
                        if alias in tensor_lifetime_map.keys():
                            prev_lifetime = tensor_lifetime_map[alias]
                            tensor_lifetime_map[alias] = tuple((prev_lifetime[0], step_idx))

                if tensor_name in tensor_lifetime_map.keys():
                    prev_lifetime = tensor_lifetime_map[tensor_name]
                    tensor_lifetime_map[tensor_name] = tuple((prev_lifetime[0], step_idx))
                else:
                    tensor_lifetime_map[tensor_name] = tuple((step_idx, step_idx))
                    tensor_map[tensor_name] = tensor_memory_constraint

        # JUNGVI: Align the lifetime of I/O tensors accordignly:
        #   - Input Tensors are alive at step 0
        #   - Output Tensors are alive until the last step
        for tensor_name, lifetime in tensor_lifetime_map.items():
            buffer = ctxt.lookup(tensor_name)
            new_lifetime = lifetime
            if buffer.is_input:
                new_lifetime = (0, lifetime[-1])
            if buffer.is_output:
                new_lifetime = (lifetime[0], max_step_idx)
            tensor_lifetime_map[tensor_name] = new_lifetime

        return tensor_lifetime_map, tensor_map

    def _build_adjacency_matrix(self, graph, tensor_map):
        num_vars = len(graph)

        adjacency_matrix = np.zeros((num_vars, num_vars), dtype = int)

        for node, neighbors in graph.items():
            node_idx = list(tensor_map.keys()).index(node)
            for neighbor in neighbors:
                adjacency_idx = list(tensor_map.keys()).index(neighbor)
                adjacency_matrix[node_idx, adjacency_idx] = 1

        return adjacency_matrix

    def _build_cost_vector(self, ctxt, graph, tensor_map, memory_level):
        cost_vector: list[int | IntVar] = []
        num_vars = len(graph)

        if num_vars == 0:
            cost_vector.append(0)
            return cost_vector

        for node, neighbors in graph.items():

            constraints = tensor_map[node].memory_constraints
            cost = 0

            for c in constraints.values():
                if c.memory_level == memory_level:

                    if not isinstance(ctxt.lookup(node), TransientBuffer):
                        type_width = max(1, ctxt.lookup(node)._type.referenced_type.type_width // 8)
                    else:
                        type_width = 1

                    # SCHEREMO: Make sure each tile is word-aligned for better access performance
                    # and to comply with implicit PULP L3 tiling bugs
                    word_cost = (((c.size * type_width) + type(self).byte_alignment - 1) //
                                 type(self).byte_alignment) * type(self).byte_alignment
                    cost = word_cost * c.multi_buffer_coefficient

                    # SCHEREMO: In-place operator outputs are "costless" whenever their input is in the same pattern
                    if ctxt.lookup(node).alias_of and any(a in neighbors for a in ctxt.lookup(node).alias_of):
                        cost = 0

            cost_vector.append(cost)

        return cost_vector

    def heuristic_permutation(self, adjacency_matrix, cost_vector) -> list[int]:
        permutation_list = list(range(len(cost_vector)))
        random.seed(self.seed)
        random.shuffle(permutation_list)

        return permutation_list

    def _stable_permutation(self, adjacency_matrix, cost_vector, permutation_list):

        if len(cost_vector) == 1:
            return adjacency_matrix, cost_vector, np.ones_like(adjacency_matrix)

        permutation_matrix = np.zeros_like(adjacency_matrix)
        new_cost_vector = []

        for i in permutation_list:
            new_cost_vector.append(cost_vector[i])

        for idx, i in enumerate(permutation_list):
            permutation_matrix[idx, i] = 1

        new_adjacency_matrix = permutation_matrix @ adjacency_matrix @ np.transpose(permutation_matrix)

        return new_adjacency_matrix, new_cost_vector, permutation_matrix

    # SCHEREMO: Set the end of the lifetime of in-place operator inputs to the lifetime of their outputs
    def _dealias_lifetime_map(self, ctxt: NetworkContext,
                              tensor_lifetime_map: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:

        tensor_lifetime_map = tensor_lifetime_map.copy()

        if not self.tile_scheduler:
            for key, lifetime in tensor_lifetime_map.items():
                alias = ctxt.dealias_buffer(key)

                if alias == key:
                    continue

                if ctxt.is_global(alias):
                    tensor_lifetime = (0, lifetime[1])
                    tensor_lifetime_map[key] = tensor_lifetime
                    continue

                alias_lifetime = tensor_lifetime_map[alias]
                tensor_lifetime = (alias_lifetime[0], max(alias_lifetime[1], lifetime[1]))
                tensor_lifetime_map[alias] = tensor_lifetime

        return tensor_lifetime_map

    def get_constant_tensor_offset(self, ctxt: NetworkContext, memory_level: str):
        constant_tensor_size = 0
        for buffer in ctxt.global_objects.values():
            if not "MEMORYARENA" in buffer.name and isinstance(buffer,
                                                               ConstantBuffer) and buffer._memoryLevel == memory_level:
                constant_tensor_size += np.prod(buffer.shape) * buffer._type.referenced_type.type_width // 8

        return int(constant_tensor_size)

    def _schedule_memory_constraints(self,
                                     tiler_model: TilerModel,
                                     ctxt: NetworkContext,
                                     all_memory_constraints: list[PatternMemoryConstraints],
                                     memory_hierarchy: MemoryHierarchy,
                                     memory_alloc_strategy: Literal["TetrisRandom", "TetrisCo-Opt"],
                                     memory_level: str = "L1"):

        if memory_level not in self.memory_map:
            self.memory_map[memory_level] = []

        for pattern_idx, pattern_memory_constraint in enumerate(all_memory_constraints):

            tensor_lifetime_map, tensor_map = self._calculate_lifetimes(ctxt, pattern_memory_constraint, memory_level)

            tensor_lifetime_map = self._dealias_lifetime_map(ctxt, tensor_lifetime_map)

            interference_graph = self._build_interference_graph(tensor_lifetime_map)

            num_vars = len(interference_graph)

            adjacency_matrix = self._build_adjacency_matrix(interference_graph, tensor_map)
            cost_vector = self._build_cost_vector(ctxt, interference_graph, tensor_map, memory_level)
            name_vector: list[str] = []

            block_list = []

            for node, neighbors in interference_graph.items():
                name_vector.append(node)
                relative_life_time = tensor_lifetime_map[node]
                absolute_lifetime = (relative_life_time[0] + pattern_idx, relative_life_time[1] + pattern_idx)

                mem_block = MemoryBlock(node, memory_level, absolute_lifetime, None)
                block_list.append(mem_block)

            self.memory_map[memory_level].append(block_list)

            # SCHEREMO: Build permutation matrix
            if memory_alloc_strategy == 'TetrisCo-Opt':
                if num_vars > 1:

                    permutation_matrix = self._add_permutation_matrix(tiler_model, num_vars, pattern_idx)
                    perm_adj, perm_cost = self._permute_matrices(tiler_model, permutation_matrix, adjacency_matrix,
                                                                 cost_vector, pattern_idx)

                else:
                    permutation_matrix = np.ones((1,))
                    perm_adj, perm_cost = adjacency_matrix, cost_vector

            elif memory_alloc_strategy == 'TetrisRandom':
                permutation_list = self.heuristic_permutation(adjacency_matrix, cost_vector)
                perm_adj, perm_cost, permutation_matrix = self._stable_permutation(adjacency_matrix, cost_vector,
                                                                                   permutation_list)
            elif memory_alloc_strategy == "MiniMalloc":
                #JUNVI: When using MiniMalloc we don't perform memory allocation with Tiling, hence we don't add the permutation constraints
                continue
            else:
                raise ValueError(f"Unrecognized memory allocation strategy: {memory_alloc_strategy}")

            self._permutation_state[memory_level + f"_{pattern_idx}"] = permutation_matrix

            constant_tensor_offset = self.get_constant_tensor_offset(ctxt, memory_level)

            cost = self._generate_cost(tiler_model, perm_adj, perm_cost, pattern_idx)
            constr = (cost + constant_tensor_offset) < memory_hierarchy.memory_levels[memory_level].size
            tiler_model.add_constraint(constr)

        return

    def schedule_memory_constraints(self,
                                    tiler_model: TilerModel,
                                    ctxt: NetworkContext,
                                    all_memory_constraints: list[PatternMemoryConstraints],
                                    memory_hierarchy: MemoryHierarchy,
                                    memory_alloc_strategy: Literal["TetrisRandom", "TetrisCo-Opt"],
                                    memory_level: str = "L1"):

        self.string_suffix = self._string_suffix + f"_{memory_level}"
        return self._schedule_memory_constraints(tiler_model, ctxt, all_memory_constraints, memory_hierarchy,
                                                 memory_alloc_strategy, memory_level)

    def constraint_tile_buffers_with_overlapping_lifetime(self, tiler_model: TilerModel, ctxt: NetworkContext,
                                                          pattern_memory_constraint: PatternMemoryConstraints,
                                                          memory_hierarchy: MemoryHierarchy):
        """This method adds the necessary constraints for tiling to be performed before the static memory allocation of the tile buffers.
        To perform static memory allocation after tiling (i.e. decouple tiling and memory alloc), we need to do two assumptions

            1. All tile buffers for each node have overlapping lifetime, so we can find their memory footprint by just summing their sizes and hence we don't need to know the specific memory allocation. This assumption is true as soon as we don't do tile several nodes together (ask me if you don't know what I mean here).
            2. We don't allocate the tensors of the graph in the same memory level than the tiles (for instance we put all tensor in L2 and the tiles only live in L1).
        """

        for node_constraint in pattern_memory_constraint.node_constraints:
            tile_memory_constraint = {}

            for tensor_memory_constraints in node_constraint.tensor_memory_constraints.values():
                for memory_constraint in tensor_memory_constraints.memory_constraints.values():
                    if isinstance(memory_constraint.size, IntVar):

                        _buffer = ctxt.lookup(tensor_memory_constraints.tensor_name)

                        if not isinstance(_buffer, TransientBuffer):
                            _type_width_factor = int(_buffer._type.referenced_type.type_width / 8)
                        else:
                            _type_width_factor = 1

                        tile_memory_constraint[tensor_memory_constraints.tensor_name] = {
                            "sizeVar": memory_constraint.size,
                            "typeWidthFactor": _type_width_factor,
                            "memoryLevel": memory_constraint.memory_level,
                            "multiBufferCoeff": memory_constraint.multi_buffer_coefficient,
                        }

            for memory_level in memory_hierarchy.memory_levels.values():
                sum_expr = 0
                constant_tensor_offset = self.get_constant_tensor_offset(ctxt, memory_level.name)
                for info_dict in tile_memory_constraint.values():
                    if memory_level.name == info_dict['memoryLevel']:
                        sum_expr += info_dict['sizeVar'] * info_dict['typeWidthFactor'] * info_dict['multiBufferCoeff']
                if sum_expr != 0:
                    tiler_model.add_constraint(sum_expr + constant_tensor_offset, memory_level = memory_level)

    def get_symbolic_cost_name(self, pattern_idx: int, memory_level: str) -> str:
        string_suffix = self._string_suffix + f"_{memory_level}"

        name = f"cost{string_suffix}"
        return name

    def get_cost(self, tiler_model, pattern_idx: int, memory_level: str) -> int:

        string_suffix = self._string_suffix + f"_{memory_level}"

        name = f"cost{string_suffix}_copyIdx_{pattern_idx}"
        sym_var = tiler_model._variables[name]
        var = tiler_model._resolve_variable(sym_var)
        cost = var

        return cost

    def get_h_vector(self, tiler_model, pattern_idx: int, memory_level: str) -> np.ndarray:

        string_suffix = self._string_suffix + f"_{memory_level}"
        num_vars = len(self.memory_map[memory_level][pattern_idx])

        h_vec = np.zeros((num_vars))

        for i in range(num_vars):
            name = f"{self._COSTVARIABLENAME}_{i}{string_suffix}_copyIdx_{pattern_idx}"
            sym_var = tiler_model._variables[name]
            var = tiler_model._resolve_variable(sym_var)
            h_vec[i] = var

        return h_vec

    def get_block_vector(self, pattern_idx: int, memory_level: str) -> list[MemoryBlock]:

        return self.memory_map[memory_level][pattern_idx]

    def get_p_matrix(self, tiler_model, pattern_idx: int, memory_level: str) -> np.ndarray:

        string_suffix = self._string_suffix + f"_{memory_level}"
        num_vars = len(self.memory_map[memory_level][pattern_idx])
        perm_mat = np.zeros((num_vars, num_vars))

        for i in range(num_vars):
            for j in range(num_vars):
                name = f"{self._PERMUTATIONIDXNAME}_{i}_{j}{string_suffix}_copyIdx_{pattern_idx}"
                sym_var = tiler_model._variables[name]
                var = tiler_model._resolve_variable(sym_var)
                perm_mat[i, j] = var

        return perm_mat

    def annotate_solution(self, ctxt: NetworkContext, tiler_model: TilerModel):

        def perm_matrix2perm_list(perm_matrix: np.ndarray) -> list[int]:

            _perm_matrix = []

            if len(perm_matrix) == 0:
                return []

            if len(perm_matrix) == 1:
                return [0]

            for i in range(perm_matrix.shape[0]):
                row_vec = list(perm_matrix[i])
                _perm_matrix.append(row_vec)

            return [row.index(1) for row in _perm_matrix]

        for memory_level, pattern_list in self.memory_map.items():
            for pattern_idx, pattern in enumerate(pattern_list):

                permutation_matrix = self._permutation_state[memory_level + f"_{pattern_idx}"]

                if not isinstance(permutation_matrix, np.ndarray):
                    _permutation_matrix = self.get_p_matrix(tiler_model, pattern_idx, memory_level)
                else:
                    _permutation_matrix = permutation_matrix

                perm_list = perm_matrix2perm_list(_permutation_matrix)

                if pattern != [] and len(pattern) > 1:
                    perm_pattern = _permute(pattern, perm_list)
                else:
                    perm_pattern = pattern

                aliased_blocks = []

                for block_idx, memory_block in enumerate(perm_pattern):

                    block_names = [block.name for block in perm_pattern]
                    _buffer = ctxt.lookup(memory_block.name)

                    alias = ctxt.dealias_buffer(memory_block.name)

                    # SCHEREMO: If we're handling an active alias to a global buffer in their home memory level, we don't need to resolve addresses
                    if all([alias != memory_block.name, ctxt.is_global(alias), _buffer._memoryLevel == memory_level]):
                        continue

                    # SCHEREMO: Don't fully unroll aliases here - this is pattern-sensitive!
                    in_pattern_parents = [a for a in _buffer.alias_of if a in block_names]
                    if in_pattern_parents:
                        roots = {ctxt.dealias_buffer(p) for p in in_pattern_parents}
                        assert len(roots) == 1, (
                            f"Buffer {memory_block.name} has in-pattern alias parents with conflicting "
                            f"storage roots {sorted(roots)}")
                        # Share addrSpace with a deterministic in-pattern parent.
                        aliased_blocks.append((memory_block, sorted(in_pattern_parents)[0]))
                        continue

                    upper_idx = block_idx

                    upper_end_var = tiler_model.get_variable(
                        f"{self._COSTVARIABLENAME}_{upper_idx}{self._string_suffix}_{memory_level}", pattern_idx)
                    upper_end = tiler_model._resolve_variable(upper_end_var)

                    max_addr = 0
                    for idx, old_block in enumerate(perm_pattern):
                        if self.overlap(old_block.lifetime, memory_block.lifetime):
                            if old_block.addr_space is not None:
                                max_addr = max(max_addr, old_block.addr_space[1])

                    lower_end = max_addr
                    memory_block.addr_space = (lower_end, upper_end)

                for block, alias in aliased_blocks:
                    for ref_block in sorted(perm_pattern, key = lambda x: x.lifetime[0]):
                        if ref_block.name == alias:
                            block.addr_space = ref_block.addr_space
                            break
