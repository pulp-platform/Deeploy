# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


class MemoryLevel():

    def __init__(self, name: str, neighbour_names: list[str], size: int = 0):
        self.name = name
        self.neighbour_names = neighbour_names
        self.size = size  # By convention the size is in Bytes

        if self.size < 0:
            raise ValueError(
                f'Error while assigning a Memory Size to {self.name} Memory Level: Memory Size cannot be negative')

        if self.name in self.neighbour_names:
            raise ValueError(f'Node {self.name} cannot be a neighbour of itself')

    def __eq__(self, other):

        ret = [neighbour_name in other.neighbour_names for neighbour_name in self.neighbour_names]
        ret += [neighbour_name in self.neighbour_names for neighbour_name in other.neighbour_names]
        ret += [self.name == other.name, self.size == other.size]
        return all(ret)


class MemoryHierarchy():

    def __init__(self, node_list: list[MemoryLevel]):
        '''Effectively build the MemoryHierarchy from a list of MemoryLevels and check the validity of the hierarchy'''
        self.memory_levels: dict[str, MemoryLevel] = {}
        self._default_memory_level: MemoryLevel | None = None

        for node in node_list:
            self._add(node)

        self._check()

    def __eq__(self, other):
        if not isinstance(other, MemoryHierarchy):
            return False

        if not other.memory_levels.keys() == self.memory_levels.keys():
            return False

        for memory_level_name in self.memory_levels.keys():
            if not self.memory_levels[memory_level_name] == other.memory_levels[memory_level_name]:
                return False

        return True

    def _add(self, new_node: MemoryLevel):
        '''Add a new node to the hierarchy and propagate the neighbour relationships'''
        if new_node.name in self.memory_levels.keys():
            raise ValueError(f'Node {new_node.name} already exists in MemoryHierarchy')

        self.memory_levels[new_node.name] = new_node

    def _check(self):
        '''Check if the memory hierarchy is a valid undirected graph (i.e. every node point at a valid neighbour)'''
        for node_name, node in self.memory_levels.items():
            violating_nodes = [
                neighbour_name for neighbour_name in node.neighbour_names
                if neighbour_name not in self.memory_levels.keys()
            ]
            assert len(violating_nodes) == 0, \
                f'Invalid Memory Hierarchy graph, node {node.name} point to non-existing neighbour(s) {violating_nodes}'

    def bfs(self, start: str, target: str) -> list[str]:

        visited = [start]

        queue = [[start]]
        queue_idx = 0

        if start == target:
            return queue[0]

        while queue_idx < len(queue):
            current_path = queue[queue_idx]
            neighbours = self.memory_levels[current_path[-1]].neighbour_names

            if target in neighbours:
                current_path.append(target)
                return current_path

            for next_node in neighbours:
                if next_node not in visited:
                    new_path = current_path[:]
                    new_path.append(next_node)
                    queue.append(new_path)
                    visited.append(next_node)
            queue_idx += 1

        return []

    def set_default_memory_level(self, name: str):
        assert (name in self.memory_levels), f"Node {name} not in MemoryHierarchy"
        self._default_memory_level = self.memory_levels[name]

    def get_default_memory_level(self):
        if self._default_memory_level is None:
            raise ValueError('defaultMemoryLevel level not set!')
        return self._default_memory_level
