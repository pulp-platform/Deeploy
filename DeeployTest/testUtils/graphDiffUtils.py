# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from typing import Generic, TypeVar

import numpy as np
import onnx_graphsurgeon as gs

T = TypeVar("T")


class DiffTreeNode(Generic[T]):

    _MESSAGE_INDENTATION_INCREMENT = 2

    def __init__(self, _object: T, other: T, name: str, children: list[DiffTreeNode]):
        self._object = _object
        self.other = other
        self.name = name
        self.children = children

    def messages(self, indentation: int = 0) -> list[str]:
        msg = " " * indentation + self.name
        if len(self.children) == 0:
            msg += f": {self._object} vs {self.other}"

        ret = [msg]
        for child in self.children:
            ret += child.messages(indentation + self._MESSAGE_INDENTATION_INCREMENT)
        return ret

    def __repr__(self):
        return self.name


class DiffTree():

    def __init__(self, root: DiffTreeNode | None):
        self.root = root

    @property
    def message(self) -> str:
        if self.root is not None:
            return ("\n").join(self.root.messages())
        return ""

    def __iter__(self):

        def dfs(node: DiffTreeNode[T] | None) -> Generator[DiffTreeNode[T], None, None]:
            if node is None:
                return
            yield node
            for child in node.children:
                yield from dfs(child)

        return dfs(self.root)


def create_parent_diff_node(_object: T, other: T, name: str,
                            children: Sequence[DiffTreeNode | None]) -> DiffTreeNode[T] | None:
    """Return a node if children list has nodes, otherwise None"""
    filtered_children = [child for child in children if child is not None]
    if len(filtered_children) > 0:
        return DiffTreeNode(_object, other, name, filtered_children)
    return None


def _attr_diff(instance: T,
               other: T,
               attr: str,
               eq_fun: Callable[[T, T], bool] = lambda x, y: x == y) -> DiffTreeNode | None:
    if not eq_fun(getattr(instance, attr), getattr(other, attr)):
        return DiffTreeNode(getattr(instance, attr), getattr(other, attr), attr, [])
    return None


def _variable_diff(variable: gs.Variable, other: gs.Variable) -> DiffTreeNode | None:
    diffs = []
    for attr in ["dtype", "shape"]:
        diffs.append(_attr_diff(variable, other, attr))
    return create_parent_diff_node(variable, other, variable.name, diffs)


def _constant_diff(constant: gs.Constant, other: gs.Constant) -> DiffTreeNode | None:
    diffs = []
    diffs.append(_attr_diff(constant, other, "data_location"))
    diffs.append(_attr_diff(constant, other, "values", np.array_equal))
    return create_parent_diff_node(constant, other, constant.name, diffs)


def tensor_diff(tensor: gs.Tensor, other: gs.Tensor) -> DiffTreeNode | None:
    if isinstance(tensor, gs.Variable) and isinstance(other, gs.Variable):
        return _variable_diff(tensor, other)

    if isinstance(tensor, gs.Constant) and isinstance(other, gs.Constant):
        return _constant_diff(tensor, other)

    assert isinstance(tensor, gs.Variable) or isinstance(tensor, gs.Constant)

    return DiffTreeNode(tensor, other, tensor.name, [DiffTreeNode(type(tensor), type(other), "type", [])])


def list_diff(_list: Sequence[T], other: Sequence[T], name: str,
              diff_fun: Callable[[T, T], DiffTreeNode | None]) -> DiffTreeNode | None:
    if len(_list) != len(other):
        diffs = [DiffTreeNode(len(_list), len(other), "length", [])]
    else:
        diffs = [diff_fun(item, item_other) for item, item_other in zip(_list, other)]
    return create_parent_diff_node(_list, other, name, diffs)


def node_diff(node: gs.Node, other: gs.Node) -> DiffTreeNode | None:
    diffs = []
    attrs = set(list(node.attrs.keys()) + list(other.attrs.keys()))
    for attr in attrs:
        if attr not in node.attrs:
            diffs.append(DiffTreeNode(None, other.attrs[attr], attr, []))
        elif attr not in other.attrs:
            diffs.append(DiffTreeNode(node.attrs[attr], None, attr, []))
        elif node.attrs[attr] != other.attrs[attr]:
            diffs.append(DiffTreeNode(node.attrs[attr], other.attrs[attr], attr, []))
    diffs.append(list_diff(node.inputs, other.inputs, "inputs", tensor_diff))
    diffs.append(list_diff(node.outputs, other.outputs, "outputs", tensor_diff))
    return create_parent_diff_node(node, other, node.name, diffs)
