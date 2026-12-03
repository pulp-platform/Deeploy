# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, Tuple

import numpy as np
import onnx_graphsurgeon as gs

from .graph_diff_utils import DiffTree, create_parent_diff_node, list_diff, node_diff, tensor_diff


def generate_debug_config(test_inputs_files, test_outputs_files, activations_files,
                          graph: gs.Graph) -> Tuple[Dict, Dict, gs.Graph]:

    test_inputs = [test_inputs_files[x].reshape(-1).astype(np.int64) for x in test_inputs_files.files]
    test_outputs = [test_outputs_files[x].reshape(-1).astype(np.int64) for x in test_outputs_files.files]

    import IPython
    IPython.embed()

    return test_inputs, test_outputs, graph


def graph_diff(graph: gs.Graph, other: gs.Graph) -> DiffTree:
    graph = graph.toposort()
    other = other.toposort()
    diffs = []
    diffs.append(list_diff(graph.nodes, other.nodes, "nodes", node_diff))
    diffs.append(list_diff(graph.inputs, other.inputs, "inputs", tensor_diff))
    diffs.append(list_diff(graph.outputs, other.outputs, "outputs", tensor_diff))
    root = create_parent_diff_node(graph, other, graph.name, diffs)
    return DiffTree(root)
