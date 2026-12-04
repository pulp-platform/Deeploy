# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from typing import Literal

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import Match, NonBranchingMatcher
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, contextagnostic


@contextagnostic
class EmulateCMSISRequantPass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['output0'], op = 'RequantShift', name = 'rqs1')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_EMULATE_CMSIS_REQUANT_PASS"
        super().__init__(graph, _convert_requant_to_cmsis_fun, name)


def _convert_requant_to_cmsis_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    rqs = matched_nodes[0]

    # Make sure pass is only applied once
    if 'Emulate_CMSIS_RequantShift' in rqs.attrs:
        return graph

    # WIESEP: Because CMSIS performs add-multiply-divide and we normally do multiply-add-divide
    #         we can emulate the same behavior by rounding the MUL value
    add, mul = rqs.inputs[-1].values, rqs.inputs[-2].values
    # Compute 0-d values in float64 and arrays in their own type, as numpy 1 did; this keeps the generated test
    # constants unchanged (numpy 2 would keep 0-d float32 values in float32)
    if add.ndim == 0 and mul.ndim == 0:
        add, mul = add.astype(np.float64), mul.astype(np.float64)
    rqs.inputs[-1].values = np.round(add / (mul + 1e-3)) * mul
    rqs.attrs['emulate_CMSIS_requantShift'] = True

    return graph


def _print_fun(graph: gs.Graph, match: Match, name: str, position: Literal["before", "after"] = "before"):
    assert position in ["before", "after"], f"'{position}' is not a valid position for the print node!"

    matched_nodes = [m for k, m in match.nodes_map.items()]

    node = matched_nodes[0]
    name += '_' + node.name

    if position == 'before' and "PRINT" not in node.inputs[0].name:
        new_node_input = gs.Variable(name + '_input', dtype = np.float32, shape = node.inputs[0].shape)
        new_print_node = gs.Node(op = 'DebugPrint',
                                 name = 'DebugPrint_' + node.name + '_input',
                                 inputs = [node.inputs[0]],
                                 outputs = [new_node_input])

        node.inputs[0] = new_node_input

        graph.nodes.append(new_print_node)
        graph.cleanup().toposort()

    if position == 'after' and "PRINT" not in node.outputs[0].name:
        new_node_output = gs.Variable(name + '_output', dtype = np.float32, shape = node.outputs[0].shape)
        new_print_node = gs.Node(op = 'DebugPrint',
                                 name = 'DebugPrint_' + node.name + '_output',
                                 inputs = [new_node_output],
                                 outputs = [node.outputs[0]])

        node.outputs[0] = new_node_output

        graph.nodes.append(new_print_node)
        graph.cleanup().toposort()

    return graph


@contextagnostic
class DebugPrintPass(ReplaceSequentialPatternPass):

    def __init__(self, op_regex: str, position = 'before'):

        if op_regex == "":
            raise ValueError('Operator not set!')
        if position not in ['before', 'after']:
            ValueError(f'Invalid position "{position}"!')

        pattern = gs.Graph()
        _input = gs.Variable(name = 'input_0')
        output = pattern.layer(inputs = [_input], outputs = ['output0'], op = op_regex)
        pattern.outputs.append(output)
        pattern.inputs = [_input]

        name = "_DEBUG_PRINT_PASS"
        super().__init__(pattern, partial(_print_fun, position = position), name, NonBranchingMatcher(regex_op = True))


def _merge_print_fun(graph: gs.Graph, match: Match, name: str):
    matched_nodes = [m for k, m in match.nodes_map.items()]
    d1 = matched_nodes[0]
    d2 = matched_nodes[1]

    _inputs = list(d1.inputs)
    _outputs = list(d2.outputs)

    new_print_node = gs.Node(op = 'DebugPrint', name = name)
    graph.replace_insert_node(_inputs, _outputs, new_print_node)

    graph.cleanup().toposort()
    return graph


@contextagnostic
class DebugPrintMergePass(ReplaceSequentialPatternPass):

    def __init__(self):
        graph = gs.Graph()
        _input = gs.Variable(name = 'input_1')
        output = graph.layer(inputs = [_input], outputs = ['d1_out'], op = 'DebugPrint', name = 'd1')
        output = graph.layer(inputs = output, outputs = ['d2_out'], op = 'DebugPrint', name = 'd2')
        graph.outputs.append(output)
        graph.inputs.append(_input)

        name = "_MERGE_DEBUG_PRINT_PASS"
        super().__init__(graph, _merge_print_fun, name)
