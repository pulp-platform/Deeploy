# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import os

import onnx
import onnx_graphsurgeon as gs
from test_utils.graph_coloring import graph_coloring
from test_utils.graph_debug import graph_diff

from deeploy.deeploy_types import TopologyOptimizationPass, TopologyOptimizer
from deeploy.DeploymentEngine import EngineAwareOptimizerWrapper
from deeploy.OptimizationPasses.TopologyOptimizationPasses.BasicPasses import IntegerDivRequantMergePass, \
    MergeConstAddAndRequantPass, TransposeConstOptPass, TransposeMergePass, iGELURequantMergePass
from deeploy.OptimizationPasses.TopologyOptimizationPasses.CMSISPasses import ConvRequantMergePass, \
    GEMMRequantMergePass, LinearAttentionAlignmentPass, MatMulRequantMergePass, MHSAAlignmentPass
from deeploy.OptimizationPasses.TopologyOptimizationPasses.DebugPasses import DebugPrintMergePass
from deeploy.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import NCHWtoNHWCPass, \
    TransposeMatmulInputsPass
from deeploy.OptimizationPasses.TopologyOptimizationPasses.PULPPasses import PULPConvRequantMergePass


def _test_partial_coloring():
    test_dir = "Tests/Models/CNN_Linear2"

    model = onnx.load(os.path.join(test_dir, "network.onnx"))
    graph = gs.import_onnx(model).toposort()

    graph = graph_coloring(graph, ["mockedEngine0", "mockedEngine1"], frequency = [3, 20], color_attr = "engine")

    original_optimizer = TopologyOptimizer([])
    optimizer = EngineAwareOptimizerWrapper(original_optimizer, engine_name = "mockedEngine0")

    assert id(original_optimizer.passes) == id(
        optimizer.passes), "The wrapped optimizer does not expose original optimizers passes attribute."

    assert len(original_optimizer.passes) == 0
    optimizer.passes = [PULPConvRequantMergePass()]
    assert len(
        original_optimizer.passes) == 1, "Wrapped optimizer does not modify the original optimizers passes attribute."

    graph = optimizer.optimize(graph)
    graph = graph.cleanup().toposort()

    assert graph.nodes[
        0].op == "RequantizedConv", f"First 2 nodes should have been replaced with the RequantizedConv node. Got {graph.nodes[0].op}"

    non_optimized = [2, 5, 8]
    for i in non_optimized:
        assert graph.nodes[i].op == "Conv" and graph.nodes[
            i +
            1].op == "RequantShift", f"Nodes outside of the subgraph shouldn't have been optimized. Failed on nodes {i}:{graph.nodes[i].op} and {i+1}:{graph.nodes[i+1].op}"


def _test_pass(_pass: TopologyOptimizationPass, graph: gs.Graph, engine_name: str) -> gs.Graph:
    # Mock Engine
    engine_name = "mockEngine"

    # Mock coloring
    for node in graph.nodes:
        node.attrs["engine"] = engine_name

    topology_optimizer = TopologyOptimizer([_pass])
    engine_optimizer = EngineAwareOptimizerWrapper(topology_optimizer, engine_name)

    topology_optimized_graph = topology_optimizer.optimize(graph.copy())

    # Mock recoloring
    for node in topology_optimized_graph.nodes:
        node.attrs["engine"] = engine_name

    engine_optimized_graph = engine_optimizer.optimize(graph.copy())

    diff_tree = graph_diff(topology_optimized_graph, engine_optimized_graph)
    assert diff_tree.root is None, f"Failed at pass {type(_pass).__name__}\n{diff_tree.message}"

    return topology_optimized_graph


def _test_passes():
    test_dir = "Tests/Models/CNN_Linear2"
    model = onnx.load(os.path.join(test_dir, "network.onnx"))
    graph = gs.import_onnx(model).toposort()
    passes = [
        IntegerDivRequantMergePass(),
        iGELURequantMergePass(),
        LinearAttentionAlignmentPass(),
        MHSAAlignmentPass(),
        MergeConstAddAndRequantPass(),
        ConvRequantMergePass(),
        GEMMRequantMergePass(),
        MatMulRequantMergePass(),
        TransposeMatmulInputsPass(),
        NCHWtoNHWCPass(False),
        TransposeMergePass(),
        TransposeConstOptPass(),
        DebugPrintMergePass()
    ]

    for _pass in passes:
        graph = _test_pass(_pass, graph, "mockEngine")


if __name__ == "__main__":
    _test_partial_coloring()
    _test_passes()
    print("Test passed")
