# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import os

import onnx
import onnx_graphsurgeon as gs
from test_utils.graph_coloring import graph_coloring

from deeploy.ComponentGraph import extractComponentGraph, extractComponentsFromComponentGraph

if __name__ == "__main__":
    test_dir = "Tests/Models/WaveFormer"
    colors = ["red", "green", "blue", "yellow"]
    component_color = "red"
    color_attr = "color"
    color_frequency = 10

    model = onnx.load(os.path.join(test_dir, "network.onnx"))
    graph = gs.import_onnx(model).toposort()

    # Color the graph randomly
    graph = graph_coloring(graph, colors = colors, frequency = color_frequency, color_attr = color_attr)

    # Color a few output nodes
    N_OUTPUT_NODES = 5
    first_output_node = graph.outputs[0].inputs[0]
    next_nodes = [first_output_node]
    for i in range(N_OUTPUT_NODES):
        node = next_nodes.pop()
        node.attrs[color_attr] = component_color
        next_nodes += [tensor.inputs[0] for tensor in node.inputs if isinstance(tensor, gs.Variable)]

    # Check that all the nodes have been colored
    for node in graph.nodes:
        assert color_attr in node.attrs

    component_graph = extractComponentGraph(graph, lambda node: node.attrs[color_attr] == component_color)

    model = gs.export_onnx(component_graph)
    onnx.save_model(model, "component_graph.onnx")

    # Check that all the nodes in the components are of the component_color
    for node in component_graph.nodes:
        assert node.attrs[
            color_attr] == component_color, f"Node {node.name} is not of {component_color} but {node.attrs['color']}"

    # Check that all the component_color nodes from the original graph exist in the components
    for node in graph.nodes:
        if node.attrs[color_attr] == component_color:
            assert any(node.name == component_node.name for component_node in component_graph.nodes
                      ), f"Node {node.name} of color {component_color} does not exist in any of the components"

    # Check for duplicates in the inputs
    input_names = [tensor.name for tensor in component_graph.inputs]
    assert len(input_names) == len(set(input_names))

    # Check for duplicates in the outputs
    output_names = [tensor.name for tensor in component_graph.outputs]
    assert len(output_names) == len(set(output_names))

    components = extractComponentsFromComponentGraph(component_graph)

    component_nodes = []
    for component in components:
        component_nodes += list(component.nodes)

    # Check components contain all the nodes from the componentGraph
    for node in component_graph.nodes:
        assert any(node.name == component_node.name
                   for component_node in component_nodes), f"Node {node.name} is not present in any of the components"

    # Check if there are nodes that are in multiple components
    node_names = [node.name for node in component_nodes]
    assert len(node_names) == len(set(node_names))

    print("Test passed")
