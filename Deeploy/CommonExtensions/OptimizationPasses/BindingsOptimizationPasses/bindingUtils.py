# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Any

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import MemoryManagementGeneration, \
    MemoryPassthroughGeneration
from Deeploy.DeeployTypes import CodeTransformation, NetworkContext, NodeTemplate, ONNXLayer
from Deeploy.TilingExtension.UntiledTileConstraint import UntiledTileConstraint

_bypass_node_template = NodeTemplate("""
// BYPASSED (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE ${data_out} = ${data_in};
""")


def bypass_node(ctxt: NetworkContext, layer_binding: dict[str, ONNXLayer],
                node: gs.Node) -> tuple[NetworkContext, dict[str, ONNXLayer]]:

    assert len(node.inputs) == 1 and len(node.outputs) == 1, "Can only bypass nodes with single input and output!"

    # bypassedOutput = ctxt.lookup(node.outputs[0].name)
    # bypassedOutput._deploy = False

    for binding in layer_binding[node.name].mapper.bindings:
        binding.template = copy.deepcopy(_bypass_node_template)
        binding.template.tileConstraint = UntiledTileConstraint()

        passes = []
        for transformation_pass in binding.code_transformer.passes:
            if isinstance(transformation_pass, MemoryManagementGeneration):
                passes.append(MemoryPassthroughGeneration(transformation_pass.regex))

        binding.code_transformer = CodeTransformation(passes)

    return ctxt, layer_binding


def edit_attribute(layer_binding: dict[str, ONNXLayer], node: gs.Node, attr_name: str, attr_value: list[Any] | Any):
    node_name = node.name
    op_repr = layer_binding[node_name].mapper.parser.op_repr
    op_repr[attr_name] = attr_value

    if isinstance(attr_value, list):
        node.attrs[attr_name] = np.array(attr_value)
    else:
        node.attrs[attr_name] = np.array([attr_value])
