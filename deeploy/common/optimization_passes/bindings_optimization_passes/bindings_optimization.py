# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy.deeploy_types import NetworkContext, ONNXLayer


class BindingOptimizationPass():

    def apply(self, ctxt: NetworkContext, graph: gs.Graph,
              layer_binding: dict[str, ONNXLayer]) -> tuple[NetworkContext, dict[str, ONNXLayer]]:
        return ctxt, layer_binding


class BindingOptimizer():

    def optimize(self, ctxt: NetworkContext, graph: gs.Graph,
                 layer_binding: dict[str, ONNXLayer]) -> tuple[NetworkContext, dict[str, ONNXLayer]]:
        new_layer_binding = layer_binding.copy()
        for _pass in self.passes:
            ctxt, new_layer_binding = _pass.apply(ctxt, graph, new_layer_binding)
            assert new_layer_binding.keys() == layer_binding.keys(), "BindingOptimizationPass removed bindings!"
        return ctxt, layer_binding
