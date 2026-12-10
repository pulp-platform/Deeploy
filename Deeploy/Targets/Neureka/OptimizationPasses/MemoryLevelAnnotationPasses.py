# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import SequentialPass
from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryLevel


class AnnotateNeurekaWeightMemoryLevel(SequentialPass):

    def __init__(self, neureka_engine_name: str, weight_memory_level: MemoryLevel):
        self._weight_memory_level = weight_memory_level
        self.neureka_engine_name = neureka_engine_name
        super().__init__()

    def apply(self, ctxt: NetworkContext, graph: gs.Graph) -> tuple[NetworkContext, gs.Graph]:

        def _neureka_weight_buffer_size(buffer: ConstantBuffer) -> int:
            return int(np.prod(buffer.shape))  # Weights are encoded as bytes so no need to check for typeWidth

        weight_memory_occupation = 0

        # Current weight memory occupation
        for buffer in {**ctxt.global_objects, **ctxt.local_objects}.values():
            if hasattr(buffer, "_memoryLevel") and buffer._memoryLevel == self._weight_memory_level.name:
                weight_memory_occupation += _neureka_weight_buffer_size(buffer)

        neureka_nodes = [node for node in graph.nodes if node.attrs["engine"] == self.neureka_engine_name]
        for node in neureka_nodes:
            if node.op in ["Conv", "RequantizedConv"]:

                if not (ctxt.is_local(node.inputs[1].name) or ctxt.is_global(node.inputs[1].name)):
                    continue

                buffer = ctxt.lookup(node.inputs[1].name)
                if weight_memory_occupation + _neureka_weight_buffer_size(buffer) < self._weight_memory_level.size:
                    buffer._memoryLevel = self._weight_memory_level.name
                    weight_memory_occupation += _neureka_weight_buffer_size(buffer)
        return ctxt, graph
