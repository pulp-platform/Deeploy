# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import SequentialPass
from Deeploy.DeeployTypes import NetworkContext, VariableBuffer
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy


class AnnotateDefaultMemoryLevel(SequentialPass):

    def __init__(self, memory_hierarchy: MemoryHierarchy):
        super().__init__()
        self.memory_hierarchy = memory_hierarchy

    def apply(self, ctxt: NetworkContext, graph: gs.Graph) -> tuple[NetworkContext, gs.Graph]:
        for _buffer in {**ctxt.local_objects, **ctxt.global_objects}.values():
            if not hasattr(_buffer, "_memoryLevel"):
                _buffer._memoryLevel = self.memory_hierarchy.get_default_memory_level().name
        return ctxt, graph


class AnnotateIOMemoryLevel(SequentialPass):

    def __init__(self, io_level: str):
        super().__init__()
        self.io_level = io_level

    def apply(self, ctxt: NetworkContext, graph: gs.Graph) -> tuple[NetworkContext, gs.Graph]:
        buffers = []

        def global_buffers(tensors: list[gs.Tensor]) -> list[VariableBuffer]:
            return [ctxt.global_objects[tensor.name] for tensor in tensors if tensor.name in ctxt.global_objects.keys()]

        input_buffers = global_buffers(graph.inputs)
        buffers += filter(lambda _buffer: isinstance(_buffer, ctxt.variable_buffer_cls) and len(_buffer._users) > 0,
                          input_buffers)

        output_buffers = global_buffers(graph.outputs)
        buffers += filter(lambda _buffer: isinstance(_buffer, ctxt.variable_buffer_cls), output_buffers)

        for _buffer in buffers:
            _buffer._memoryLevel = self.io_level

        return ctxt, graph
