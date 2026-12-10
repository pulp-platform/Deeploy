# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    RequantizedGemmToPwPass
from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, NodeTemplate, TopologyOptimizer
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.Targets.Neureka.Engine import NeurekaEngine
from Deeploy.Targets.Neureka.Templates.AllocateTemplate import neureka_generic_global_init_template
from Deeploy.Targets.PULPOpen.Platform import MemoryPULPPlatform, MemoryPULPPlatformWrapper, PULPClusterEngine, \
    PULPPlatform, PULPStructBuffer, PULPTransientBuffer, PULPVariableBuffer, pulp_optimizer

neureka_optimizer = TopologyOptimizer([
    *pulp_optimizer.passes,
    RequantizedGemmToPwPass(),
], name = "NeurekaOptimizer")


class NeurekaConstantBuffer(ConstantBuffer):

    init_template = neureka_generic_global_init_template
    alloc_template = NodeTemplate("")
    dealloc_template = NodeTemplate("")

    def _buffer_representation(self):
        op_repr = super()._buffer_representation()
        op_repr["_memoryLevel"] = getattr(self, "_memoryLevel", None)
        return op_repr


class NeurekaPlatform(PULPPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = NeurekaConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [NeurekaEngine("Neureka"), PULPClusterEngine("PULPCluster")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)


class MemoryNeurekaPlatform(MemoryPULPPlatform):

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 weight_memory_level: MemoryLevel | None = None,
                 engines = None,
                 variable_buffer = PULPVariableBuffer,
                 constant_buffer = NeurekaConstantBuffer,
                 struct_buffer = PULPStructBuffer,
                 transient_buffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [NeurekaEngine("Neureka"), PULPClusterEngine("PULPCluster")]
        super().__init__(memory_hierarchy, default_target_memory_level, engines, variable_buffer, constant_buffer,
                         struct_buffer, transient_buffer)
        self.weight_memory_level = weight_memory_level

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if self.weight_memory_level is not None and ctxt.lookup(
                tensor_name)._memoryLevel == self.weight_memory_level.name:
            return self.weight_memory_level.name
        return super().get_target_memory_level(node, tensor_name, ctxt)


class MemoryNeurekaPlatformWrapper(MemoryPULPPlatformWrapper):

    def __init__(self,
                 platform: NeurekaPlatform,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 weight_memory_level: MemoryLevel | None = None):
        assert isinstance(platform, NeurekaPlatform), \
        f"Given platform is not an instance of NeurekaPlatform. Platform type: {type(platform).__name__}"
        super().__init__(platform, memory_hierarchy, default_target_memory_level)
        self.weight_memory_level = weight_memory_level

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        if self.weight_memory_level is not None and ctxt.lookup(
                tensor_name)._memoryLevel == self.weight_memory_level.name:
            return self.weight_memory_level.name
        return super().get_target_memory_level(node, tensor_name, ctxt)
