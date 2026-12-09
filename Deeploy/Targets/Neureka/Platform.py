# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    RequantizedGemmToPwPass
from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, NodeTemplate, TopologyOptimizer
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.Targets.Neureka.Engine import NeurekaEngine
from Deeploy.Targets.Neureka.Templates.AllocateTemplate import neurekaGenericGlobalInitTemplate
from Deeploy.Targets.PULPOpen.Platform import MemoryPULPPlatform, MemoryPULPPlatformWrapper, PULPClusterEngine, \
    PULPOptimizer, PULPPlatform, PULPStructBuffer, PULPTransientBuffer, PULPVariableBuffer

NeurekaOptimizer = TopologyOptimizer([
    *PULPOptimizer.passes,
    RequantizedGemmToPwPass(),
], name = "NeurekaOptimizer")


class NeurekaConstantBuffer(ConstantBuffer):

    initTemplate = neurekaGenericGlobalInitTemplate
    allocTemplate = NodeTemplate("")
    deallocTemplate = NodeTemplate("")

    def _bufferRepresentation(self):
        operatorRepresentation = super()._bufferRepresentation()
        operatorRepresentation["_memoryLevel"] = getattr(self, "_memoryLevel", None)
        return operatorRepresentation


class NeurekaPlatform(PULPPlatform):

    def __init__(self,
                 engines = None,
                 variableBuffer = PULPVariableBuffer,
                 constantBuffer = NeurekaConstantBuffer,
                 structBuffer = PULPStructBuffer,
                 transientBuffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [NeurekaEngine("Neureka"), PULPClusterEngine("PULPCluster")]
        super().__init__(engines, variableBuffer, constantBuffer, structBuffer, transientBuffer)


class MemoryNeurekaPlatform(MemoryPULPPlatform):

    def __init__(self,
                 memoryHierarchy: MemoryHierarchy,
                 defaultTargetMemoryLevel: MemoryLevel,
                 weightMemoryLevel: Optional[MemoryLevel] = None,
                 engines = None,
                 variableBuffer = PULPVariableBuffer,
                 constantBuffer = NeurekaConstantBuffer,
                 structBuffer = PULPStructBuffer,
                 transientBuffer = PULPTransientBuffer) -> None:
        if engines is None:
            engines = [NeurekaEngine("Neureka"), PULPClusterEngine("PULPCluster")]
        super().__init__(memoryHierarchy, defaultTargetMemoryLevel, engines, variableBuffer, constantBuffer,
                         structBuffer, transientBuffer)
        self.weightMemoryLevel = weightMemoryLevel

    def getTargetMemoryLevel(self, node: gs.Node, tensorName: str, ctxt: NetworkContext) -> str:
        if self.weightMemoryLevel is not None and ctxt.lookup(tensorName)._memoryLevel == self.weightMemoryLevel.name:
            return self.weightMemoryLevel.name
        return super().getTargetMemoryLevel(node, tensorName, ctxt)


class MemoryNeurekaPlatformWrapper(MemoryPULPPlatformWrapper):

    def __init__(self,
                 platform: NeurekaPlatform,
                 memoryHierarchy: MemoryHierarchy,
                 defaultTargetMemoryLevel: MemoryLevel,
                 weightMemoryLevel: Optional[MemoryLevel] = None):
        assert isinstance(platform, NeurekaPlatform), \
        f"Given platform is not an instance of NeurekaPlatform. Platform type: {type(platform).__name__}"
        super().__init__(platform, memoryHierarchy, defaultTargetMemoryLevel)
        self.weightMemoryLevel = weightMemoryLevel

    def getTargetMemoryLevel(self, node: gs.Node, tensorName: str, ctxt: NetworkContext) -> str:
        if self.weightMemoryLevel is not None and ctxt.lookup(tensorName)._memoryLevel == self.weightMemoryLevel.name:
            return self.weightMemoryLevel.name
        return super().getTargetMemoryLevel(node, tensorName, ctxt)
