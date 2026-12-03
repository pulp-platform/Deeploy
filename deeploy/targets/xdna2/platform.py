# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NetworkContext, NodeMapper, \
    NodeTemplate, StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.memory_hierarchy.memory_levels import MemoryHierarchy, MemoryLevel
from deeploy.memory_hierarchy.network_deployers.memory_level_deployer import MemoryPlatform, MemoryPlatformWrapper
from deeploy.targets.generic.layers import AddLayer
from deeploy.targets.generic.parsers import AddParser
from deeploy.targets.generic.templates import allocate_template, free_template
from deeploy.targets.xdna2.bindings import xdna2_add_bindings
from deeploy.targets.xdna2.tiler import xdna2_add_tiling_ready_bindings

# Standard mapper for non-tiled deployment
xdna2_add_mapper = NodeMapper(AddParser(), xdna2_add_bindings)

# Tiling-ready mapper for tiled deployment
xdna2_add_tilable_mapper = NodeMapper(AddParser(), xdna2_add_tiling_ready_bindings)

xdna2_tiling_mapping = {
    'Add': AddLayer([xdna2_add_tilable_mapper]),
}

# Buffer classes reuse Generic templates since XDNA2Deployer manages its own
# output format (MLIR + test headers) and these templates are never rendered.


class XDNA2VariableBuffer(VariableBuffer):
    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class XDNA2TransientBuffer(TransientBuffer):
    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class XDNA2ConstantBuffer(ConstantBuffer):
    init_template = allocate_template.reference_global_init_template
    alloc_template = allocate_template.reference_global_allocate_template
    dealloc_template = free_template.reference_global_template


class XDNA2StructBuffer(StructBuffer):
    init_template = allocate_template.reference_struct_init_template
    alloc_template = allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


# No topology optimization passes needed for the initial Add-only platform.
xdna2_optimizer = TopologyOptimizer([], name = "XDNA2Optimizer")


class XDNA2Engine(DeploymentEngine):

    def __init__(self,
                 name: str = "XDNA2",
                 mapping = xdna2_tiling_mapping,
                 init_code: str = "",
                 include_list = None) -> None:
        if include_list is None:
            include_list = []
        super().__init__(name, mapping, init_code, include_list)


class XDNA2AIECoreEngine(DeploymentEngine):
    """AIE core execution engine with L1 local memory as preferred memory level.

    The AIE core has 8KB of local memory (L1) for temporary buffers and computation.
    Data is transferred from L3 (shared memory) to L1 as needed.
    """

    def __init__(self,
                 name: str = "XDNA2_AIE_Core",
                 mapping = xdna2_tiling_mapping,
                 init_code: str = "",
                 include_list = None,
                 preferred_memory_level: str = "L1") -> None:
        if include_list is None:
            include_list = []
        super().__init__(name, mapping, init_code, include_list)
        self.preferred_memory_level = preferred_memory_level


class XDNA2Platform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = XDNA2VariableBuffer,
                 constant_buffer = XDNA2ConstantBuffer,
                 struct_buffer = XDNA2StructBuffer,
                 transient_buffer = XDNA2TransientBuffer):
        if engines is None:
            engines = [XDNA2Engine()]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)


class MemoryXDNA2Platform(MemoryPlatform):
    """XDNA2 platform with memory hierarchy support for tiling.

    Defines the memory hierarchy:
    - L1: 8KB per AIE core (local memory)
    - L3: Shared memory for entire AIE array
    """

    def __init__(self,
                 memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel,
                 engines = None,
                 variable_buffer = XDNA2VariableBuffer,
                 constant_buffer = XDNA2ConstantBuffer,
                 struct_buffer = XDNA2StructBuffer,
                 transient_buffer = XDNA2TransientBuffer) -> None:
        if engines is None:
            engines = [XDNA2AIECoreEngine()]
        super().__init__(memory_hierarchy, default_target_memory_level, engines, variable_buffer, constant_buffer,
                         struct_buffer, transient_buffer)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        """Get the target memory level for a tensor in a given node.

        For XDNA2, if the node is marked to run on AIE core engine, return L1 (preferred level).
        Otherwise use the default target memory level (typically L3).
        """
        # Check if node has an engine assignment
        if hasattr(node, '_engine_assignment'):
            engine = node._engine_assignment
            if isinstance(engine, XDNA2AIECoreEngine) and hasattr(engine, 'preferred_memory_level'):
                return engine.preferred_memory_level

        return self.default_target_memory_level.name


class MemoryXDNA2PlatformWrapper(MemoryPlatformWrapper):
    """Wrapper for XDNA2Platform with memory-level support."""

    def __init__(self, platform: XDNA2Platform, memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel):
        assert isinstance(platform, XDNA2Platform), \
            f"Given platform is not an instance of XDNA2Platform. Platform type: {type(platform).__name__}"
        super().__init__(platform, memory_hierarchy, default_target_memory_level)

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        """Get the target memory level for a tensor in a given node."""
        if hasattr(node, '_engine_assignment'):
            engine = node._engine_assignment
            if isinstance(engine, XDNA2AIECoreEngine) and hasattr(engine, 'preferred_memory_level'):
                return engine.preferred_memory_level

        return self.default_target_memory_level.name
