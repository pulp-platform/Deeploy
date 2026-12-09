# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import onnx_graphsurgeon as gs

from deeploy.common.network_deployers.network_deployer_wrapper import NetworkDeployerWrapper
from deeploy.common.network_deployers.sign_prop_deployer import SignPropDeployer
from deeploy.data_types.abstract import Pointer
from deeploy.ir.context import NO_VERBOSITY, CodeGenVerbosity, ConstantBuffer, NetworkContext, Schedule, StructBuffer, \
    TransientBuffer, VariableBuffer
from deeploy.ir.deployment import DeploymentEngine, DeploymentPlatform, NetworkDeployer
from deeploy.ir.optimizers import NetworkOptimizationPass, NetworkOptimizer, TopologyOptimizer
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.memory_hierarchy.memory_levels import MemoryHierarchy, MemoryLevel
from deeploy.memory_hierarchy.optimization_passes.memory_level_annotation_passes import AnnotateDefaultMemoryLevel


class MemoryPlatform(DeploymentPlatform):

    def __init__(self, memory_hierarchy: MemoryHierarchy, default_target_memory_level: MemoryLevel,
                 engines: list[DeploymentEngine], variable_buffer: type[VariableBuffer],
                 constant_buffer: type[ConstantBuffer], struct_buffer: type[StructBuffer],
                 transient_buffer: type[TransientBuffer]) -> None:
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
        self.memory_hierarchy = memory_hierarchy
        self.default_target_memory_level = default_target_memory_level

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        _, _, _ = node, tensor_name, ctxt
        return self.default_target_memory_level.name


class DeploymentPlatformWrapper(DeploymentPlatform):

    def __init__(self, platform: DeploymentPlatform):
        super().__setattr__("_innerObject", platform)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._innerObject, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if hasattr(self._innerObject, name):
            setattr(self._innerObject, name, value)
        else:
            super().__setattr__(name, value)


class MemoryPlatformWrapper(DeploymentPlatformWrapper):

    def __init__(self, platform: DeploymentPlatform, memory_hierarchy: MemoryHierarchy,
                 default_target_memory_level: MemoryLevel):
        super().__init__(platform)
        self.memory_hierarchy = memory_hierarchy
        self.default_target_memory_level = default_target_memory_level

    def get_target_memory_level(self, node: gs.Node, tensor_name: str, ctxt: NetworkContext) -> str:
        _, _, _ = node, tensor_name, ctxt
        return self.default_target_memory_level.name


class TargetMemoryLevelMapping:

    def __init__(self, graph: gs.Graph, platform: MemoryPlatform | MemoryPlatformWrapper, ctxt: NetworkContext) -> None:
        mapping: dict[tuple[str, str], str] = {}
        for node in graph.nodes:
            for tensor in node.inputs + node.outputs:
                mapping[node.name, tensor.name] = platform.get_target_memory_level(node, tensor.name, ctxt)
        self._mapping = MappingProxyType(mapping)

    def lookup(self, node_name: str, tensor_name: str) -> str:
        return self._mapping[node_name, tensor_name]


class MemorySummaryMixin:

    def _print_memory_summary(self):
        log.info("")
        log.info("Memory Usage Report:")
        log.info(f"  {'Level':<14} {'Capacity (bytes)':>10} {'Total':>10} (    Static + Dynamic   ) (Usage )")
        log.info("  " + "-" * 78)

        for level, dynamic_size in self.worst_case_buffer_size.items():
            static_size = 0
            for _buffer in self.ctxt.global_objects.values():
                # We do not count structs for now, since they are not properly modeled
                if isinstance(_buffer, ConstantBuffer) and getattr(_buffer, "_deploy", False):
                    if (hasattr(_buffer, "_memoryLevel") and _buffer._memoryLevel == level) or level in ("None", None):
                        static_size += _buffer.size_in_bytes

            total = static_size + dynamic_size
            mem_levels = self.platform.memory_hierarchy.memory_levels
            mem_level = mem_levels.get(level, None)
            if mem_level is None or getattr(mem_level, "size", None) is None:
                log.info(f"  {str(level):<20} {'N/A':>10} {total:10,d} "
                         f"({static_size:10,d} + {dynamic_size:10,d}) "
                         f"({'N/A':>5})")
            else:
                capacity = mem_level.size
                log.info(f"  {str(level):<20} {capacity:10,} {total:10,d} "
                         f"({static_size:10,d} + {dynamic_size:10,d}) "
                         f"({total / capacity * 100:5.1f}%)")


class MemoryLevelAwareDeployer(NetworkDeployer, MemorySummaryMixin):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: MemoryPlatform | MemoryPlatformWrapper,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable[[gs.Graph], Schedule] = lambda graph: list(graph.nodes),
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = True,
                 deeploy_state_dir: str = "DeeployState",
                 memory_level_annotation_passes: list[NetworkOptimizationPass] | None = None):
        super().__init__(graph, deployment_platform, input_types, lowering_optimizer, scheduler, name,
                         default_channels_first, deeploy_state_dir)
        if not memory_level_annotation_passes:
            memory_level_annotation_passes = [AnnotateDefaultMemoryLevel(self.platform.memory_hierarchy)]
        self.memory_level_annotation_optimizer = NetworkOptimizer(memory_level_annotation_passes)

    def get_target_memory_level_mapping(self) -> TargetMemoryLevelMapping:
        assert isinstance(self.platform, (MemoryPlatform, MemoryPlatformWrapper)), \
            f"Platform should be a MemoryPlatform or MemoryPlatformWrapper! Got {type(self.platform).__name__}"
        return TargetMemoryLevelMapping(self.graph, self.platform, self.ctxt)

    def bind(self):
        log.info("- Perform Memory Level Annotation")
        # LMACAN: Annotate before bind because during binding (specifically alignToContext) templates
        #         may expect the memoryLevel annotation already.
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        ret = super().bind()
        if not ret:
            return False

        # SCHEREMO: There might be hoisting; reassign memoryLevel preferences
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        return ret

    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)
        super().code_transform(verbose)


class MemoryLevelAwareSignPropDeployer(SignPropDeployer, MemorySummaryMixin):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: MemoryPlatform | MemoryPlatformWrapper,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda x: x,
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = True,
                 deeploy_state_dir: str = "DeeployState",
                 input_offsets: dict[str, int] = {},
                 memory_level_annotation_passes: list[NetworkOptimizationPass] | None = None):
        super().__init__(graph, deployment_platform, input_types, lowering_optimizer, scheduler, name,
                         default_channels_first, deeploy_state_dir, input_offsets)
        if not memory_level_annotation_passes:
            memory_level_annotation_passes = [AnnotateDefaultMemoryLevel(self.platform.memory_hierarchy)]
        self.memory_level_annotation_optimizer = NetworkOptimizer(memory_level_annotation_passes)

    def get_target_memory_level_mapping(self) -> TargetMemoryLevelMapping:
        assert isinstance(self.platform, (MemoryPlatform, MemoryPlatformWrapper)), \
            f"Platform should be a MemoryPlatform or MemoryPlatformWrapper! Got {type(self.platform).__name__}"
        return TargetMemoryLevelMapping(self.graph, self.platform, self.ctxt)

    def bind(self):
        log.info("- Perform Memory Level Annotation")
        # LMACAN: Annotate before bind because during binding (specifically alignToContext) templates
        #         may expect the memoryLevel annotation already.
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        ret = super().bind()
        if not ret:
            return False

        # SCHEREMO: There might be hoisting; reassign memoryLevel preferences
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        return ret

    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)
        super().code_transform(verbose)


class MemoryDeployerWrapper(NetworkDeployerWrapper, MemorySummaryMixin):

    def __init__(self,
                 deployer: NetworkDeployer,
                 memory_level_annotation_passes: list[NetworkOptimizationPass] | None = None):
        super().__init__(deployer)
        assert isinstance(deployer.platform, (MemoryPlatform, MemoryPlatformWrapper)), \
            f"Platform should be a MemoryPlatform or MemoryPlatformWrapper! Got {type(deployer.platform).__name__}"
        if not memory_level_annotation_passes:
            memory_level_annotation_passes = [AnnotateDefaultMemoryLevel(self.platform.memory_hierarchy)]
        self.memory_level_annotation_optimizer = NetworkOptimizer(memory_level_annotation_passes)

    def get_target_memory_level_mapping(self) -> TargetMemoryLevelMapping:
        assert isinstance(self.platform, (MemoryPlatform, MemoryPlatformWrapper)), \
            f"Platform should be a MemoryPlatform or MemoryPlatformWrapper! Got {type(self.platform).__name__}"
        return TargetMemoryLevelMapping(self.graph, self.platform, self.ctxt)

    def bind(self):
        log.info("- Perform Memory Level Annotation")
        # LMACAN: Annotate before bind because during binding (specifically alignToContext) templates
        #         may expect the memoryLevel annotation already.
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        ret = super().bind()
        if not ret:
            return False

        # SCHEREMO: There might be hoisting; reassign memoryLevel preferences
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)

        return ret

    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
        self.ctxt, self.graph = self.memory_level_annotation_optimizer.optimize(self.ctxt, self.graph)
        super().code_transform(verbose)
