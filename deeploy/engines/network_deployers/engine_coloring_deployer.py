# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy.common.network_deployers.network_deployer_wrapper import NetworkDeployerWrapper
from deeploy.data_types.abstract import Pointer
from deeploy.engines.optimization_passes.topology_optimization_passes.engine_coloring_passes import \
    EngineColoringPass, EngineMapper
from deeploy.ir.context import Schedule
from deeploy.ir.deployment import DeploymentEngine, DeploymentPlatform, NetworkDeployer
from deeploy.ir.optimizers import TopologyOptimizer


class EngineColoringDeployer(NetworkDeployer):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable[[gs.Graph], Schedule] = lambda graph: list(graph.nodes),
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = True,
                 deeploy_state_dir: str = "DeeployState",
                 engine_mapper_cls: type[EngineMapper] = EngineMapper):
        super().__init__(graph, deployment_platform, input_types, lowering_optimizer, scheduler, name,
                         default_channels_first, deeploy_state_dir)
        self._init_engine_coloring_deployer(engine_mapper_cls)

    def _init_engine_coloring_deployer(self, engine_mapper_cls: type[EngineMapper]):
        self.engine_dict = {engine.name: engine for engine in self.platform.engines}
        engine_mapper = engine_mapper_cls(self.engine_dict)
        engine_coloring_pass = EngineColoringPass(engine_mapper)
        lowering_passes = [engine_coloring_pass]
        for _pass in self.lowering_optimizer.passes:
            lowering_passes.append(_pass)
            lowering_passes.append(engine_coloring_pass)
        self.lowering_optimizer.passes = lowering_passes

    def lower(self, graph: gs.Graph) -> gs.Graph:
        graph = super().lower(graph)
        uncolored_nodes = [node for node in graph.nodes if "engine" not in node.attrs]
        uncolored_operations = set(node.op for node in uncolored_nodes)
        assert len(
            uncolored_nodes
        ) == 0, f"Missing engine color for nodes {[node.name for node in uncolored_nodes]} with operations {uncolored_operations}"
        return graph

    def _select_engine(self, node: gs.Node) -> DeploymentEngine:
        assert "engine" in node.attrs, f"Node {node.name} doesn't have an engine color."
        engine_name = node.attrs["engine"]
        assert isinstance(engine_name, str) and engine_name in self.engine_dict, \
            f"Node {node.name} has an invalid engine {engine_name} assigned."
        engine = self.engine_dict[engine_name]
        assert node.op in engine.mapping, f"No mapping found for {node.op} in engine {engine.name}"
        return engine


class EngineColoringDeployerWrapper(EngineColoringDeployer, NetworkDeployerWrapper):

    def __init__(self, deployer: NetworkDeployer, engine_mapper_cls: type[EngineMapper] = EngineMapper) -> None:
        NetworkDeployerWrapper.__init__(self, deployer)
        self._init_engine_coloring_deployer(engine_mapper_cls)
