# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from Deeploy.CommonExtensions.OptimizationPasses.Matchers import Match, SubgraphMatcher
from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import ReplaceSequentialPatternPass, contextagnostic
from Deeploy.DeeployTypes import DeploymentEngine, TopologyOptimizationPass


class EngineMapper:

    def __init__(self, engine_dict: dict[str, DeploymentEngine]) -> None:
        self.engine_dict = engine_dict

    # Override for a different allocation strategy
    def map_node_to_engine(self, node: gs.Node, graph: gs.Graph) -> DeploymentEngine | None:
        _ = graph
        for engine in self.engine_dict.values():
            if engine.can_execute(node):
                return engine
        return None


class EngineColoringPass(TopologyOptimizationPass):

    def __init__(self, engine_mapper: EngineMapper):
        super().__init__()
        self.engine_mapper = engine_mapper

    def apply(self, graph: gs.Graph) -> tuple[gs.Graph]:
        for node in filter(lambda node: "engine" not in node.attrs, graph.nodes):
            engine = self.engine_mapper.map_node_to_engine(node, graph)
            if engine is not None:
                node.attrs["engine"] = engine.name
        return graph


def _engine_discoloration_fun(graph: gs.Graph, match: Match, name: str):
    _ = name
    colored_matched_nodes = filter(lambda node: "engine" in node.attrs, match.nodes_map.values())
    for node in colored_matched_nodes:
        del node.attrs["engine"]
    return graph


@contextagnostic
class EngineDiscolorationPass(ReplaceSequentialPatternPass):

    def __init__(self, pattern: gs.Graph, name: str, matcher: SubgraphMatcher | None = None, **kwargs):
        super().__init__(pattern, _engine_discoloration_fun, name, matcher, **kwargs)
