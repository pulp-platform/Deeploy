# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy.abstract_data_types import Pointer
from deeploy.common.optimization_passes.topology_optimization_passes.lowering_optimization_passes import \
    PULPNCHWtoNHWCPass
from deeploy.deeploy_types import DeploymentPlatform, TopologyOptimizer
from deeploy.targets.neureka.topology_optimization_passes.passes import ConvEngineDiscolorationPass, \
    NeurekaNCHWtoNHWCPass, NeurekaOptimizationPass
from deeploy.targets.pulpopen.deployer import PULPDeployer


class NeurekaDeployer(PULPDeployer):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda graph: list(graph.nodes),
                 name: str = 'DeeployNetwork',
                 default_channels_first = False,
                 deeploy_state_dir: str = "DeeployStateDir",
                 input_offsets = {}):
        super().__init__(graph, deployment_platform, input_types, lowering_optimizer, scheduler, name,
                         default_channels_first, deeploy_state_dir, input_offsets)

        engine_name = self.platform.engines[0].name
        for idx in range(len(self.lowering_optimizer.passes)):
            if isinstance(self.lowering_optimizer.passes[idx], PULPNCHWtoNHWCPass):
                self.lowering_optimizer.passes[idx] = NeurekaNCHWtoNHWCPass(self.default_channels_first, engine_name)

        self.lowering_optimizer.passes += [
            ConvEngineDiscolorationPass(),
            NeurekaOptimizationPass(self.default_channels_first, "Neureka")
        ]
