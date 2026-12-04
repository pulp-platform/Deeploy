# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy.abstract_data_types import Pointer
from deeploy.common.network_deployers.sign_prop_deployer import SignPropDeployer
from deeploy.common.optimization_passes.topology_optimization_passes.debug_passes import DebugPrintMergePass
from deeploy.common.optimization_passes.topology_optimization_passes.lowering_optimization_passes import \
    NCHWtoNHWCPass, RemoveGlobalOutputReshapePass, TransposeMatmulInputsPass
from deeploy.deeploy_types import DeploymentPlatform, TopologyOptimizer
from deeploy.targets.generic.topology_optimization_passes.passes import TransposeConstOptPass, TransposeMergePass


class GenericDeployer(SignPropDeployer):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda x: x,
                 name: str = 'DeeployNetwork',
                 default_channels_first = False,
                 deeploy_state_dir: str = "DeeployStateDir",
                 input_offsets: dict[str, int] = {}):

        super().__init__(graph,
                         deployment_platform,
                         input_types,
                         lowering_optimizer,
                         scheduler,
                         name,
                         default_channels_first = default_channels_first,
                         deeploy_state_dir = deeploy_state_dir)

        self.input_offsets = input_offsets

        self.lowering_optimizer.passes += [
            TransposeMatmulInputsPass(),
            NCHWtoNHWCPass(self.default_channels_first),
            TransposeMergePass(),
            TransposeConstOptPass(),
            RemoveGlobalOutputReshapePass(),
            DebugPrintMergePass()
        ]
