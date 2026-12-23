# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy import DeploymentPlatform, SignPropDeployer, TopologyOptimizer
from deeploy.data_types import Pointer
from deeploy.stdlib.passes import DebugPrintMergePass, NCHWtoNHWCPass, TransposeConstOptPass, \
    TransposeMatmulInputsPass, TransposeMergePass


class MemPoolDeployer(SignPropDeployer):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda x: x,
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = True,
                 deeploy_state_dir: str = "DeeployState",
                 input_offsets: dict[str, int] = {}):
        super().__init__(graph, deployment_platform, input_types, lowering_optimizer, scheduler, name,
                         default_channels_first, deeploy_state_dir)

        self.input_offsets = input_offsets
        self.entry_point_parameters = ("__attribute__((unused)) uint32_t core_id, "
                                       "__attribute__((unused)) uint32_t numThreads")
        self.file_scope_buffers = True

        self.lowering_optimizer.passes += [
            TransposeMatmulInputsPass(),
            NCHWtoNHWCPass(self.default_channels_first),
            TransposeMergePass(),
            TransposeConstOptPass(),
            DebugPrintMergePass()
        ]
