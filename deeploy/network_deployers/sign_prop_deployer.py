# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import onnx_graphsurgeon as gs

from deeploy.data_types.abstract import Pointer
from deeploy.ir.deployment import DeploymentPlatform, NetworkDeployer
from deeploy.ir.optimizers import TopologyOptimizer
from deeploy.logging import DEFAULT_LOGGER as log


class SignPropDeployer(NetworkDeployer):

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda x: x,
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = True,
                 deeploy_state_dir: str = "DeeployState",
                 input_offsets: dict[str, int] | None = None):
        super().__init__(graph, deployment_platform, input_types, lowering_optimizer, scheduler, name,
                         default_channels_first, deeploy_state_dir)

        if not input_offsets:
            input_offsets = {key: 0 for key in input_types.keys()}

        self.input_offsets = input_offsets

    def _create_io_bindings(self, ctxt, graph):
        ctxt = super()._create_io_bindings(ctxt, graph)
        for node in graph.inputs:
            data_name = node.name
            nb = ctxt.lookup(data_name)
            data_type = self.input_types[data_name]
            nb._signed = (self.input_offsets[data_name] == 0)
            nb.n_levels = (2**data_type.referenced_type.type_width)

        return ctxt

    def _print_input_output_summary(self):
        log.info('Input:')
        for buf in self.inputs():
            log.info(
                f" - '{buf.name}': Type: {buf._type.referenced_type.type_name}, nLevels: {buf.n_levels}, Signed: {buf._signed}, Offset: {self.input_offsets[buf.name]}"
            )

        log.info('Output:')
        for buf in self.outputs():
            log.info(
                f" - '{buf.name}': Type: {buf._type.referenced_type.type_name}, nLevels: {buf.n_levels}, Signed: {buf._signed}"
            )
