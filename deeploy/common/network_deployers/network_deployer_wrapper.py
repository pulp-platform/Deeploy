# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs

from deeploy.ir.context import NO_VERBOSITY, CodeGenVerbosity, NetworkContext
from deeploy.ir.deployment import DeploymentEngine, NetworkDeployer


class NetworkDeployerWrapper(NetworkDeployer):

    def __init__(self, deployer: NetworkDeployer):
        self.__dict__["_innerObject"] = deployer

    def __getattr__(self, name):
        return getattr(self._innerObject, name)

    def __setattr__(self, name, value):
        if hasattr(self._innerObject, name):
            setattr(self._innerObject, name, value)
        else:
            super().__setattr__(name, value)

    """ Class attributes
    Class attributes don't get caught by __getattr__ method so we have to explicitly override them
    """

    @property
    def parsed(self):
        return self._innerObject.parsed

    @property
    def bound(self):
        return self._innerObject.bound

    @property
    def transformed(self):
        return self._innerObject.transformed

    @property
    def prepared(self):
        return self._innerObject.prepared

    """ Extension augmented methods
    Extensions augment methods and to preserve these augmentations, we have to call the innerObjects method instead of just using the inherited one.
    """

    # SignPropDeployer augment
    def _create_io_bindings(self, ctxt: NetworkContext, graph: gs.Graph):
        return self._innerObject._create_io_bindings(ctxt, graph)

    # MemoryAwareDeployer, TilerAwareDeployer, and PULPDeployer augments
    def bind(self) -> bool:
        return self._innerObject.bind()

    # MemoryAwareDeployer augment
    def lower(self, graph: gs.Graph) -> gs.Graph:
        return self._innerObject.lower(graph)

    # MemoryAwareDeployer augment
    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
        return self._innerObject.code_transform(verbose)

    # PULPDeployer augment
    def generate_buffer_allocation_code(self) -> str:
        return self._innerObject.generate_buffer_allocation_code()

    # MultiEngineDeployer augment
    def _select_engine(self, node: gs.Node) -> DeploymentEngine:
        return self._innerObject._select_engine(node)

    def _print_memory_summary(self):
        return self._innerObject._print_memory_summary()

    def _print_input_output_summary(self):
        return self._innerObject._print_input_output_summary()
