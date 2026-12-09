# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time

import onnx_graphsurgeon as gs

from deeploy.ir.context import NetworkContext
from deeploy.logging import DEFAULT_LOGGER as log


class TopologyOptimizationPass():
    """Abstract pass object which modifies an ONNX graph

    """

    def __init__(self):
        pass

    def apply(self, graph: gs.Graph) -> tuple[gs.Graph]:
        """Applies a transformation to a graph

        Parameters
        ----------
        graph : gs.Graph
            The neural network being deployed

        Returns
        -------
        Tuple[gs.Graph]
            A modified version of the neural network graph

        """
        return graph


class TopologyOptimizer():
    """Wrapper object to apply multiple TopologyOptimizationPasses sequentially

    """

    def __init__(self, passes: list[TopologyOptimizationPass], name: str = "TopologyOptimizer"):
        self.name = name
        self.passes = passes

    def optimize(self, graph: gs.Graph) -> tuple[gs.Graph]:
        """Applies passes sequentially

        Parameters
        ----------
        graph : gs.Graph
            Current neural network graph

        Returns
        -------
        Tuple[gs.Graph]
            Modified neural network graph

        """
        for _pass in self.passes:
            start_time = time.perf_counter()
            graph = _pass.apply(graph)
            graph.cleanup().toposort()
            end_time = time.perf_counter()
            log.debug(f" - Applied {_pass.__class__.__name__} ({(end_time - start_time)*1E3:.3f} ms)")
        return graph


class NetworkOptimizationPass(TopologyOptimizationPass):
    """Pass to update the NetworkContext and Neural Network Graph in one go
    """

    def apply(self, ctxt: NetworkContext, graph: gs.Graph) -> tuple[NetworkContext, gs.Graph]:
        """The method to update context and graph

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        graph : gs.Graph
            Current Neural Network graph

        Returns
        -------
        Tuple[NetworkContext, gs.Graph]:
            Updated context and graph

        """
        return ctxt, graph


class NetworkOptimizer(TopologyOptimizer):
    """Wrapper class to run multiple NetworkOptimizationPasses sequentially
    """

    def optimize(self, ctxt: NetworkContext, graph: gs.Graph) -> tuple[NetworkContext, gs.Graph]:  # type: ignore
        """Apply passes sequentially

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        graph : gs.Graph
            Current Neural Network graph

        Returns
        -------
        Tuple[NetworkContext, gs.Graph]: # type: ignor
            Update context and graph

        """
        for _pass in self.passes:
            ctxt, graph = _pass.apply(ctxt, graph)  # type: ignore
            graph.cleanup().toposort()
        return ctxt, graph
