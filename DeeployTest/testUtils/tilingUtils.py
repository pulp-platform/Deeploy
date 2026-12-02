# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.DeeployTypes import NetworkContext, SubGraph, TransientBuffer
from Deeploy.TilingExtension.TilerExtension import Tiler
from Deeploy.TilingExtension.TilerModel import TilerModel


class DBOnlyL3Tiler(Tiler):

    def multi_buffer_strategy(self, tiler_model: TilerModel, ctxt: NetworkContext, pattern: SubGraph, path: list[str],
                              hop: str, tensor_name: str) -> int | IntVar:
        buffer = ctxt.lookup(tensor_name)

        if isinstance(buffer, TransientBuffer):
            return 1

        if hop == 'L1':
            return 1

        return 2


class DBTiler(Tiler):

    def multi_buffer_strategy(self, tiler_model: TilerModel, ctxt: NetworkContext, pattern: SubGraph, path: list[str],
                              hop: str, tensor_name: str) -> int | IntVar:
        buffer = ctxt.lookup(tensor_name)

        if isinstance(buffer, TransientBuffer):
            return 1

        return 2


class SBTiler(Tiler):

    def multi_buffer_strategy(self, tiler_model: TilerModel, ctxt: NetworkContext, pattern: SubGraph, path: list[str],
                              hop: str, tensor_name: str) -> int | IntVar:
        return 1
