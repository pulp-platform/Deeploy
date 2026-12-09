# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

from deeploy.ir.context import NO_VERBOSITY, CodeGenVerbosity, CodeTransformation, NetworkContext, NodeTemplate
from deeploy.ir.nodes import NodeBinding, NodeTypeChecker


class FutureBinding(NodeBinding):

    def __init__(self,
                 type_checker: NodeTypeChecker,
                 template: NodeTemplate,
                 code_transformer: CodeTransformation,
                 state_reference: Optional = None):
        super().__init__(type_checker, template, code_transformer)
        self.state_reference = state_reference

    def assign_state_reference_element(self, ctxt: NetworkContext) -> NetworkContext:
        return ctxt

    def code_transform(self, ctxt: NetworkContext, verbose: CodeGenVerbosity = NO_VERBOSITY) -> NetworkContext:
        ctxt = self.assign_state_reference_element(ctxt)
        ctxt = super().code_transform(ctxt, verbose)

        return ctxt
