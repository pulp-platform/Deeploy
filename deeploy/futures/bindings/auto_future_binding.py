# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

from deeploy.futures.bindings.future_binding import FutureBinding
from deeploy.futures.future import Future
from deeploy.ir.context import CodeTransformation, NetworkContext, NodeTemplate
from deeploy.ir.nodes import NodeTypeChecker
from deeploy.logging import DEFAULT_LOGGER as log


class AutoFutureBinding(FutureBinding):

    def __init__(self,
                 type_checker: NodeTypeChecker,
                 template: NodeTemplate,
                 code_transformer: CodeTransformation,
                 state_reference_type: Optional = None):
        super().__init__(type_checker, template, code_transformer)

        future_outputs = [
            idx for idx, output in enumerate(self.type_checker.output_types) if issubclass(output, Future)
        ]

        if len(future_outputs) > 1:
            raise ValueError(f"{self} assigns more than one future output!")

        if len(future_outputs) == 1:
            self.state_reference_type = self.type_checker.output_types[future_outputs[0]].state_reference_type

        self.future_outputs = future_outputs

    def assign_state_reference_element(self, ctxt) -> NetworkContext:

        if len(self.future_outputs) > 1:
            raise ValueError(f"{self} assigns more than one future output!")

        if len(self.future_outputs) == 0:
            return ctxt

        for code_snippet in self.execution_block.code_snippets:
            op_repr = code_snippet.op_repr

            state_element_candidates = []
            for key, value in op_repr.items():
                if type(value) == str and (ctxt.is_local(value) or ctxt.is_global(value)):
                    reference = ctxt.lookup(value)
                    if isinstance(reference._instance,
                                  self.state_reference_type) and reference not in state_element_candidates:
                        state_element_candidates.append(reference)

            if len(state_element_candidates) == 1:
                log.warning(f"Automagically assigning state Element of {self}")
                for key, value in op_repr.items():
                    if type(value) == str and (ctxt.is_local(value) or ctxt.is_global(value)):
                        reference = ctxt.lookup(value)
                        if issubclass(reference._type, Future) and not hasattr(reference._instance, "state_reference"):
                            reference._instance.assign_state_reference(state_element_candidates[0], ctxt)

            else:
                raise ValueError(f"Can't assign a unique state element to {self} automagically!")

        return ctxt
