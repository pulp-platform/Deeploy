# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.abstract_data_types import BaseType, Pointer
from deeploy.deeploy_types import NetworkContext, NodeTemplate, StructBuffer


class Future(Pointer):

    __slots__ = ['state_reference']
    state_reference_type: type[Pointer]
    resolve_check_template: NodeTemplate
    dispatch_check_template: NodeTemplate

    def assign_state_reference(self, state_reference: StructBuffer, ctxt: NetworkContext | None = None):
        if self.state_reference_type.check_promotion(state_reference.struct_dict, ctxt):  # type: ignore
            self.state_reference = state_reference
        else:
            raise Exception(f"Can't assign {state_reference} to {self}!")

    def _buffer_representation(self):
        return {"stateReference": self.state_reference.name}


def future_class(underlying_type: BaseType, state_reference_type: type[Pointer], resolve_check_template: NodeTemplate,
                 dispatch_check_template: NodeTemplate) -> type[Future]:

    type_name = state_reference_type.type_name + "Future"
    if type_name not in globals().keys():
        ret_cls = type(
            type_name, (Future,), {
                "type_name": underlying_type.type_name + "*",
                "type_width": 32,
                "referenced_type": underlying_type,
                "state_reference_type": state_reference_type,
                "resolve_check_template": resolve_check_template,
                "dispatch_check_template": dispatch_check_template
            })
        globals()[type_name] = ret_cls
    else:
        ret_cls = globals()[type_name]

    return ret_cls
