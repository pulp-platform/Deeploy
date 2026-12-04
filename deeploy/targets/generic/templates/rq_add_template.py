# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class RQAddTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Extract signedness information of input, weights and output
        signed_i2 = ctxt.lookup(op_repr['data_in_2'])._type.referenced_type.type_min < 0
        signed_i = ctxt.lookup(op_repr['data_in_1'])._type.referenced_type.type_min < 0
        signed_o = ctxt.lookup(op_repr['data_out'])._type.referenced_type.type_min < 0
        op_repr['input_2_signed'] = signed_i2
        op_repr['input_signed'] = signed_i
        op_repr['output_signed'] = signed_o

        return ctxt, op_repr, []
