# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NetworkContext, NodeTemplate, OperatorRepresentation


class RQAddTemplate(NodeTemplate):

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


reference_template = RQAddTemplate("""

<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if input_2_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>

// PULP NN RQADD
snitch_nn_add${signatureString}(${data_in_1}, ${data_in_2}, ${data_out}, ${rqs1_mul}, ${rqs1_add}, ${rqs1_log2D}, ${rqs2_mul}, ${rqs2_add}, ${rqs2_log2D}, ${rqsOut_mul}, ${rqsOut_add}, ${rqsOut_log2D}, 1, ${size}, 1, 1);
""")
