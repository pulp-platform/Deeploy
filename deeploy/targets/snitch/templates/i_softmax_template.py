# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from deeploy import NetworkContext, NodeTemplate, OperatorRepresentation


class iSoftmaxPreAllocatedBuffTemplate(NodeTemplate):

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:

        last_dim_buffer_dim = 8 * 4 * op_repr['lastDimLength']
        last_dim_buffer_name = op_repr['nodeName'] + "_lastDimBuffer"
        return [(last_dim_buffer_name, last_dim_buffer_dim)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        last_dim_buffer_name, last_dim_buffer_dim = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        ctxt.hoist_transient_buffer(last_dim_buffer_name, last_dim_buffer_dim)

        op_repr['lastDimBuffer'] = last_dim_buffer_name
        op_repr['lastDimBufferSize'] = last_dim_buffer_dim
        return ctxt, op_repr, [last_dim_buffer_name]

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        signed_i = ctxt.lookup(op_repr['data_in'])._type.referenced_type.type_min < 0
        signed_o = ctxt.lookup(op_repr['data_out'])._type.referenced_type.type_min < 0

        op_repr['input_signed'] = signed_i
        op_repr['output_signed'] = signed_o

        return ctxt, op_repr, []


reference_template = iSoftmaxPreAllocatedBuffTemplate("""
<%
signatureString = ''
if input_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
if output_signed:
    signatureString += '_i8'
else:
    signatureString += '_u8'
%>
SnitchSoftmax${signatureString}(${data_in}, ${data_out}, ${lastDimBuffer}, ${size}, ${lastDimLength}, ${coeffB}, ${coeffC}, ${log2});
""")
