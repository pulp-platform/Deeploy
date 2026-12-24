# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NetworkContext, NodeTemplate, OperatorRepresentation


class RequantShiftTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        op_repr['input_offset'] = (not data_in._signed) * int(data_in.n_levels / 2)
        op_repr['output_offset'] = -(not data_out._signed) * op_repr['n_levels'] // 2

        op_repr['output_min'] = -(op_repr['n_levels'] // 2)
        op_repr['output_max'] = (op_repr['n_levels'] // 2) - 1

        return ctxt, op_repr, []


reference_template = RequantShiftTemplate("""
<%
if isinstance(log2D, int):
    log2Dstring = log2D
else:
    log2Dstring = "*"+log2D
%>

// RequantShift (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    % if channels_first:
    RequantShift_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_NCHW(${data_in}, ${size}, ${mul}, ${add}, ${data_out}, ${log2Dstring}, ${channel_width}, ${input_offset}, ${output_offset}, ${output_min}, ${output_max}, 1);
    % else:
    RequantShift_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_NHWC(${data_in}, ${size}, ${mul}, ${add}, ${data_out}, ${log2Dstring}, ${channels}, ${input_offset}, ${output_offset}, ${output_min}, ${output_max}, 1);
    %endif
END_SINGLE_CORE
""")
