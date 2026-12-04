# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _DebugPrintTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        data_out._type = data_in._type

        op_repr['data_in_signed'] = data_in._signed
        op_repr['offset'] = (data_in._signed == 0) * int(data_in.n_levels / 2)

        op_repr['output_name'] = data_out.name

        return ctxt, op_repr, []


reference_template = _DebugPrintTemplate("""
<%
tensor_type = "Input" if "input" in nodeName else "Output"
tensor_name = nodeName.replace("_input", "").replace("_output", "")
%>

// Debug Print (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${data_out} = ${data_in};
% if output_name != data_out:
    ${output_name} = ${data_out};
%endif
    deeploy_log("[DEBUG] ${tensor_type} ${tensor_name} (Buffer ${data_in}, Signed: ${data_in_signed}):\\r\\n");

    %if channels_first:
    %if data_in_signed:
        PrintMatrix_s${data_in_type.referenced_type.type_width}_NCHW(${data_in}, ${batch}, ${dim_im_in_ch}, ${dim_im_in_x}, ${dim_im_in_y}, ${offset});
    %else:
        PrintMatrix_u${data_in_type.referenced_type.type_width}_NCHW((uint${data_in_type.referenced_type.type_width}_t *) ${data_in}, ${batch}, ${dim_im_in_ch}, ${dim_im_in_x}, ${dim_im_in_y}, ${offset});
    %endif
    %else:
    %if data_in_signed:
        PrintMatrix_s${data_in_type.referenced_type.type_width}_NHWC(${data_in}, ${batch}, ${dim_im_in_ch}, ${dim_im_in_x}, ${dim_im_in_y}, ${offset});
    %else:
        PrintMatrix_u${data_in_type.referenced_type.type_width}_NHWC((uint${data_in_type.referenced_type.type_width}_t *) ${data_in}, ${batch}, ${dim_im_in_ch}, ${dim_im_in_x}, ${dim_im_in_y}, ${offset});
    %endif
    %endif
END_SINGLE_CORE
""")
