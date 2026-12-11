# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _DWConv2DTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        op_repr['input_offset'] = 0
        if hasattr(data_in, "_signed") and hasattr(data_in, "n_levels"):
            op_repr['input_offset'] = (data_in._signed == 0) * int(data_in.n_levels // 2)
        op_repr['output_offset'] = 0
        if hasattr(data_out, "_signed") and hasattr(data_out, "n_levels"):
            op_repr['output_offset'] = -(data_out._signed == 0) * int(data_out.n_levels // 2)

        return ctxt, op_repr, []


reference1d_template = _DWConv2DTemplate("""
<%
batchOffsetIn = ch_im_in * dim_im_in_y
batchOffsetOut = ch_im_out * dim_im_out_y
%>

// 1D Depth-Wise Conv (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for (uint32_t n=0; n<${batch}; ++n) {
        DWConv2d_s${data_in_type.referenced_type.type_width}_s${weight_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_NCHW(
            ref_${data_out}_${data_in}, ${ch_im_in}, 1, ${dim_im_in_y},
            ${weight}, 1, ${dim_kernel_y},
            1, ${stride_y},
            ref_${data_out}_${data_out}, ${input_offset}, ${output_offset}
        );
        ref_${data_out}_${data_in} += ${batchOffsetIn};
        ref_${data_out}_${data_out} += ${batchOffsetOut};
    }
END_SINGLE_CORE
""")

reference2d_template = _DWConv2DTemplate("""
<%
batchOffsetIn = ch_im_in * dim_im_in_x * dim_im_in_y
batchOffsetOut = ch_im_out * dim_im_out_x * dim_im_out_y
%>

// 2D Depth-Wise Conv (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for (uint32_t n=0; n<${batch}; ++n) {
        DWConv2d_s${data_in_type.referenced_type.type_width}_s${weight_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_NCHW(
            ref_${data_out}_${data_in}, ${ch_im_in}, ${dim_im_in_x}, ${dim_im_in_y},
            ${weight}, ${dim_kernel_x}, ${dim_kernel_y},
            ${stride_x}, ${stride_y},
            ref_${data_out}_${data_out}, ${input_offset}, ${output_offset}
        );
        ref_${data_out}_${data_in} += ${batchOffsetIn};
        ref_${data_out}_${data_out} += ${batchOffsetOut};
    }
END_SINGLE_CORE
""")
