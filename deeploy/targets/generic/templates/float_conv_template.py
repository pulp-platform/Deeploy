# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference2d_template = NodeTemplate("""
<%
batchOffsetIn = ch_im_in * dim_im_in_x * dim_im_in_y
batchOffsetOut = ch_im_out * dim_im_out_x * dim_im_out_y
%>

// 2D FP Conv (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for (uint32_t n=0; n<${batch}; ++n) {
        Conv2d_fp${data_in_type.referenced_type.type_width}_fp${weight_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}_NCHW(
            ref_${data_out}_${data_in}, ${ch_im_in}, ${dim_im_in_x}, ${dim_im_in_y},
            ${weight}, ${ch_im_out}, ${dim_kernel_x}, ${dim_kernel_y},
            ${stride_x}, ${stride_y},
            ${bias},
            ${has_bias},
            ref_${data_out}_${data_out}
        );
        ref_${data_out}_${data_in} += ${batchOffsetIn};
        ref_${data_out}_${data_out} += ${batchOffsetOut};
    }
END_SINGLE_CORE
""")

reference1d_template = NodeTemplate("""
<%
batchOffsetIn = ch_im_in * dim_im_in_y
batchOffsetOut = ch_im_out * dim_im_out_y
%>
    // 1D FP Conv (Name: ${nodeName}, Op: ${nodeOp})
    BEGIN_SINGLE_CORE
        ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
        ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};
        for (uint32_t n=0; n<${batch}; ++n) {
            Conv1d_fp${data_in_type.referenced_type.type_width}_fp${weight_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}(
                ref_${data_out}_${data_in}, ${ch_im_in}, ${dim_im_in_y},
                ${weight}, ${ch_im_out}, ${dim_kernel_y},
                ${stride_y},
                ${bias},
                ${has_bias},
                ref_${data_out}_${data_out},
                ${dim_im_out_y}
            );

            ref_${data_out}_${data_in} += ${batchOffsetIn};
            ref_${data_out}_${data_out} += ${batchOffsetOut};
        }
    END_SINGLE_CORE
    """)