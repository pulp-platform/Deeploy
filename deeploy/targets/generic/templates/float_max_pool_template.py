# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template = NodeTemplate("""

// 2D Float MaxPool (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for (uint32_t n=0; n<${batch}; ++n) {
        MaxPool2d_fp${data_in_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}_NCHW(
            ref_${data_out}_${data_in}, ${ch_im_in}, ${dim_im_in_x}, ${dim_im_in_y},${dim_kernel_x}, ${dim_kernel_y}, ${stride_x}, ${stride_y},
            ref_${data_out}_${data_out}
        );

    }
END_SINGLE_CORE
""")

reference1d_template = NodeTemplate("""
<%
batchOffsetIn = ch_im_in * dim_im_in_y
batchOffsetOut = ch_im_out * dim_im_out_y
%>
    // 1D Float MaxPool (Name: ${nodeName}, Op: ${nodeOp})
    BEGIN_SINGLE_CORE
        ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
        ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};
        for (uint32_t n=0; n<${batch}; ++n) {
            MaxPool1d_fp32_fp32(
                ref_${data_out}_${data_in}, ${ch_im_in}, ${dim_im_in_y},
                ${dim_kernel_y}, ${stride_y},
                ref_${data_out}_${data_out}
            );
            ref_${data_out}_${data_in} += ${batchOffsetIn};
            ref_${data_out}_${data_out} += ${batchOffsetOut};
        }
    END_SINGLE_CORE
""")