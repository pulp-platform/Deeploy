# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

# The parser and tiler use x/y for height/width. The FP32 kernel takes
# height/width pairs for input dimensions, kernel dimensions and strides.
reference_template = NodeTemplate("""
// 2D Float MaxPool Channel Parallel (Name: ${nodeName}, Op: ${nodeOp})

${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

for (uint32_t n=0; n<${batch}; ++n) {
    PULP_MaxPool2d_fp${data_in_type.referenced_type.type_width}_fp${data_out_type.referenced_type.type_width}_HWC(
        ref_${data_out}_${data_in},
        ${dim_im_in_x}, ${dim_im_in_y}, ${ch_im_in},
        ${dim_kernel_x}, ${dim_kernel_y},
        ${stride_x}, ${stride_y},
        ref_${data_out}_${data_out},
        ${padding_y_top}, ${padding_y_bottom}, ${padding_x_left}, ${padding_x_right}
    );
    ref_${data_out}_${data_in} += ${ch_im_in}*${dim_im_in_x}*${dim_im_in_y};
    ref_${data_out}_${data_out} += ${ch_im_out}*${dim_im_out_x}*${dim_im_out_y};
}
""")
