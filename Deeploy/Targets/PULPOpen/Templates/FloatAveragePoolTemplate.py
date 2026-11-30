# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import NodeTemplate

referenceTemplate = NodeTemplate("""
// Float AveragePool Channel Parallel (Name: ${nodeName}, Op: ${nodeOp})
for (uint32_t n = 0; n < ${batch_size}; ++n) {
    PULP_AveragePool2d_fp${data_in_type.referencedType.typeWidth}_fp${data_out_type.referencedType.typeWidth}_HWC(
        ${data_in} + n * ${dim_im_in_x} * ${dim_im_in_y} * ${ch_im_in},
        ${dim_im_in_x}, ${dim_im_in_y}, ${ch_im_in},
        ${dim_kernel_x}, ${dim_kernel_y},
        ${stride_x}, ${stride_y},
        ${data_out} + n * ${dim_im_out_x} * ${dim_im_out_y} * ${ch_im_in},
        ${dim_im_out_x}, ${dim_im_out_y},
        ${pad_top}, ${pad_bottom}, ${pad_left}, ${pad_right},
        ${count_include_pad}
    );
}
""")
