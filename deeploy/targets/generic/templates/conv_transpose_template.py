# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_template2d = NodeTemplate("""
<%
batch_stride_input = channels * input_height * input_width
batch_stride_output = feature_maps * output_height * output_width
%>

// 2D Transposed Conv (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for (uint32_t n=0; n<${batch_size}; ++n) {
        ConvTranspose2d_fp32(
            ref_${data_out}_${data_in}, ${channels}, ${input_height},
            ${input_width}, ${weight}, ${feature_maps}, ${group},
            ${kernel_height}, ${kernel_width}, ${stride_h}, ${stride_w},
            ${dilation_h}, ${dilation_w}, ${pad_top}, ${pad_left},
            ${bias}, ${has_bias},
            ref_${data_out}_${data_out}, ${output_height}, ${output_width}
        );

        ref_${data_out}_${data_in} += ${batch_stride_input};
        ref_${data_out}_${data_out} += ${batch_stride_output};
    }
END_SINGLE_CORE
""")

reference_template1d = NodeTemplate("""
<%
batch_stride_input = channels * input_length
batch_stride_output = feature_maps * output_length
%>

// 1D Transposed Conv (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    ${data_in_type.type_name} ref_${data_out}_${data_in} = ${data_in};
    ${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

    for (uint32_t n=0; n<${batch_size}; ++n) {
        ConvTranspose1d_fp32(
            ref_${data_out}_${data_in}, ${channels}, ${input_length}, ${weight},
            ${feature_maps}, ${kernel_length}, ${stride}, ${bias}, ${has_bias},
            ref_${data_out}_${data_out}, ${output_length}
        );

        ref_${data_out}_${data_in} += ${batch_stride_input};
        ref_${data_out}_${data_out} += ${batch_stride_output};
    }
END_SINGLE_CORE
""")
