# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.reference.bindings.bindings import basic_add_bindings, basic_average_pool1d_bindings, \
    basic_average_pool2d_bindings, basic_batch_norm_bindings, basic_ceil_bindings, basic_clip_bindings, \
    basic_col2_im_bindings, basic_concat_bindings, basic_conv1d_bindings, basic_conv2d_bindings, \
    basic_conv_transpose1d_bindings, basic_conv_transpose2d_bindings, basic_debug_print_bindings, \
    basic_dequant_bindings, basic_div_bindings, basic_dw_conv1d_binding, basic_dw_conv2d_bindings, basic_elu_bindings, \
    basic_exp_bindings, basic_floor_bindings, basic_gather_bindings, basic_gelu_bindings, basic_gemm_bindings, \
    basic_global_average_pool_bindings, basic_global_max_pool_bindings, basic_group_norm_bindings, \
    basic_hard_sigmoid_bindings, basic_hard_swish_bindings, basic_i_rms_norm_binding, basic_instance_norm_bindings, \
    basic_ita_partial_softmax_binding, basic_ita_softmax_binding, basic_layer_norm_bindings, \
    basic_leaky_relu_bindings, basic_mat_mul_bindings, basic_max_pool1d_bindings, basic_max_pool2d_bindings, \
    basic_mul_bindings, basic_pad1d_bindings, basic_pad2d_bindings, basic_pow_bindings, basic_quant_bindings, \
    basic_reduce_log_sum_exp_bindings, basic_reduce_mean_bindings, basic_reduce_sum_bindings, basic_relu_binding, \
    basic_reshape_bindings, basic_resize_bindings, basic_rq_integer_div_binding, basic_rqs_bindings, \
    basic_rqs_gelu_binding, basic_scatter_bindings, basic_selu_bindings, basic_sigmoid_bindings, basic_slice_bindings, \
    basic_softmax_bindings, basic_split_bindings, basic_sqrt_bindings, basic_sub_bindings, basic_swish_bindings, \
    basic_tanh_bindings, basic_transpose_bindings, dummy_binding

__all__ = [
    "basic_add_bindings",
    "basic_average_pool1d_bindings",
    "basic_average_pool2d_bindings",
    "basic_batch_norm_bindings",
    "basic_ceil_bindings",
    "basic_clip_bindings",
    "basic_col2_im_bindings",
    "basic_concat_bindings",
    "basic_conv1d_bindings",
    "basic_conv2d_bindings",
    "basic_conv_transpose1d_bindings",
    "basic_conv_transpose2d_bindings",
    "basic_debug_print_bindings",
    "basic_dequant_bindings",
    "basic_div_bindings",
    "basic_dw_conv1d_binding",
    "basic_dw_conv2d_bindings",
    "basic_elu_bindings",
    "basic_exp_bindings",
    "basic_floor_bindings",
    "basic_gather_bindings",
    "basic_gelu_bindings",
    "basic_gemm_bindings",
    "basic_global_average_pool_bindings",
    "basic_global_max_pool_bindings",
    "basic_group_norm_bindings",
    "basic_hard_sigmoid_bindings",
    "basic_hard_swish_bindings",
    "basic_i_rms_norm_binding",
    "basic_instance_norm_bindings",
    "basic_ita_partial_softmax_binding",
    "basic_ita_softmax_binding",
    "basic_layer_norm_bindings",
    "basic_leaky_relu_bindings",
    "basic_mat_mul_bindings",
    "basic_max_pool1d_bindings",
    "basic_max_pool2d_bindings",
    "basic_mul_bindings",
    "basic_pad1d_bindings",
    "basic_pad2d_bindings",
    "basic_pow_bindings",
    "basic_quant_bindings",
    "basic_reduce_log_sum_exp_bindings",
    "basic_reduce_mean_bindings",
    "basic_reduce_sum_bindings",
    "basic_relu_binding",
    "basic_reshape_bindings",
    "basic_resize_bindings",
    "basic_rq_integer_div_binding",
    "basic_rqs_bindings",
    "basic_rqs_gelu_binding",
    "basic_scatter_bindings",
    "basic_selu_bindings",
    "basic_sigmoid_bindings",
    "basic_slice_bindings",
    "basic_softmax_bindings",
    "basic_split_bindings",
    "basic_sqrt_bindings",
    "basic_sub_bindings",
    "basic_swish_bindings",
    "basic_tanh_bindings",
    "basic_transpose_bindings",
    "dummy_binding",
]
