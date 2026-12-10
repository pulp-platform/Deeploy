# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.reference.templates import add_template, allocate_template, batch_normalization_template, \
    closure_template, col2im_template, concat_template, conv_template, conv_transpose_template, debug_print_template, \
    dequant_template, dummy_template, dw_conv_template, float_add_template, float_average_pool_template, \
    float_ceil_template, float_clip_template, float_conv_template, float_div_template, float_dw_conv_template, \
    float_elu_template, float_exp_template, float_floor_template, float_gelu_template, float_gemm_template, \
    float_global_average_pool_template, float_global_max_pool_template, float_group_norm_template, \
    float_hard_sigmoid_template, float_hard_swish_template, float_instance_norm_template, float_layernorm_template, \
    float_leaky_relu_template, float_mat_mul_template, float_max_pool_template, float_mul_template, \
    float_pad_template, float_pow_template, float_reduce_log_sum_exp_template, float_reduce_mean_template, \
    float_reduce_sum_template, float_relu_template, float_selu_template, float_sigmoid_template, \
    float_softmax_template, float_sqrt_template, float_sub_template, float_swish_template, float_tanh_template, \
    float_unary_template, free_template, gather_template, gemm_template, i_gelu_template, i_hardswish_template, \
    i_layernorm_template, i_no_norm_template, i_rms_norm_template, i_softmax_pre_allocated_buff_template, \
    i_softmax_template, integer_div_template, ita_max_template, ita_partial_max_template, mat_mul_template, \
    max_pool_template, mul_template, pad_template, quant_template, reduce_mean_template, reduce_sum_template, \
    requant_shift_template, reshape_template, resize_template, rq_add_template, rq_integer_div_template, \
    rqs_i_gelu_template, rqs_i_hardswish_template, scatter_template, skip_template, slice_template, split_template, \
    sub_template, transpose_template
from deeploy.reference.templates.i_softmax_pre_allocated_buff_template import iSoftmaxPreAllocatedBuffTemplate
from deeploy.reference.templates.pad_template import Pad2DTemplate
from deeploy.reference.templates.reshape_template import ReshapeTemplate
from deeploy.reference.templates.rq_add_template import RQAddTemplate
from deeploy.reference.templates.slice_template import SliceTemplate

__all__ = [
    "Pad2DTemplate",
    "RQAddTemplate",
    "ReshapeTemplate",
    "SliceTemplate",
    "add_template",
    "allocate_template",
    "batch_normalization_template",
    "closure_template",
    "col2im_template",
    "concat_template",
    "conv_template",
    "conv_transpose_template",
    "debug_print_template",
    "dequant_template",
    "dummy_template",
    "dw_conv_template",
    "float_add_template",
    "float_average_pool_template",
    "float_ceil_template",
    "float_clip_template",
    "float_conv_template",
    "float_div_template",
    "float_dw_conv_template",
    "float_elu_template",
    "float_exp_template",
    "float_floor_template",
    "float_gelu_template",
    "float_gemm_template",
    "float_global_average_pool_template",
    "float_global_max_pool_template",
    "float_group_norm_template",
    "float_hard_sigmoid_template",
    "float_hard_swish_template",
    "float_instance_norm_template",
    "float_layernorm_template",
    "float_leaky_relu_template",
    "float_mat_mul_template",
    "float_max_pool_template",
    "float_mul_template",
    "float_pad_template",
    "float_pow_template",
    "float_reduce_log_sum_exp_template",
    "float_reduce_mean_template",
    "float_reduce_sum_template",
    "float_relu_template",
    "float_selu_template",
    "float_sigmoid_template",
    "float_softmax_template",
    "float_sqrt_template",
    "float_sub_template",
    "float_swish_template",
    "float_tanh_template",
    "float_unary_template",
    "free_template",
    "gather_template",
    "gemm_template",
    "iSoftmaxPreAllocatedBuffTemplate",
    "i_gelu_template",
    "i_hardswish_template",
    "i_layernorm_template",
    "i_no_norm_template",
    "i_rms_norm_template",
    "i_softmax_pre_allocated_buff_template",
    "i_softmax_template",
    "integer_div_template",
    "ita_max_template",
    "ita_partial_max_template",
    "mat_mul_template",
    "max_pool_template",
    "mul_template",
    "pad_template",
    "quant_template",
    "reduce_mean_template",
    "reduce_sum_template",
    "requant_shift_template",
    "reshape_template",
    "resize_template",
    "rq_add_template",
    "rq_integer_div_template",
    "rqs_i_gelu_template",
    "rqs_i_hardswish_template",
    "scatter_template",
    "skip_template",
    "slice_template",
    "split_template",
    "sub_template",
    "transpose_template",
]
