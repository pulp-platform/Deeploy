# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import itertools

from deeploy import CodeTransformation, NodeBinding
from deeploy.codegen import ArgumentStructGeneration, MemoryManagementGeneration, MemoryPassthroughGeneration
from deeploy.data_types import float32_t, float_data_types, int8_t, int32_t, int64_t, integer_data_types, \
    pointer_class, signed_integer_data_types, uint8_t
from deeploy.futures import FutureGeneration
from deeploy.reference.templates import add_template, batch_normalization_template, col2im_template, concat_template, \
    conv_template, conv_transpose_template, debug_print_template, dequant_template, dummy_template, dw_conv_template, \
    float_add_template, float_average_pool_template, float_ceil_template, float_clip_template, float_conv_template, \
    float_div_template, float_dw_conv_template, float_elu_template, float_exp_template, float_floor_template, \
    float_gelu_template, float_gemm_template, float_global_average_pool_template, float_global_max_pool_template, \
    float_group_norm_template, float_hard_sigmoid_template, float_hard_swish_template, float_instance_norm_template, \
    float_layernorm_template, float_leaky_relu_template, float_mat_mul_template, float_max_pool_template, \
    float_mul_template, float_pad_template, float_pow_template, float_reduce_log_sum_exp_template, \
    float_reduce_mean_template, float_relu_template, float_selu_template, float_sigmoid_template, \
    float_softmax_template, float_sqrt_template, float_sub_template, float_swish_template, float_tanh_template, \
    gather_template, gemm_template, i_gelu_template, i_layernorm_template, i_rms_norm_template, i_softmax_template, \
    integer_div_template, ita_max_template, ita_partial_max_template, mat_mul_template, max_pool_template, \
    mul_template, pad_template, quant_template, reduce_mean_template, reduce_sum_template, requant_shift_template, \
    reshape_template, resize_template, rq_integer_div_template, rqs_i_gelu_template, scatter_template, slice_template, \
    split_template, sub_template, transpose_template
from deeploy.reference.type_checkers import AddChecker, BatchNormChecker, ConcatChecker, ConvChecker, \
    DebugPrintChecker, DequantChecker, DivChecker, DummyChecker, FloatConcatChecker, GatherChecker, GELUChecker, \
    GEMMChecker, LayerNormChecker, MatMulChecker, MaxPoolChecker, MulChecker, PadChecker, PassThroughTypeChecker, \
    QuantChecker, ReduceLogSumExpChecker, ReduceMeanChecker, ReduceSumChecker, ReluChecker, RequantShiftChecker, \
    ReshapeChecker, RQIntegerDivChecker, SigmoidChecker, SliceChecker, SoftmaxChecker, SplitChecker, TransposeChecker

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

basic_transformer = CodeTransformation([ArgumentStructGeneration(), MemoryManagementGeneration(), FutureGeneration()])

reshape_skip_transformer = CodeTransformation(
    [ArgumentStructGeneration(), MemoryPassthroughGeneration(),
     FutureGeneration()])

basic_slice_bindings = [
    NodeBinding(
        SliceChecker([
            pointer_class(type),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t)
        ], [pointer_class(type)]), slice_template.reference_template, basic_transformer)
    for type in (*float_data_types, *integer_data_types)
]

basic_add_bindings = [
    NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                add_template.reference_template, basic_transformer)
    for type1 in integer_data_types
    for type2 in integer_data_types
] + [
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_add_template.reference_template, basic_transformer)
]

# using AddChecker since they are exactly the same
basic_sub_bindings = [
    NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                sub_template.reference_template, basic_transformer)
    for type1 in integer_data_types
    for type2 in integer_data_types
] + [
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_sub_template.reference_template, basic_transformer)
]

basic_conv1d_bindings = [
    NodeBinding(ConvChecker(
        [pointer_class(type), pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                float_conv_template.reference1d_template, basic_transformer) for type in float_data_types
] + [
    NodeBinding(ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                conv_template.reference1d_template, basic_transformer)
]

basic_dw_conv1d_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    dw_conv_template.reference1d_template, basic_transformer)

basic_conv2d_bindings = [
    NodeBinding(ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                conv_template.reference2d_template, basic_transformer)
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_conv_template.reference2d_template,
        basic_transformer)
]

basic_dw_conv2d_bindings = [
    NodeBinding(ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                dw_conv_template.reference2d_template, basic_transformer)
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_dw_conv_template.reference2d_template,
        basic_transformer)
]

basic_debug_print_bindings = [
    NodeBinding(DebugPrintChecker([pointer_class(type)], [pointer_class(type)]),
                debug_print_template.reference_template, reshape_skip_transformer) for type in signed_integer_data_types
]

basic_gather_bindings = [
    NodeBinding(GatherChecker([pointer_class(type), pointer_class(int32_t)], [pointer_class(type)]),
                gather_template.reference_template, basic_transformer) for type in signed_integer_data_types
] + [
    NodeBinding(GatherChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                gather_template.reference_template, basic_transformer) for type in integer_data_types
]

basic_gelu_bindings = [
    NodeBinding(GELUChecker([pointer_class(int8_t)], [pointer_class(int32_t)]), i_gelu_template.reference_template,
                basic_transformer)
] + [
    NodeBinding(GELUChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_gelu_template.reference_template, basic_transformer)
]

basic_gemm_bindings = [
    NodeBinding(
        GEMMChecker([pointer_class(int8_t), pointer_class(int8_t),
                     pointer_class(int32_t)], [pointer_class(int32_t)]), gemm_template.reference_template,
        basic_transformer)
] + [
    NodeBinding(
        GEMMChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_gemm_template.reference_template,
        basic_transformer)
]

basic_pow_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_pow_template.reference_template, basic_transformer),
]

basic_sqrt_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_sqrt_template.reference_template, basic_transformer),
]

basic_div_bindings = [
    NodeBinding(DivChecker([pointer_class(int32_t), pointer_class(int32_t)], [pointer_class(int32_t)]),
                integer_div_template.reference_template, basic_transformer)
] + [
    NodeBinding(DivChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_div_template.reference_template, basic_transformer)
]

basic_ita_softmax_binding = NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                        ita_max_template.reference_template, basic_transformer)

basic_ita_partial_softmax_binding = NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                                ita_partial_max_template.reference_template, basic_transformer)

basic_layer_norm_bindings = [
    NodeBinding(
        LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t),
                          pointer_class(int32_t)], [pointer_class(int8_t)]), i_layernorm_template.reference_template,
        basic_transformer)
] + [
    NodeBinding(
        LayerNormChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)],
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)]), float_layernorm_template.reference_template, basic_transformer)
]

basic_mat_mul_bindings = [
    NodeBinding(MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                mat_mul_template.reference_template, basic_transformer)
] + [
    NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_mat_mul_template.reference_template, basic_transformer)
]

basic_max_pool1d_bindings = [
    NodeBinding(MaxPoolChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                max_pool_template.reference1d_template, basic_transformer)
] + [
    NodeBinding(MaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                float_max_pool_template.reference1d_template, basic_transformer) for type in float_data_types
]

basic_max_pool2d_bindings = [
    NodeBinding(MaxPoolChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                max_pool_template.reference2d_template, basic_transformer)
] + [
    NodeBinding(MaxPoolChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_max_pool_template.reference_template, basic_transformer)
]

basic_mul_bindings = [
    NodeBinding(MulChecker([pointer_class(type_a), pointer_class(type_b)], [pointer_class(int32_t)]),
                mul_template.reference_template, basic_transformer)
    for type_a, type_b in itertools.product(signed_integer_data_types, signed_integer_data_types)
] + [
    NodeBinding(MulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_mul_template.reference_template, basic_transformer)
]

# Input types: data, pads (int64, opset 11+), constant_value (data type, opset 11+). The type checker zips the node
# inputs with these types, so the same bindings match the legacy single-input Pad and the 2- and 3-input forms.
# PadParser decodes pads / constant_value and excludes their tensors from deployment; declaring their types is still
# required because binding reads the type of every global node input.
basic_pad1d_bindings = [
    NodeBinding(PadChecker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                pad_template.reference1d_template, basic_transformer) for type in signed_integer_data_types
] + [
    NodeBinding(PadChecker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                float_pad_template.reference1d_template, basic_transformer) for type in float_data_types
]

basic_pad2d_bindings = [
    NodeBinding(PadChecker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                pad_template.reference2d_template, basic_transformer) for type in signed_integer_data_types
] + [
    NodeBinding(PadChecker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                float_pad_template.reference2d_template, basic_transformer) for type in float_data_types
]

basic_reduce_mean_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(type)], [pointer_class(type)]),
                reduce_mean_template.reference_template, basic_transformer) for type in signed_integer_data_types
] + [
    # ONNX OPSET < 18
    NodeBinding(
        ReduceMeanChecker([pointer_class(float_type), pointer_class(integer_type)], [pointer_class(float_type)]),
        float_reduce_mean_template.reference_template, basic_transformer)
    for integer_type in signed_integer_data_types
    for float_type in float_data_types
] + [
    # ONNX OPSET >= 18
    NodeBinding(ReduceMeanChecker([pointer_class(float_type)], [pointer_class(float_type)]),
                float_reduce_mean_template.reference_template, basic_transformer) for float_type in float_data_types
]

basic_reduce_sum_bindings = [
    NodeBinding(ReduceSumChecker([pointer_class(type)], [pointer_class(int32_t)]),
                reduce_sum_template.reference_template, basic_transformer) for type in signed_integer_data_types
]

basic_reduce_log_sum_exp_bindings = [
    NodeBinding(ReduceLogSumExpChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_reduce_log_sum_exp_template.reference_template, basic_transformer)
]

basic_relu_binding = NodeBinding(ReluChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                                 float_relu_template.reference_template, basic_transformer)

basic_reshape_bindings = [
    NodeBinding(ReshapeChecker([pointer_class(type), pointer_class(int32_t)], [pointer_class(type)]),
                reshape_template.reference_template, reshape_skip_transformer) for type in integer_data_types
] + [
    NodeBinding(ReshapeChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                reshape_template.reference_template, reshape_skip_transformer) for type in integer_data_types
]

basic_rqs_bindings = [
    NodeBinding(
        RequantShiftChecker([pointer_class(type), pointer_class(int32_t),
                             pointer_class(int32_t)], [pointer_class(int8_t)]),
        requant_shift_template.reference_template, basic_transformer) for type in signed_integer_data_types
]

basic_rqs_gelu_binding = NodeBinding(
    GELUChecker([pointer_class(int8_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(int8_t)]), rqs_i_gelu_template.reference_template,
    basic_transformer)

basic_rq_integer_div_binding = NodeBinding(
    RQIntegerDivChecker([
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), rq_integer_div_template.reference_template, basic_transformer)

basic_softmax_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]), i_softmax_template.reference_template,
                basic_transformer)
] + [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_softmax_template.reference_template, basic_transformer)
]

basic_transpose_bindings = [
    NodeBinding(TransposeChecker([pointer_class(type)], [pointer_class(type)]), transpose_template.reference_template,
                basic_transformer) for type in integer_data_types
] + [
    NodeBinding(TransposeChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                transpose_template.reference_template, basic_transformer)
]

basic_i_rms_norm_binding = NodeBinding(
    LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t)], [pointer_class(int8_t)]),
    i_rms_norm_template.reference_template, basic_transformer)

dummy_binding = NodeBinding(DummyChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                            dummy_template.reference_template, basic_transformer)

basic_concat_bindings = [
    NodeBinding(ConcatChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                concat_template.reference_template, basic_transformer) for type in integer_data_types
] + [
    NodeBinding(FloatConcatChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                concat_template.reference_template, basic_transformer)
]

basic_split_bindings = [
    NodeBinding(SplitChecker([pointer_class(type), pointer_class(int32_t)], [pointer_class(type)]),
                split_template.reference_template, basic_transformer) for type in integer_data_types + float_data_types
]

basic_quant_bindings = [
    NodeBinding(QuantChecker([pointer_class(float32_t)], [pointer_class(int8_t)]), quant_template.reference_template,
                basic_transformer),
]

basic_dequant_bindings = [
    NodeBinding(DequantChecker([pointer_class(int8_t)], [pointer_class(float32_t)]),
                dequant_template.reference_template, basic_transformer),
] + [
    NodeBinding(DequantChecker([pointer_class(int32_t)], [pointer_class(float32_t)]),
                dequant_template.reference_template, basic_transformer),
]

basic_batch_norm_bindings = [
    NodeBinding(
        BatchNormChecker(
            [pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type)], [pointer_class(type)]), batch_normalization_template.reference_template,
        basic_transformer) for type in float_data_types
]

basic_conv_transpose1d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(dtype), pointer_class(dtype),
             pointer_class(dtype)],  # input, weight, bias
            [pointer_class(dtype)]),
        conv_transpose_template.reference_template1d,
        basic_transformer) for dtype in float_data_types
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(dtype), pointer_class(dtype)],  # input, weight
            [pointer_class(dtype)]),
        conv_transpose_template.reference_template1d,
        basic_transformer) for dtype in float_data_types
]

basic_conv_transpose2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(type), pointer_class(type), pointer_class(type)],  # input, weight, bias
            [pointer_class(type)]),
        conv_transpose_template.reference_template2d,
        basic_transformer) for type in float_data_types
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(type), pointer_class(type)],  # input, weight
            [pointer_class(type)]),
        conv_transpose_template.reference_template2d,
        basic_transformer) for type in float_data_types
]

basic_ceil_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_ceil_template.reference_template, basic_transformer),
]

basic_floor_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_floor_template.reference_template, basic_transformer),
]

basic_clip_bindings = [
    NodeBinding(
        DummyChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_clip_template.reference_template,
        basic_transformer),
]

basic_exp_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_exp_template.reference_template, basic_transformer),
]

basic_tanh_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_tanh_template.reference_template, basic_transformer),
]

basic_sigmoid_bindings = [
    NodeBinding(SigmoidChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_sigmoid_template.reference_template, basic_transformer),
]

basic_swish_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_swish_template.reference_template, basic_transformer),
]

basic_hard_sigmoid_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_hard_sigmoid_template.reference_template, basic_transformer),
]

basic_hard_swish_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_hard_swish_template.reference_template, basic_transformer),
]

basic_elu_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_elu_template.reference_template, basic_transformer),
]

basic_selu_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_selu_template.reference_template, basic_transformer),
]

basic_leaky_relu_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_leaky_relu_template.reference_template, basic_transformer),
]

basic_instance_norm_bindings = [
    NodeBinding(
        DummyChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_instance_norm_template.reference_template,
        basic_transformer),
]

basic_group_norm_bindings = [
    NodeBinding(
        DummyChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_group_norm_template.reference_template,
        basic_transformer),
]

basic_average_pool1d_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_average_pool_template.reference_template1d, basic_transformer)
]

basic_average_pool2d_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_average_pool_template.reference_template2d, basic_transformer)
]

basic_global_average_pool_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_global_average_pool_template.reference_template, basic_transformer)
]

basic_global_max_pool_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_global_max_pool_template.reference_template, basic_transformer)
]

basic_col2_im_bindings = [
    NodeBinding(
        PassThroughTypeChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(type)]), col2im_template.reference_template, basic_transformer)
    for type in (int8_t, uint8_t, float32_t)
]

basic_scatter_bindings = [
    NodeBinding(
        PassThroughTypeChecker([pointer_class(type), pointer_class(int32_t),
                                pointer_class(type)], [pointer_class(type)]), scatter_template.reference_template,
        basic_transformer) for type in (int8_t, uint8_t, float32_t)
]

basic_resize_bindings = [
    NodeBinding(PassThroughTypeChecker([pointer_class(type)], [pointer_class(type)]),
                resize_template.reference_template, basic_transformer) for type in (int8_t, uint8_t, float32_t)
]
