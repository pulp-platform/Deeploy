# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import itertools

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration, \
    MemoryManagementGeneration, MemoryPassthroughGeneration
from Deeploy.CommonExtensions.DataTypes import float32_t, float_data_types, int8_t, int32_t, int64_t, \
    integer_data_types, signed_integer_data_types, uint8_t
from Deeploy.DeeployTypes import CodeTransformation, NodeBinding
from Deeploy.FutureExtension.CodeTransformationPasses.FutureCodeTransformation import FutureGeneration
from Deeploy.Targets.Generic.Templates import AddTemplate, BatchNormalizationTemplate, Col2ImTemplate, ConcatTemplate, \
    ConvTemplate, ConvTransposeTemplate, DebugPrintTemplate, DequantTemplate, DummyTemplate, DWConvTemplate, \
    FloatAddTemplate, FloatAveragePoolTemplate, FloatCeilTemplate, FloatClipTemplate, FloatConvTemplate, \
    FloatDivTemplate, FloatDWConvTemplate, FloatEluTemplate, FloatExpTemplate, FloatFloorTemplate, FloatGELUTemplate, \
    FloatGemmTemplate, FloatGlobalAveragePoolTemplate, FloatGlobalMaxPoolTemplate, FloatGroupNormTemplate, \
    FloatHardSigmoidTemplate, FloatHardSwishTemplate, FloatInstanceNormTemplate, FloatLayernormTemplate, \
    FloatLeakyReluTemplate, FloatMatMulTemplate, FloatMaxPoolTemplate, FloatMulTemplate, FloatPadTemplate, \
    FloatPowTemplate, FloatReduceLogSumExpTemplate, FloatReduceMeanTemplate, FloatReluTemplate, FloatSeluTemplate, \
    FloatSigmoidTemplate, FloatSoftmaxTemplate, FloatSqrtTemplate, FloatSubTemplate, FloatSwishTemplate, \
    FloatTanhTemplate, GatherTemplate, GemmTemplate, IntegerDivTemplate, ITAMaxTemplate, ITAPartialMaxTemplate, \
    MatMulTemplate, MaxPoolTemplate, MulTemplate, PadTemplate, QuantTemplate, ReduceMeanTemplate, ReduceSumTemplate, \
    RequantShiftTemplate, ReshapeTemplate, ResizeTemplate, RQIntegerDivTemplate, RQSiGELUTemplate, ScatterTemplate, \
    SliceTemplate, SplitTemplate, SubTemplate, TransposeTemplate, iGELUTemplate, iLayernormTemplate, iRMSNormTemplate, \
    iSoftmaxTemplate
from Deeploy.Targets.Generic.TypeCheckers import AddChecker, BatchNormChecker, ConcatChecker, ConvChecker, \
    DequantChecker, DivChecker, DummyChecker, FloatConcatChecker, GELUChecker, GEMMChecker, LayerNormChecker, \
    MatMulChecker, MulChecker, PassThroughTypeChecker, QuantChecker, ReduceLogSumExpChecker, ReduceMeanChecker, \
    ReduceSumChecker, ReluChecker, RequantShiftChecker, RQIntegerDivChecker, SigmoidChecker, SoftmaxChecker, \
    SplitChecker, debug_print_checker, gather_checker, max_pool_checker, pad_checker, reshape_checker, slice_checker, \
    transpose_checker

basic_transformer = CodeTransformation([ArgumentStructGeneration(), MemoryManagementGeneration(), FutureGeneration()])

reshape_skip_transformer = CodeTransformation(
    [ArgumentStructGeneration(), MemoryPassthroughGeneration(),
     FutureGeneration()])

basic_slice_bindings = [
    NodeBinding(
        slice_checker([
            pointer_class(type),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t)
        ], [pointer_class(type)]), SliceTemplate.reference_template, basic_transformer)
    for type in (*float_data_types, *integer_data_types)
]

basic_add_bindings = [
    NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                AddTemplate.reference_template, basic_transformer)
    for type1 in integer_data_types
    for type2 in integer_data_types
] + [
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatAddTemplate.reference_template, basic_transformer)
]

# using AddChecker since they are exactly the same
basic_sub_bindings = [
    NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                SubTemplate.reference_template, basic_transformer)
    for type1 in integer_data_types
    for type2 in integer_data_types
] + [
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSubTemplate.reference_template, basic_transformer)
]

basic_conv1d_bindings = [
    NodeBinding(ConvChecker(
        [pointer_class(type), pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                FloatConvTemplate.reference1d_template, basic_transformer) for type in float_data_types
] + [
    NodeBinding(ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                ConvTemplate.reference1d_template, basic_transformer)
]

basic_dw_conv1d_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    DWConvTemplate.reference1d_template, basic_transformer)

basic_conv2d_bindings = [
    NodeBinding(ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                ConvTemplate.reference2d_template, basic_transformer)
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatConvTemplate.reference2d_template,
        basic_transformer)
]

basic_dw_conv2d_bindings = [
    NodeBinding(ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                DWConvTemplate.reference2d_template, basic_transformer)
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatDWConvTemplate.reference2d_template,
        basic_transformer)
]

basic_debug_print_bindings = [
    NodeBinding(debug_print_checker([pointer_class(type)], [pointer_class(type)]),
                DebugPrintTemplate.reference_template, reshape_skip_transformer) for type in signed_integer_data_types
]

basic_gather_bindings = [
    NodeBinding(gather_checker([pointer_class(type), pointer_class(int32_t)], [pointer_class(type)]),
                GatherTemplate.reference_template, basic_transformer) for type in signed_integer_data_types
] + [
    NodeBinding(gather_checker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                GatherTemplate.reference_template, basic_transformer) for type in integer_data_types
]

basic_gelu_bindings = [
    NodeBinding(GELUChecker([pointer_class(int8_t)], [pointer_class(int32_t)]), iGELUTemplate.reference_template,
                basic_transformer)
] + [
    NodeBinding(GELUChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatGELUTemplate.reference_template, basic_transformer)
]

basic_gemm_bindings = [
    NodeBinding(
        GEMMChecker([pointer_class(int8_t), pointer_class(int8_t),
                     pointer_class(int32_t)], [pointer_class(int32_t)]), GemmTemplate.reference_template,
        basic_transformer)
] + [
    NodeBinding(
        GEMMChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatGemmTemplate.reference_template,
        basic_transformer)
]

basic_pow_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatPowTemplate.reference_template, basic_transformer),
]

basic_sqrt_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSqrtTemplate.reference_template, basic_transformer),
]

basic_div_bindings = [
    NodeBinding(DivChecker([pointer_class(int32_t), pointer_class(int32_t)], [pointer_class(int32_t)]),
                IntegerDivTemplate.reference_template, basic_transformer)
] + [
    NodeBinding(DivChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatDivTemplate.reference_template, basic_transformer)
]

basic_ita_softmax_binding = NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                        ITAMaxTemplate.reference_template, basic_transformer)

basic_ita_partial_softmax_binding = NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                                ITAPartialMaxTemplate.reference_template, basic_transformer)

basic_layer_norm_bindings = [
    NodeBinding(
        LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t),
                          pointer_class(int32_t)], [pointer_class(int8_t)]), iLayernormTemplate.reference_template,
        basic_transformer)
] + [
    NodeBinding(
        LayerNormChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)],
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)]), FloatLayernormTemplate.reference_template, basic_transformer)
]

basic_mat_mul_bindings = [
    NodeBinding(MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                MatMulTemplate.reference_template, basic_transformer)
] + [
    NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMatMulTemplate.reference_template, basic_transformer)
]

basic_max_pool1d_bindings = [
    NodeBinding(max_pool_checker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                MaxPoolTemplate.reference1d_template, basic_transformer)
] + [
    NodeBinding(max_pool_checker([pointer_class(type)], [pointer_class(type)]),
                FloatMaxPoolTemplate.reference1d_template, basic_transformer) for type in float_data_types
]

basic_max_pool2d_bindings = [
    NodeBinding(max_pool_checker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                MaxPoolTemplate.reference2d_template, basic_transformer)
] + [
    NodeBinding(max_pool_checker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMaxPoolTemplate.reference_template, basic_transformer)
]

basic_mul_bindings = [
    NodeBinding(MulChecker([pointer_class(type_a), pointer_class(type_b)], [pointer_class(int32_t)]),
                MulTemplate.reference_template, basic_transformer)
    for type_a, type_b in itertools.product(signed_integer_data_types, signed_integer_data_types)
] + [
    NodeBinding(MulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMulTemplate.reference_template, basic_transformer)
]

# Input types: data, pads (int64, opset 11+), constant_value (data type, opset 11+). The type checker zips the node
# inputs with these types, so the same bindings match the legacy single-input Pad and the 2- and 3-input forms.
# PadParser decodes pads / constant_value and excludes their tensors from deployment; declaring their types is still
# required because binding reads the type of every global node input.
basic_pad1d_bindings = [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                PadTemplate.reference1d_template, basic_transformer) for type in signed_integer_data_types
] + [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                FloatPadTemplate.reference1d_template, basic_transformer) for type in float_data_types
]

basic_pad2d_bindings = [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                PadTemplate.reference2d_template, basic_transformer) for type in signed_integer_data_types
] + [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                FloatPadTemplate.reference2d_template, basic_transformer) for type in float_data_types
]

basic_reduce_mean_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(type)], [pointer_class(type)]), ReduceMeanTemplate.reference_template,
                basic_transformer) for type in signed_integer_data_types
] + [
    # ONNX OPSET < 18
    NodeBinding(
        ReduceMeanChecker([pointer_class(float_type), pointer_class(integer_type)], [pointer_class(float_type)]),
        FloatReduceMeanTemplate.reference_template, basic_transformer)
    for integer_type in signed_integer_data_types
    for float_type in float_data_types
] + [
    # ONNX OPSET >= 18
    NodeBinding(ReduceMeanChecker([pointer_class(float_type)], [pointer_class(float_type)]),
                FloatReduceMeanTemplate.reference_template, basic_transformer) for float_type in float_data_types
]

basic_reduce_sum_bindings = [
    NodeBinding(ReduceSumChecker([pointer_class(type)], [pointer_class(int32_t)]), ReduceSumTemplate.reference_template,
                basic_transformer) for type in signed_integer_data_types
]

basic_reduce_log_sum_exp_bindings = [
    NodeBinding(ReduceLogSumExpChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatReduceLogSumExpTemplate.reference_template, basic_transformer)
]

basic_relu_binding = NodeBinding(ReluChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                                 FloatReluTemplate.reference_template, basic_transformer)

basic_reshape_bindings = [
    NodeBinding(reshape_checker([pointer_class(type), pointer_class(int32_t)], [pointer_class(type)]),
                ReshapeTemplate.reference_template, reshape_skip_transformer) for type in integer_data_types
] + [
    NodeBinding(reshape_checker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                ReshapeTemplate.reference_template, reshape_skip_transformer) for type in integer_data_types
]

basic_rqs_bindings = [
    NodeBinding(
        RequantShiftChecker([pointer_class(type), pointer_class(int32_t),
                             pointer_class(int32_t)], [pointer_class(int8_t)]), RequantShiftTemplate.reference_template,
        basic_transformer) for type in signed_integer_data_types
]

basic_rqs_gelu_binding = NodeBinding(
    GELUChecker([pointer_class(int8_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t),
                 pointer_class(int32_t)], [pointer_class(int8_t)]), RQSiGELUTemplate.reference_template,
    basic_transformer)

basic_rq_integer_div_binding = NodeBinding(
    RQIntegerDivChecker([
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), RQIntegerDivTemplate.reference_template, basic_transformer)

basic_softmax_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]), iSoftmaxTemplate.reference_template,
                basic_transformer)
] + [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSoftmaxTemplate.reference_template, basic_transformer)
]

basic_transpose_bindings = [
    NodeBinding(transpose_checker([pointer_class(type)], [pointer_class(type)]), TransposeTemplate.reference_template,
                basic_transformer) for type in integer_data_types
] + [
    NodeBinding(transpose_checker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                TransposeTemplate.reference_template, basic_transformer)
]

basic_i_rms_norm_binding = NodeBinding(
    LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t)], [pointer_class(int8_t)]),
    iRMSNormTemplate.reference_template, basic_transformer)

dummy_binding = NodeBinding(DummyChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                            DummyTemplate.reference_template, basic_transformer)

basic_concat_bindings = [
    NodeBinding(ConcatChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                ConcatTemplate.reference_template, basic_transformer) for type in integer_data_types
] + [
    NodeBinding(FloatConcatChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                ConcatTemplate.reference_template, basic_transformer)
]

basic_split_bindings = [
    NodeBinding(SplitChecker([pointer_class(type), pointer_class(int32_t)], [pointer_class(type)]),
                SplitTemplate.reference_template, basic_transformer) for type in integer_data_types + float_data_types
]

basic_quant_bindings = [
    NodeBinding(QuantChecker([pointer_class(float32_t)], [pointer_class(int8_t)]), QuantTemplate.reference_template,
                basic_transformer),
]

basic_dequant_bindings = [
    NodeBinding(DequantChecker([pointer_class(int8_t)], [pointer_class(float32_t)]), DequantTemplate.reference_template,
                basic_transformer),
] + [
    NodeBinding(DequantChecker([pointer_class(int32_t)], [pointer_class(float32_t)]),
                DequantTemplate.reference_template, basic_transformer),
]

basic_batch_norm_bindings = [
    NodeBinding(
        BatchNormChecker(
            [pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type)], [pointer_class(type)]), BatchNormalizationTemplate.reference_template,
        basic_transformer) for type in float_data_types
]

basic_conv_transpose1d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(dtype), pointer_class(dtype),
             pointer_class(dtype)],  # input, weight, bias
            [pointer_class(dtype)]),
        ConvTransposeTemplate.reference_template1d,
        basic_transformer) for dtype in float_data_types
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(dtype), pointer_class(dtype)],  # input, weight
            [pointer_class(dtype)]),
        ConvTransposeTemplate.reference_template1d,
        basic_transformer) for dtype in float_data_types
]

basic_conv_transpose2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(type), pointer_class(type), pointer_class(type)],  # input, weight, bias
            [pointer_class(type)]),
        ConvTransposeTemplate.reference_template2d,
        basic_transformer) for type in float_data_types
] + [
    NodeBinding(
        ConvChecker(
            [pointer_class(type), pointer_class(type)],  # input, weight
            [pointer_class(type)]),
        ConvTransposeTemplate.reference_template2d,
        basic_transformer) for type in float_data_types
]

basic_ceil_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatCeilTemplate.reference_template, basic_transformer),
]

basic_floor_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatFloorTemplate.reference_template, basic_transformer),
]

basic_clip_bindings = [
    NodeBinding(
        DummyChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatClipTemplate.reference_template,
        basic_transformer),
]

basic_exp_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatExpTemplate.reference_template, basic_transformer),
]

basic_tanh_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatTanhTemplate.reference_template, basic_transformer),
]

basic_sigmoid_bindings = [
    NodeBinding(SigmoidChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSigmoidTemplate.reference_template, basic_transformer),
]

basic_swish_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSwishTemplate.reference_template, basic_transformer),
]

basic_hard_sigmoid_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatHardSigmoidTemplate.reference_template, basic_transformer),
]

basic_hard_swish_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatHardSwishTemplate.reference_template, basic_transformer),
]

basic_elu_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatEluTemplate.reference_template, basic_transformer),
]

basic_selu_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSeluTemplate.reference_template, basic_transformer),
]

basic_leaky_relu_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatLeakyReluTemplate.reference_template, basic_transformer),
]

basic_instance_norm_bindings = [
    NodeBinding(
        DummyChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatInstanceNormTemplate.reference_template,
        basic_transformer),
]

basic_group_norm_bindings = [
    NodeBinding(
        DummyChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatGroupNormTemplate.reference_template,
        basic_transformer),
]

basic_average_pool1d_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatAveragePoolTemplate.reference_template1d, basic_transformer)
]

basic_average_pool2d_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatAveragePoolTemplate.reference_template2d, basic_transformer)
]

basic_global_average_pool_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatGlobalAveragePoolTemplate.reference_template, basic_transformer)
]

basic_global_max_pool_bindings = [
    NodeBinding(DummyChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatGlobalMaxPoolTemplate.reference_template, basic_transformer)
]

basic_col2_im_bindings = [
    NodeBinding(
        PassThroughTypeChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(type)]), Col2ImTemplate.reference_template, basic_transformer)
    for type in (int8_t, uint8_t, float32_t)
]

basic_scatter_bindings = [
    NodeBinding(
        PassThroughTypeChecker([pointer_class(type), pointer_class(int32_t),
                                pointer_class(type)], [pointer_class(type)]), ScatterTemplate.reference_template,
        basic_transformer) for type in (int8_t, uint8_t, float32_t)
]

basic_resize_bindings = [
    NodeBinding(PassThroughTypeChecker([pointer_class(type)], [pointer_class(type)]), ResizeTemplate.reference_template,
                basic_transformer) for type in (int8_t, uint8_t, float32_t)
]
