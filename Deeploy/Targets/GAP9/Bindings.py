# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""
GAP9-specific bindings using cl_dma.h API instead of low-level MCHAN.

This module provides GAP9-specific DMA and code transformations that use
the PMSIS standard cl_dma API for better portability and cleaner code.
"""

import itertools

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration, \
    MemoryManagementGeneration, MemoryPassthroughGeneration
from Deeploy.CommonExtensions.DataTypes import float32_t, float_data_types, int8_t, int32_t, int64_t, \
    integer_data_types, signed_integer_data_types, uint8_t
from Deeploy.DeeployTypes import CodeTransformation, NodeBinding
from Deeploy.FutureExtension.Bindings.AutoFutureBinding import AutoFutureBinding
from Deeploy.FutureExtension.CodeTransformationPasses.FutureCodeTransformation import FutureGeneration
from Deeploy.Targets.GAP9.DMA.L3Dma import gap9_l3_dma_hack
from Deeploy.Targets.GAP9.DMA.MchanDma import GAP9MchanDma
# Import templates from PULPOpen and Generic
from Deeploy.Targets.Generic.Templates import AddTemplate, ConcatTemplate, DequantTemplate, FloatReduceMeanTemplate, \
    FloatReduceSumTemplate, GatherTemplate, QuantTemplate, RQSiGELUTemplate, SliceTemplate, iHardswishTemplate
from Deeploy.Targets.Generic.TypeCheckers import AddChecker, ConcatChecker, ConvChecker, DequantChecker, GELUChecker, \
    GEMMChecker, HardswishChecker, LayerNormChecker, MatMulChecker, MulChecker, QuantChecker, ReduceMeanChecker, \
    ReluChecker, RQAddChecker, RQHardswishChecker, SGDChecker, SoftmaxChecker, SoftmaxCrossEntropyLossChecker, \
    gather_checker, reshape_checker, slice_checker, transpose_checker
from Deeploy.Targets.PULPOpen.Bindings import fork_closure, l3_memory_aware_function_call_closure, \
    memory_aware_fork_transformer, memory_aware_function_call_closure, tiling_call_closure
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPClusterSynch import PULPSynchCoresPass
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPClusterTiling import PULPClusterTiling
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPL3Tiling import PULPL3Tiling
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPProfileUntiled import PULPProfileUntiled
from Deeploy.Targets.PULPOpen.DataTypes import pulp_dma_future
from Deeploy.Targets.PULPOpen.Templates import ConvTemplate, DMASliceTemplate, FloatAddTemplate, FloatConvTemplate, \
    FloatGELUTemplate, FloatGemmTemplate, FloatLayernormTemplate, FloatMatMulTemplate, FloatMaxPoolTemplate, \
    FloatMulTemplate, FloatReluTemplate, FloatSoftmaxTemplate, GEMMTemplate, MatrixVectorTemplate, MaxPoolTemplate, \
    MulTemplate, ReduceMeanTemplate, RequantShiftTemplate, ReshapeTemplate, RQAddTemplate, RQSiHardswishTemplate, \
    SGDTemplate, SoftmaxCrossEntropyLossTemplate, TallGEMMTemplate, TransposeTemplate, UniformRequantShiftTemplate, \
    iRMSNormTemplate, iSoftmaxTemplate
from Deeploy.Targets.PULPOpen.TypeCheckers import PULPConvChecker, PULPLinearChecker, PULPMaxPoolChecker, \
    PULPRequantShiftChecker
from Deeploy.TilingExtension.CodeTransformationPasses.TilingVariableReplacement import TilingVariableReplacement, \
    TilingVariableReplacementUpdate

# GAP9-specific transformer using cl_dma.h API
gap9_transformer = CodeTransformation([
    TilingVariableReplacement("L1"),
    tiling_call_closure(writeback = False),
    PULPSynchCoresPass(),
    fork_closure(writeback = False, generate_struct = True),
    TilingVariableReplacementUpdate("L1"),
    PULPClusterTiling("L2", "L1", GAP9MchanDma()),  # Use GAP9MchanDma instead of ClDma
    ArgumentStructGeneration(),
    MemoryManagementGeneration("L1"),
    TilingVariableReplacement("L2"),
    memory_aware_function_call_closure(writeback = False, generate_struct = True),
    PULPL3Tiling("L3", "L2", gap9_l3_dma_hack),  # Use GAP9-specific L3 DMA
    PULPProfileUntiled(),
    ArgumentStructGeneration(),
    l3_memory_aware_function_call_closure(writeback = False),
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration("L3.*"),
    MemoryManagementGeneration(),
])

# GAP9-specific cluster transformer using cl_dma.h API
gap9_cluster_transformer = CodeTransformation([
    TilingVariableReplacement("L1"),
    tiling_call_closure(writeback = False, generate_struct = True),
    TilingVariableReplacementUpdate("L1"),
    PULPClusterTiling("L2", "L1", GAP9MchanDma()),  # Use GAP9MchanDma instead of ClDma
    ArgumentStructGeneration(),
    MemoryManagementGeneration("L1"),
    TilingVariableReplacement("L2"),
    memory_aware_function_call_closure(writeback = False, generate_struct = True),
    PULPL3Tiling("L3", "L2", gap9_l3_dma_hack),  # Use GAP9-specific L3 DMA
    PULPProfileUntiled(),
    ArgumentStructGeneration(),
    l3_memory_aware_function_call_closure(writeback = False),
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration("L3.*"),
    MemoryManagementGeneration(),
])

# Simple transformer for non-tiling cases
gap9_simple_transformer = CodeTransformation([
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration("L3.*"),
    MemoryManagementGeneration(),
])

# Skip transformer (no DMA operations)
gap9_skip_transformer = CodeTransformation(
    [ArgumentStructGeneration(),
     MemoryPassthroughGeneration("L.*"),
     MemoryPassthroughGeneration(),
     FutureGeneration()])

# ===============================================================================
# GAP9-specific bindings using ClDma instead of MchanDma
# All bindings below use GAP9Transformer or GAP9ClusterTransformer
# ===============================================================================

gap9_dma_slice_bindings = [
    AutoFutureBinding(
        slice_checker([
            pointer_class(type),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t)
        ], [pulp_dma_future(underlying_type = type)]), DMASliceTemplate.reference_template,
        memory_aware_fork_transformer) for type in integer_data_types
]

gap9_slice_bindings = [
    NodeBinding(
        slice_checker([
            pointer_class(type),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t),
            pointer_class(uint8_t)
        ], [pointer_class(type)]), SliceTemplate.reference_template, gap9_transformer) for type in float_data_types
]

gap9_reshape_bindings = [
    NodeBinding(reshape_checker([pointer_class(type), pointer_class(int64_t)], [pointer_class(type)]),
                ReshapeTemplate.reference_template, gap9_skip_transformer)
    for type in integer_data_types + float_data_types
]

gap9_rq_add_bindings = [
    NodeBinding(RQAddChecker([pointer_class(_type), pointer_class(_type2)], [pointer_class(_type3)]),
                RQAddTemplate.reference_template, gap9_transformer)
    for _type in [int8_t, uint8_t]
    for _type2 in [int8_t, uint8_t]
    for _type3 in [int8_t, uint8_t]
]

gap9_add_bindings = [
    NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                AddTemplate.reference_template, gap9_transformer)
    for type1 in integer_data_types
    for type2 in integer_data_types
] + [
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatAddTemplate.reference_template, gap9_transformer)
]

gap9_rqs_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(type1),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(type2)]), ConvTemplate.pulp_conv2d_8_template, gap9_transformer)
    for type1, type2 in zip([int8_t, int8_t, uint8_t, uint8_t], [int8_t, uint8_t, int8_t, uint8_t])
]

# only the u8/u8/i8 kernels write channels-first; the other signatures stay on
# GAP9RQSConv2DBindings, whose parser gate rejects them
gap9_rqs_pw_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(uint8_t),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(uint8_t)]), ConvTemplate.pulp_pw_conv2d_8_template, gap9_transformer)
]

gap9_rqs_stem_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(uint8_t),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(uint8_t)]), ConvTemplate.pulp_stem_conv2d_8_template, gap9_transformer)
]

gap9_rqs_dw_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(type1),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(type2)]), ConvTemplate.pulp_dw_conv2d_8_template, gap9_transformer)
    for type1, type2 in zip([int8_t, int8_t, uint8_t, uint8_t], [int8_t, uint8_t, int8_t, uint8_t])
]

gap9_rqs_gemm_8_binding = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), GEMMTemplate.pulp_gemm_8_template,
        gap9_transformer)
    for type1, type2 in zip([int8_t, uint8_t, int8_t, uint8_t], [int8_t, uint8_t, uint8_t, int8_t])
]

gap9_float_gemm_bindings = [
    NodeBinding(
        GEMMChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatGemmTemplate.reference_template,
        gap9_transformer)
]

gap9_float_conv2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatConvTemplate.reference2d_im2col_template,
        gap9_transformer)
]

gap9_float_dw_conv2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(float_type), pointer_class(float_type),
             pointer_class(float_type)], [pointer_class(float_type)]),
        FloatConvTemplate.reference_dw_2d_im2col_template, gap9_transformer) for float_type in float_data_types
]

gap9_rqs_matrix_vec_bindings = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), MatrixVectorTemplate.reference_template,
        gap9_transformer) for type1, type2 in zip([int8_t], [int8_t])
]

gap9_rqs_tall_gemm_bindings = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), TallGEMMTemplate.reference_template,
        gap9_transformer) for type1, type2 in zip([int8_t], [int8_t])
]

gap9_rqs_gemm_bindings = gap9_rqs_gemm_8_binding

gap9_max_pool2d_bindings = [
    NodeBinding(PULPMaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                MaxPoolTemplate.pulp_max_pool2d_8_template, gap9_transformer) for type in [int8_t, uint8_t]
] + [
    NodeBinding(PULPMaxPoolChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMaxPoolTemplate.reference_template, gap9_transformer)
]

gap9_conv1d_binding = NodeBinding(
    PULPConvChecker([pointer_class(int8_t),
                     pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), ConvTemplate.pulp_conv1d_8_template,
    gap9_transformer)

gap9_dw_conv1d_binding = NodeBinding(
    PULPConvChecker([pointer_class(int8_t),
                     pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), ConvTemplate.pulp_dw_conv1d_8_template,
    gap9_transformer)

gap9_mat_mul_bindings = [
    NodeBinding(MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                GEMMTemplate.pulp_mm_8_template, gap9_cluster_transformer)
] + [
    NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMatMulTemplate.reference_template, gap9_transformer)
]

gap9_reduce_mean_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(type)], [pointer_class(type)]), ReduceMeanTemplate.reference_template,
                gap9_cluster_transformer) for type in integer_data_types
] + [
    NodeBinding(
        ReduceMeanChecker([pointer_class(float_type), pointer_class(integer_type)], [pointer_class(float_type)]),
        FloatReduceMeanTemplate.reference_template, gap9_cluster_transformer)
    for integer_type in signed_integer_data_types
    for float_type in float_data_types
]

gap9_reduce_sum_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatReduceSumTemplate.reference_template, gap9_cluster_transformer)
]

gap9_uniform_rqs_bindings = [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), UniformRequantShiftTemplate.reference_template,
        gap9_transformer) for type in integer_data_types
]

gap9_rqs_bindings = [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), RequantShiftTemplate.reference_template,
        gap9_transformer) for type in integer_data_types
] + [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(uint8_t)]), RequantShiftTemplate.reference_template,
        gap9_transformer) for type in integer_data_types
]

gap9_softmax_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(_type)], [pointer_class(uint8_t)]), iSoftmaxTemplate.reference_template,
                gap9_transformer) for _type in [int8_t, uint8_t]
] + [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSoftmaxTemplate.reference_template, gap9_transformer)
]

gap9_softmax_grad_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSoftmaxTemplate.reference_gradient_template, gap9_transformer)
]

gap9_softmax_cross_entropy_loss_bindings = [
    NodeBinding(
        SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
        SoftmaxCrossEntropyLossTemplate.reference_template, gap9_transformer) for type in integer_data_types
]

gap9_softmax_cross_entropy_loss_grad_bindings = [
    NodeBinding(
        SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
        SoftmaxCrossEntropyLossTemplate.reference_gradient_template, gap9_transformer) for type in integer_data_types
]

gap9_sgd_bindings = [
    NodeBinding(SGDChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                SGDTemplate.reference_template, gap9_transformer)
]

gap9_transpose_bindings = [
    NodeBinding(transpose_checker([pointer_class(type)], [pointer_class(type)]), TransposeTemplate.reference_template,
                gap9_transformer) for type in integer_data_types
] + [
    NodeBinding(transpose_checker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                TransposeTemplate.reference_template, gap9_transformer)
]

gap9_concat_bindings = [
    NodeBinding(ConcatChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                ConcatTemplate.reference_template, gap9_cluster_transformer) for type in integer_data_types
]

gap9i_rms_norm_bindings = [
    NodeBinding(LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t)], [pointer_class(int8_t)]),
                iRMSNormTemplate.reference_template, gap9_transformer)
]

gap9i_hardswish_bindings = [
    NodeBinding(HardswishChecker([pointer_class(int8_t)], [pointer_class(int32_t)]),
                iHardswishTemplate.reference_template, gap9_cluster_transformer)
]

gap9_rqs_i_hardswish_bindings = [
    NodeBinding(
        RQHardswishChecker(
            [pointer_class(int8_t),
             pointer_class(int32_t),
             pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), RQSiHardswishTemplate.reference_template,
        gap9_transformer)
]

gap9i_rqs_gelu_bindings = [
    NodeBinding(
        GELUChecker([pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), RQSiGELUTemplate.reference_template,
        gap9_cluster_transformer)
]

gap9_mul_bindings = [
    NodeBinding(MulChecker([pointer_class(type_a), pointer_class(type_b)], [pointer_class(int32_t)]),
                MulTemplate.reference_template, gap9_transformer)
    for type_a, type_b in itertools.product(signed_integer_data_types, signed_integer_data_types)
] + [
    NodeBinding(MulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMulTemplate.reference_template, gap9_transformer)
]

gap9_relu_binding = NodeBinding(ReluChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                                FloatReluTemplate.reference_template, gap9_transformer)

gap9_layernorm_binding = NodeBinding(
    LayerNormChecker(
        [pointer_class(float32_t), pointer_class(float32_t),
         pointer_class(float32_t)], [pointer_class(float32_t)]), FloatLayernormTemplate.reference_template,
    gap9_transformer)

gap9_float_gelu_binding = NodeBinding(
    GELUChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
    FloatGELUTemplate.reference_template, gap9_transformer)

gap9_gather_bindings = [
    NodeBinding(gather_checker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                GatherTemplate.reference_template, gap9_transformer) for type in integer_data_types
]

gap9_quant_bindings = [
    NodeBinding(QuantChecker([pointer_class(float32_t)], [pointer_class(int8_t)]), QuantTemplate.reference_template,
                gap9_transformer),
]

gap9_dequant_bindings = [
    NodeBinding(DequantChecker([pointer_class(int8_t)], [pointer_class(float32_t)]), DequantTemplate.reference_template,
                gap9_transformer),
] + [
    NodeBinding(DequantChecker([pointer_class(int32_t)], [pointer_class(float32_t)]),
                DequantTemplate.reference_template, gap9_transformer),
]
