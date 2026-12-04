# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import itertools
from functools import partial

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.CodeTransformationPasses.Closure import ClosureGeneration
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration, \
    MemoryManagementGeneration, MemoryPassthroughGeneration
from Deeploy.CommonExtensions.DataTypes import float32_t, float_data_types, int8_t, int32_t, int64_t, \
    integer_data_types, signed_integer_data_types, uint8_t
from Deeploy.DeeployTypes import CodeTransformation, NodeBinding, NodeTemplate
from Deeploy.FutureExtension.Bindings.AutoFutureBinding import AutoFutureBinding
from Deeploy.FutureExtension.CodeTransformationPasses.FutureCodeTransformation import FutureGeneration
from Deeploy.MemoryLevelExtension.CodeTransformationPasses.Closure import MemoryAwareClosureGeneration
from Deeploy.Targets.Generic.Templates import AddTemplate, BatchNormalizationTemplate, ConcatTemplate, \
    DequantTemplate, FloatPadTemplate, FloatReduceLogSumExpTemplate, FloatReduceSumTemplate, GatherTemplate, \
    PadTemplate, QuantTemplate, RQSiGELUTemplate, iHardswishTemplate
from Deeploy.Targets.Generic.TypeCheckers import AddChecker, BatchNormChecker, ConcatChecker, ConvChecker, \
    DequantChecker, GELUChecker, GEMMChecker, HardswishChecker, LayerNormChecker, MatMulChecker, MulChecker, \
    QuantChecker, ReduceLogSumExpChecker, ReduceMeanChecker, ReluChecker, RQAddChecker, RQHardswishChecker, \
    SGDChecker, SoftmaxChecker, SoftmaxCrossEntropyLossChecker, gather_checker, pad_checker, reshape_checker, \
    slice_checker, transpose_checker
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPClusterSynch import PULPSynchCoresPass
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPClusterTiling import PULPClusterTiling
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPL3Tiling import PULPL3Tiling
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPMicrobenchmark import PULPMicrobenchmark
from Deeploy.Targets.PULPOpen.CodeTransformationPasses.PULPProfileUntiled import PULPProfileUntiled
from Deeploy.Targets.PULPOpen.DataTypes import pulp_dma_future
from Deeploy.Targets.PULPOpen.DMA.L3Dma import l3_dma_hack
from Deeploy.Targets.PULPOpen.DMA.MchanDma import MchanDma
from Deeploy.Targets.PULPOpen.Templates import ConvTemplate, ConvTransposeTemplate, DMASliceTemplate, \
    FloatAddTemplate, FloatConvTemplate, FloatGELUTemplate, FloatGemmTemplate, FloatLayernormTemplate, \
    FloatMatMulTemplate, FloatMaxPoolTemplate, FloatMulTemplate, FloatReduceMeanTemplate, FloatReluTemplate, \
    FloatSoftmaxTemplate, GEMMTemplate, MatrixVectorTemplate, MaxPoolTemplate, MulTemplate, Pad2DTemplate, \
    ReduceMeanTemplate, RequantShiftTemplate, ReshapeTemplate, RQAddTemplate, RQSiHardswishTemplate, SGDTemplate, \
    SliceTemplate, SoftmaxCrossEntropyLossTemplate, TallGEMMTemplate, TransposeTemplate, UniformRequantShiftTemplate, \
    iRMSNormTemplate, iSoftmaxTemplate
from Deeploy.Targets.PULPOpen.TypeCheckers import PULPConvChecker, PULPLinearChecker, PULPMaxPoolChecker, \
    PULPRequantShiftChecker
from Deeploy.TilingExtension.CodeTransformationPasses.TilingVariableReplacement import TilingVariableReplacement, \
    TilingVariableReplacementUpdate

_cluster_entry_closure_call_template = NodeTemplate("""
// ${closureName} CLOSURE CALL
static struct pi_cluster_task cluster_task;

pi_cluster_task(&cluster_task, ${closureName}, &${closureStructArgName});
cluster_task.stack_size = 5000;
cluster_task.slave_stack_size = 3800;
pi_cluster_send_task_to_cl(&cluster_dev, &cluster_task);
//pi_cluster_close(&cluster_dev);
""")

_cluster_fork_closure_call_template = NodeTemplate("""
pi_cl_team_fork(NUM_CORES, (void*)${closureName}, &${closureStructArgName});
""")

skip_transformer = CodeTransformation(
    [ArgumentStructGeneration(),
     MemoryPassthroughGeneration("L.*"),
     MemoryPassthroughGeneration(),
     FutureGeneration()])

function_call_closure = partial(ClosureGeneration, closure_suffix = "_closure")
cluster_closure = partial(ClosureGeneration,
                          closure_suffix = "_cluster_entry",
                          closure_call_template = _cluster_entry_closure_call_template)
fork_closure = partial(ClosureGeneration,
                       closure_suffix = "_cluster_fork",
                       closure_call_template = _cluster_fork_closure_call_template)

tiling_call_closure = partial(ClosureGeneration, closure_suffix = "_tiling_closure")
function_call_closure = partial(ClosureGeneration, closure_suffix = "_closure")
fork_closure = partial(ClosureGeneration,
                       closure_suffix = "_cluster_fork",
                       closure_call_template = _cluster_fork_closure_call_template)

memory_aware_cluster_closure = partial(MemoryAwareClosureGeneration,
                                       closure_suffix = "_cluster_entry",
                                       closure_call_template = _cluster_entry_closure_call_template,
                                       start_region = "L2",
                                       end_region = "L1")
memory_aware_function_call_closure = partial(MemoryAwareClosureGeneration,
                                             closure_suffix = "_closure",
                                             start_region = "L2",
                                             end_region = "L1")

l3_memory_aware_function_call_closure = partial(ClosureGeneration, closure_suffix = "_closure_L3")

memory_aware_fork_transformer = CodeTransformation([
    ArgumentStructGeneration(),
    fork_closure(generate_struct = False),
    FutureGeneration(),
    ArgumentStructGeneration(),
    MemoryManagementGeneration("L1"),
    function_call_closure(writeback = True),
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration()
])

fork_transformer = CodeTransformation([
    TilingVariableReplacement("L1"),
    tiling_call_closure(writeback = False),
    PULPSynchCoresPass(),
    fork_closure(writeback = False, generate_struct = True),
    TilingVariableReplacementUpdate("L1"),
    PULPClusterTiling("L2", "L1", MchanDma()),
    ArgumentStructGeneration(),
    MemoryManagementGeneration("L1"),
    TilingVariableReplacement("L2"),
    memory_aware_function_call_closure(writeback = False, generate_struct = True),
    PULPL3Tiling("L3", "L2", l3_dma_hack),
    PULPProfileUntiled(),
    ArgumentStructGeneration(),
    l3_memory_aware_function_call_closure(writeback = False),
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration("L3.*"),
    MemoryManagementGeneration(),
    PULPMicrobenchmark(),
])

cluster_transformer = CodeTransformation([
    TilingVariableReplacement("L1"),
    tiling_call_closure(writeback = False, generate_struct = True),
    TilingVariableReplacementUpdate("L1"),
    PULPClusterTiling("L2", "L1", MchanDma()),
    ArgumentStructGeneration(),
    MemoryManagementGeneration("L1"),
    TilingVariableReplacement("L2"),
    memory_aware_function_call_closure(writeback = False, generate_struct = True),
    PULPL3Tiling("L3", "L2", l3_dma_hack),
    PULPProfileUntiled(),
    ArgumentStructGeneration(),
    l3_memory_aware_function_call_closure(writeback = False),
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration("L3.*"),
    MemoryManagementGeneration(),
    PULPMicrobenchmark(),
])

simple_transformer = CodeTransformation([
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration("L3.*"),
    MemoryManagementGeneration(),
])

pulp_dma_slice_bindings = [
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

pulp_slice_bindings = [
    NodeBinding(
        slice_checker(
            [
                pointer_class(float_type),  # data_in
                pointer_class(int_type),  # starts
                pointer_class(int_type),  # ends
                pointer_class(int_type),  # axes
                pointer_class(int_type)  # steps
            ],
            [pointer_class(float_type)]),
        SliceTemplate.reference_template,
        fork_transformer) for float_type in float_data_types for int_type in integer_data_types
]

pulp_reshape_bindings = [
    NodeBinding(reshape_checker([pointer_class(type), pointer_class(int64_t)], [pointer_class(type)]),
                ReshapeTemplate.reference_template, skip_transformer) for type in integer_data_types + float_data_types
]

pulp_batch_norm_bindings = [
    NodeBinding(
        BatchNormChecker(
            [pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type)], [pointer_class(type)]), BatchNormalizationTemplate.reference_template,
        fork_transformer) for type in float_data_types
]

# Input types: data, pads (int64, opset 11+), constant_value (data type, opset 11+). The type checker zips the node
# inputs with these types, so the same bindings match the legacy single-input Pad and the 2- and 3-input forms.
# PadParser decodes pads / constant_value and excludes their tensors from deployment and tiling; declaring their
# types is still required because binding reads the type of every global node input.
pulp_pad1d_bindings = [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                PadTemplate.reference1d_template, fork_transformer) for type in integer_data_types
] + [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                FloatPadTemplate.reference1d_template, fork_transformer) for type in float_data_types
]

pulp_pad2d_bindings = [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                Pad2DTemplate.reference_int2d_template, fork_transformer) for type in integer_data_types
] + [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                Pad2DTemplate.reference_float2d_template, fork_transformer) for type in float_data_types
]

pulp_rq_add_bindings = [
    NodeBinding(RQAddChecker([pointer_class(_type), pointer_class(_type2)], [pointer_class(_type3)]),
                RQAddTemplate.reference_template, fork_transformer)
    for _type in [int8_t, uint8_t]
    for _type2 in [int8_t, uint8_t]
    for _type3 in [int8_t, uint8_t]
]

pulp_add_bindings = [
    NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                AddTemplate.reference_template, fork_transformer)
    for type1 in integer_data_types
    for type2 in integer_data_types
] + [
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatAddTemplate.reference_template, fork_transformer)
]

pulp_rqs_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(type1),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(type2)]), ConvTemplate.pulp_conv2d_8_template, fork_transformer)
    for type1, type2 in zip([int8_t, int8_t, uint8_t, uint8_t], [int8_t, uint8_t, int8_t, uint8_t])
]

# only the u8/u8/i8 kernel writes channels-first; the other signatures stay on
# PULPRQSConv2DBindings, whose parser gate rejects them
pulp_rqs_pw_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(uint8_t),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(uint8_t)]), ConvTemplate.pulp_pw_conv2d_8_template, fork_transformer)
]

pulp_rqs_stem_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(uint8_t),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(uint8_t)]), ConvTemplate.pulp_stem_conv2d_8_template, fork_transformer)
]

pulp_rqs_dw_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(type1),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(type2)]), ConvTemplate.pulp_dw_conv2d_8_template, fork_transformer)
    for type1, type2 in zip([int8_t, int8_t, uint8_t, uint8_t], [int8_t, uint8_t, int8_t, uint8_t])
]

pulp_rqs_gemm_8_binding = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), GEMMTemplate.pulp_gemm_8_template,
        fork_transformer)
    for type1, type2 in zip([int8_t, uint8_t, int8_t, uint8_t], [int8_t, uint8_t, uint8_t, int8_t])
]

pulp_float_gemm_bindings = [
    NodeBinding(
        GEMMChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatGemmTemplate.reference_template,
        fork_transformer)
]

pulp_float_conv2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatConvTemplate.reference2d_im2col_template,
        fork_transformer)
]

pulp_float_dw_conv2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(float_type), pointer_class(float_type),
             pointer_class(float_type)], [pointer_class(float_type)]),
        FloatConvTemplate.reference_dw_2d_im2col_template, fork_transformer) for float_type in float_data_types
]

pulp_float_conv_transpose2d_bindings = [
    NodeBinding(ConvChecker(
        [pointer_class(type), pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                ConvTransposeTemplate.reference2d_template, fork_transformer) for type in float_data_types
] + [
    NodeBinding(ConvChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                ConvTransposeTemplate.reference2d_template, fork_transformer) for type in float_data_types
]

pulp_rqs_matrix_vec_bindings = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), MatrixVectorTemplate.reference_template,
        fork_transformer) for type1, type2 in zip([int8_t], [int8_t])
]

pulp_rqs_tall_gemm_bindings = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), TallGEMMTemplate.reference_template,
        fork_transformer) for type1, type2 in zip([int8_t], [int8_t])
]

pulp_rqs_gemm_bindings = pulp_rqs_gemm_8_binding

pulp_max_pool1d_bindings = [
    NodeBinding(PULPMaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                MaxPoolTemplate.pulp_max_pool1d_8_template, fork_transformer) for type in [int8_t, uint8_t]
]

pulp_max_pool2d_bindings = [
    NodeBinding(PULPMaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                MaxPoolTemplate.pulp_max_pool2d_8_template, fork_transformer) for type in [int8_t, uint8_t]
] + [
    NodeBinding(PULPMaxPoolChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMaxPoolTemplate.reference_template, fork_transformer)
]

pulp_rqs_conv1d_bindings = [
    NodeBinding(
        PULPConvChecker([pointer_class(_type),
                         pointer_class(int8_t),
                         pointer_class(int32_t),
                         pointer_class(int32_t)], [pointer_class(_type)]),
        ConvTemplate.pulp_conv1d_8_template,
        fork_transformer,
    ) for _type in (int8_t, uint8_t)
]

pulp_dw_conv1d_binding = NodeBinding(
    PULPConvChecker([pointer_class(int8_t),
                     pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), ConvTemplate.pulp_dw_conv1d_8_template,
    fork_transformer)

pulp_mat_mul_bindings = [
    NodeBinding(MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                GEMMTemplate.pulp_mm_8_template, cluster_transformer)
] + [
    NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMatMulTemplate.reference_template, fork_transformer)
]

pulp_reduce_mean_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(type)], [pointer_class(type)]), ReduceMeanTemplate.reference_template,
                cluster_transformer) for type in integer_data_types
] + [
    NodeBinding(
        ReduceMeanChecker([pointer_class(float_type), pointer_class(integer_type)], [pointer_class(float_type)]),
        FloatReduceMeanTemplate.reference_template, fork_transformer)
    for integer_type in signed_integer_data_types
    for float_type in float_data_types
]

pulp_reduce_sum_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatReduceSumTemplate.reference_template, cluster_transformer)
]

pulp_reduce_log_sum_exp_bindings = [
    NodeBinding(ReduceLogSumExpChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatReduceLogSumExpTemplate.reference_template, fork_transformer)
]

pulp_uniform_rqs_bindings = [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), UniformRequantShiftTemplate.reference_template,
        fork_transformer) for type in integer_data_types
]

pulp_rqs_bindings = [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), RequantShiftTemplate.reference_template,
        fork_transformer) for type in integer_data_types
] + [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(uint8_t)]), RequantShiftTemplate.reference_template,
        fork_transformer) for type in integer_data_types
]

pulp_softmax_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(_type)], [pointer_class(uint8_t)]), iSoftmaxTemplate.reference_template,
                fork_transformer) for _type in [int8_t, uint8_t]
] + [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSoftmaxTemplate.reference_template, fork_transformer)
]

pulp_softmax_grad_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatSoftmaxTemplate.reference_gradient_template, fork_transformer)
]

pulp_softmax_cross_entropy_loss_bindings = [
    NodeBinding(
        SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
        SoftmaxCrossEntropyLossTemplate.reference_template, fork_transformer) for type in integer_data_types
]

pulp_softmax_cross_entropy_loss_grad_bindings = [
    NodeBinding(
        SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
        SoftmaxCrossEntropyLossTemplate.reference_gradient_template, fork_transformer) for type in integer_data_types
]

pulp_sgd_bindings = [
    NodeBinding(SGDChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                SGDTemplate.reference_template, fork_transformer)
]

pulp_transpose_bindings = [
    NodeBinding(transpose_checker([pointer_class(type)], [pointer_class(type)]), TransposeTemplate.reference_template,
                fork_transformer) for type in integer_data_types
] + [
    NodeBinding(transpose_checker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                TransposeTemplate.reference_template, fork_transformer)
]

pulp_concat_bindings = [
    NodeBinding(ConcatChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                ConcatTemplate.reference_template, cluster_transformer) for type in integer_data_types
] + [
    NodeBinding(ConcatChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                ConcatTemplate.reference_template, cluster_transformer)
]

pulp_i_rms_norm_bindings = [
    NodeBinding(LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t)], [pointer_class(int8_t)]),
                iRMSNormTemplate.reference_template, fork_transformer)
]

pulp_i_hardswish_bindings = [
    NodeBinding(HardswishChecker([pointer_class(int8_t)], [pointer_class(int32_t)]),
                iHardswishTemplate.reference_template, cluster_transformer)
]
pulp_rqs_i_hardswish_bindings = [
    NodeBinding(
        RQHardswishChecker(
            [pointer_class(int8_t),
             pointer_class(int32_t),
             pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), RQSiHardswishTemplate.reference_template,
        fork_transformer)
]

pulp_i_rqs_gelu_bindings = [
    NodeBinding(
        GELUChecker([pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), RQSiGELUTemplate.reference_template,
        cluster_transformer)
]

pulp_mul_bindings = [
    NodeBinding(MulChecker([pointer_class(type_a), pointer_class(type_b)], [pointer_class(int32_t)]),
                MulTemplate.reference_template, fork_transformer)
    for type_a, type_b in itertools.product(signed_integer_data_types, signed_integer_data_types)
] + [
    NodeBinding(MulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMulTemplate.reference_template, fork_transformer)
]

pulp_relu_binding = NodeBinding(ReluChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                                FloatReluTemplate.reference_template, fork_transformer)

pulp_layernorm_binding = NodeBinding(
    LayerNormChecker(
        [pointer_class(float32_t), pointer_class(float32_t),
         pointer_class(float32_t)], [pointer_class(float32_t)]), FloatLayernormTemplate.reference_template,
    fork_transformer)

pulp_layernorm_grad_binding = NodeBinding(
    LayerNormChecker(
        [pointer_class(float32_t),
         pointer_class(float32_t),
         pointer_class(float32_t),
         pointer_class(float32_t)], [pointer_class(float32_t)]), FloatLayernormTemplate.reference_grad_template,
    fork_transformer)

pulp_float_gelu_binding = NodeBinding(
    GELUChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
    FloatGELUTemplate.reference_template, fork_transformer)

pulp_float_gelu_grad_binding = NodeBinding(
    GELUChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
    FloatGELUTemplate.reference_grad_template, fork_transformer)

pulp_gather_bindings = [
    NodeBinding(gather_checker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                GatherTemplate.reference_template, fork_transformer) for type in integer_data_types
]

basic_quant_bindings = [
    NodeBinding(QuantChecker([pointer_class(float32_t)], [pointer_class(int8_t)]), QuantTemplate.reference_template,
                fork_transformer),
]

basic_dequant_bindings = [
    NodeBinding(DequantChecker([pointer_class(int8_t)], [pointer_class(float32_t)]), DequantTemplate.reference_template,
                fork_transformer),
] + [
    NodeBinding(DequantChecker([pointer_class(int32_t)], [pointer_class(float32_t)]),
                DequantTemplate.reference_template, fork_transformer),
]
