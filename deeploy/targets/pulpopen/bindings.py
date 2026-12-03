# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import itertools
from functools import partial

from deeploy.abstract_data_types import pointer_class
from deeploy.common.code_transformation_passes.closure import ClosureGeneration
from deeploy.common.code_transformation_passes.memory_allocation import ArgumentStructGeneration, \
    MemoryManagementGeneration, MemoryPassthroughGeneration
from deeploy.common.data_types import float32_t, float_data_types, int8_t, int32_t, int64_t, integer_data_types, \
    signed_integer_data_types, uint8_t
from deeploy.deeploy_types import CodeTransformation, NodeBinding, NodeTemplate
from deeploy.futures.bindings.auto_future_binding import AutoFutureBinding
from deeploy.futures.code_transformation_passes.future_code_transformation import FutureGeneration
from deeploy.memory.code_transformation_passes.closure import MemoryAwareClosureGeneration
from deeploy.targets.generic.templates import add_template, batch_normalization_template, concat_template, \
    dequant_template, float_pad_template, float_reduce_log_sum_exp_template, float_reduce_sum_template, \
    gather_template, i_hardswish_template, pad_template, quant_template, rqs_i_gelu_template
from deeploy.targets.generic.type_checkers import AddChecker, BatchNormChecker, ConcatChecker, ConvChecker, \
    DequantChecker, GELUChecker, GEMMChecker, HardswishChecker, LayerNormChecker, MatMulChecker, MulChecker, \
    QuantChecker, ReduceLogSumExpChecker, ReduceMeanChecker, ReluChecker, RQAddChecker, RQHardswishChecker, \
    SGDChecker, SoftmaxChecker, SoftmaxCrossEntropyLossChecker, gather_checker, pad_checker, reshape_checker, \
    slice_checker, transpose_checker
from deeploy.targets.pulpopen.code_transformation_passes.pulp_cluster_synch import PULPSynchCoresPass
from deeploy.targets.pulpopen.code_transformation_passes.pulp_cluster_tiling import PULPClusterTiling
from deeploy.targets.pulpopen.code_transformation_passes.pulp_l3_tiling import PULPL3Tiling
from deeploy.targets.pulpopen.code_transformation_passes.pulp_microbenchmark import PULPMicrobenchmark
from deeploy.targets.pulpopen.code_transformation_passes.pulp_profile_untiled import PULPProfileUntiled
from deeploy.targets.pulpopen.data_types import pulp_dma_future
from deeploy.targets.pulpopen.dma.l3_dma import l3_dma_hack
from deeploy.targets.pulpopen.dma.mchan_dma import MchanDma
from deeploy.targets.pulpopen.templates import conv_template, conv_transpose_template, dma_slice_template, \
    float_add_template, float_conv_template, float_gelu_template, float_gemm_template, float_layernorm_template, \
    float_mat_mul_template, float_max_pool_template, float_mul_template, float_reduce_mean_template, \
    float_relu_template, float_softmax_template, gemm_template, i_rms_norm_template, i_softmax_template, \
    matrix_vector_template, max_pool_template, mul_template, pad2d_template, reduce_mean_template, \
    requant_shift_template, reshape_template, rq_add_template, rqs_i_hardswish_template, sgd_template, slice_template, \
    softmax_cross_entropy_loss_template, tall_gemm_template, transpose_template, uniform_requant_shift_template
from deeploy.targets.pulpopen.type_checkers import PULPConvChecker, PULPLinearChecker, PULPMaxPoolChecker, \
    PULPRequantShiftChecker
from deeploy.tiling.code_transformation_passes.tiling_variable_replacement import TilingVariableReplacement, \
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
        ], [pulp_dma_future(underlying_type = type)]), dma_slice_template.reference_template,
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
        slice_template.reference_template,
        fork_transformer) for float_type in float_data_types for int_type in integer_data_types
]

pulp_reshape_bindings = [
    NodeBinding(reshape_checker([pointer_class(type), pointer_class(int64_t)], [pointer_class(type)]),
                reshape_template.reference_template, skip_transformer) for type in integer_data_types + float_data_types
]

pulp_batch_norm_bindings = [
    NodeBinding(
        BatchNormChecker(
            [pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type),
             pointer_class(type)], [pointer_class(type)]), batch_normalization_template.reference_template,
        fork_transformer) for type in float_data_types
]

# Input types: data, pads (int64, opset 11+), constant_value (data type, opset 11+). The type checker zips the node
# inputs with these types, so the same bindings match the legacy single-input Pad and the 2- and 3-input forms.
# PadParser decodes pads / constant_value and excludes their tensors from deployment and tiling; declaring their
# types is still required because binding reads the type of every global node input.
pulp_pad1d_bindings = [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                pad_template.reference1d_template, fork_transformer) for type in integer_data_types
] + [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                float_pad_template.reference1d_template, fork_transformer) for type in float_data_types
]

pulp_pad2d_bindings = [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                pad2d_template.reference_int2d_template, fork_transformer) for type in integer_data_types
] + [
    NodeBinding(pad_checker(
        [pointer_class(type), pointer_class(int64_t), pointer_class(type)], [pointer_class(type)]),
                pad2d_template.reference_float2d_template, fork_transformer) for type in float_data_types
]

pulp_rq_add_bindings = [
    NodeBinding(RQAddChecker([pointer_class(_type), pointer_class(_type2)], [pointer_class(_type3)]),
                rq_add_template.reference_template, fork_transformer)
    for _type in [int8_t, uint8_t]
    for _type2 in [int8_t, uint8_t]
    for _type3 in [int8_t, uint8_t]
]

pulp_add_bindings = [
    NodeBinding(AddChecker([pointer_class(type1), pointer_class(type2)], [pointer_class(int32_t)]),
                add_template.reference_template, fork_transformer)
    for type1 in integer_data_types
    for type2 in integer_data_types
] + [
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_add_template.reference_template, fork_transformer)
]

pulp_rqs_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(type1),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(type2)]), conv_template.pulp_conv2d_8_template, fork_transformer)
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
        ], [pointer_class(uint8_t)]), conv_template.pulp_pw_conv2d_8_template, fork_transformer)
]

pulp_rqs_stem_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(uint8_t),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(uint8_t)]), conv_template.pulp_stem_conv2d_8_template, fork_transformer)
]

pulp_rqs_dw_conv2d_bindings = [
    NodeBinding(
        PULPConvChecker([
            pointer_class(type1),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(type2)]), conv_template.pulp_dw_conv2d_8_template, fork_transformer)
    for type1, type2 in zip([int8_t, int8_t, uint8_t, uint8_t], [int8_t, uint8_t, int8_t, uint8_t])
]

pulp_rqs_gemm_8_binding = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), gemm_template.pulp_gemm_8_template,
        fork_transformer)
    for type1, type2 in zip([int8_t, uint8_t, int8_t, uint8_t], [int8_t, uint8_t, uint8_t, int8_t])
]

pulp_float_gemm_bindings = [
    NodeBinding(
        GEMMChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_gemm_template.reference_template,
        fork_transformer)
]

pulp_float_conv2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_conv_template.reference2d_im2col_template,
        fork_transformer)
]

pulp_float_dw_conv2d_bindings = [
    NodeBinding(
        ConvChecker(
            [pointer_class(float_type), pointer_class(float_type),
             pointer_class(float_type)], [pointer_class(float_type)]),
        float_conv_template.reference_dw_2d_im2col_template, fork_transformer) for float_type in float_data_types
]

pulp_float_conv_transpose2d_bindings = [
    NodeBinding(ConvChecker(
        [pointer_class(type), pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                conv_transpose_template.reference2d_template, fork_transformer) for type in float_data_types
] + [
    NodeBinding(ConvChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                conv_transpose_template.reference2d_template, fork_transformer) for type in float_data_types
]

pulp_rqs_matrix_vec_bindings = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), matrix_vector_template.reference_template,
        fork_transformer) for type1, type2 in zip([int8_t], [int8_t])
]

pulp_rqs_tall_gemm_bindings = [
    NodeBinding(
        PULPLinearChecker([pointer_class(type1),
                           pointer_class(int8_t),
                           pointer_class(int32_t),
                           pointer_class(int32_t)], [pointer_class(type2)]), tall_gemm_template.reference_template,
        fork_transformer) for type1, type2 in zip([int8_t], [int8_t])
]

pulp_rqs_gemm_bindings = pulp_rqs_gemm_8_binding

pulp_max_pool1d_bindings = [
    NodeBinding(PULPMaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                max_pool_template.pulp_max_pool1d_8_template, fork_transformer) for type in [int8_t, uint8_t]
]

pulp_max_pool2d_bindings = [
    NodeBinding(PULPMaxPoolChecker([pointer_class(type)], [pointer_class(type)]),
                max_pool_template.pulp_max_pool2d_8_template, fork_transformer) for type in [int8_t, uint8_t]
] + [
    NodeBinding(PULPMaxPoolChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_max_pool_template.reference_template, fork_transformer)
]

pulp_rqs_conv1d_bindings = [
    NodeBinding(
        PULPConvChecker([pointer_class(_type),
                         pointer_class(int8_t),
                         pointer_class(int32_t),
                         pointer_class(int32_t)], [pointer_class(_type)]),
        conv_template.pulp_conv1d_8_template,
        fork_transformer,
    ) for _type in (int8_t, uint8_t)
]

pulp_dw_conv1d_binding = NodeBinding(
    PULPConvChecker([pointer_class(int8_t),
                     pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), conv_template.pulp_dw_conv1d_8_template,
    fork_transformer)

pulp_mat_mul_bindings = [
    NodeBinding(MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                gemm_template.pulp_mm_8_template, cluster_transformer)
] + [
    NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_mat_mul_template.reference_template, fork_transformer)
]

pulp_reduce_mean_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(type)], [pointer_class(type)]),
                reduce_mean_template.reference_template, cluster_transformer) for type in integer_data_types
] + [
    NodeBinding(
        ReduceMeanChecker([pointer_class(float_type), pointer_class(integer_type)], [pointer_class(float_type)]),
        float_reduce_mean_template.reference_template, fork_transformer)
    for integer_type in signed_integer_data_types
    for float_type in float_data_types
]

pulp_reduce_sum_bindings = [
    NodeBinding(ReduceMeanChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_reduce_sum_template.reference_template, cluster_transformer)
]

pulp_reduce_log_sum_exp_bindings = [
    NodeBinding(ReduceLogSumExpChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_reduce_log_sum_exp_template.reference_template, fork_transformer)
]

pulp_uniform_rqs_bindings = [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), uniform_requant_shift_template.reference_template,
        fork_transformer) for type in integer_data_types
]

pulp_rqs_bindings = [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), requant_shift_template.reference_template,
        fork_transformer) for type in integer_data_types
] + [
    NodeBinding(
        PULPRequantShiftChecker(
            [pointer_class(type), pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(uint8_t)]), requant_shift_template.reference_template,
        fork_transformer) for type in integer_data_types
]

pulp_softmax_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(_type)], [pointer_class(uint8_t)]), i_softmax_template.reference_template,
                fork_transformer) for _type in [int8_t, uint8_t]
] + [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_softmax_template.reference_template, fork_transformer)
]

pulp_softmax_grad_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_softmax_template.reference_gradient_template, fork_transformer)
]

pulp_softmax_cross_entropy_loss_bindings = [
    NodeBinding(
        SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
        softmax_cross_entropy_loss_template.reference_template, fork_transformer) for type in integer_data_types
]

pulp_softmax_cross_entropy_loss_grad_bindings = [
    NodeBinding(
        SoftmaxCrossEntropyLossChecker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
        softmax_cross_entropy_loss_template.reference_gradient_template, fork_transformer)
    for type in integer_data_types
]

pulp_sgd_bindings = [
    NodeBinding(SGDChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                sgd_template.reference_template, fork_transformer)
]

pulp_transpose_bindings = [
    NodeBinding(transpose_checker([pointer_class(type)], [pointer_class(type)]), transpose_template.reference_template,
                fork_transformer) for type in integer_data_types
] + [
    NodeBinding(transpose_checker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                transpose_template.reference_template, fork_transformer)
]

pulp_concat_bindings = [
    NodeBinding(ConcatChecker([pointer_class(type), pointer_class(type)], [pointer_class(type)]),
                concat_template.reference_template, cluster_transformer) for type in integer_data_types
] + [
    NodeBinding(ConcatChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                concat_template.reference_template, cluster_transformer)
]

pulp_i_rms_norm_bindings = [
    NodeBinding(LayerNormChecker([pointer_class(int8_t), pointer_class(int32_t)], [pointer_class(int8_t)]),
                i_rms_norm_template.reference_template, fork_transformer)
]

pulp_i_hardswish_bindings = [
    NodeBinding(HardswishChecker([pointer_class(int8_t)], [pointer_class(int32_t)]),
                i_hardswish_template.reference_template, cluster_transformer)
]
pulp_rqs_i_hardswish_bindings = [
    NodeBinding(
        RQHardswishChecker(
            [pointer_class(int8_t),
             pointer_class(int32_t),
             pointer_class(int32_t),
             pointer_class(int32_t)], [pointer_class(int8_t)]), rqs_i_hardswish_template.reference_template,
        fork_transformer)
]

pulp_i_rqs_gelu_bindings = [
    NodeBinding(
        GELUChecker([pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), rqs_i_gelu_template.reference_template,
        cluster_transformer)
]

pulp_mul_bindings = [
    NodeBinding(MulChecker([pointer_class(type_a), pointer_class(type_b)], [pointer_class(int32_t)]),
                mul_template.reference_template, fork_transformer)
    for type_a, type_b in itertools.product(signed_integer_data_types, signed_integer_data_types)
] + [
    NodeBinding(MulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_mul_template.reference_template, fork_transformer)
]

pulp_relu_binding = NodeBinding(ReluChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                                float_relu_template.reference_template, fork_transformer)

pulp_layernorm_binding = NodeBinding(
    LayerNormChecker(
        [pointer_class(float32_t), pointer_class(float32_t),
         pointer_class(float32_t)], [pointer_class(float32_t)]), float_layernorm_template.reference_template,
    fork_transformer)

pulp_layernorm_grad_binding = NodeBinding(
    LayerNormChecker(
        [pointer_class(float32_t),
         pointer_class(float32_t),
         pointer_class(float32_t),
         pointer_class(float32_t)], [pointer_class(float32_t)]), float_layernorm_template.reference_grad_template,
    fork_transformer)

pulp_float_gelu_binding = NodeBinding(
    GELUChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
    float_gelu_template.reference_template, fork_transformer)

pulp_float_gelu_grad_binding = NodeBinding(
    GELUChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
    float_gelu_template.reference_grad_template, fork_transformer)

pulp_gather_bindings = [
    NodeBinding(gather_checker([pointer_class(float32_t), pointer_class(type)], [pointer_class(float32_t)]),
                gather_template.reference_template, fork_transformer) for type in integer_data_types
]

basic_quant_bindings = [
    NodeBinding(QuantChecker([pointer_class(float32_t)], [pointer_class(int8_t)]), quant_template.reference_template,
                fork_transformer),
]

basic_dequant_bindings = [
    NodeBinding(DequantChecker([pointer_class(int8_t)], [pointer_class(float32_t)]),
                dequant_template.reference_template, fork_transformer),
] + [
    NodeBinding(DequantChecker([pointer_class(int32_t)], [pointer_class(float32_t)]),
                dequant_template.reference_template, fork_transformer),
]
