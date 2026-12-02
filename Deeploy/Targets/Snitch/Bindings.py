# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.CodeTransformationPasses.Closure import ClosureGeneration
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration, \
    MemoryManagementGeneration, MemoryPassthroughGeneration
from Deeploy.CommonExtensions.DataTypes import float32_t, int8_t, int32_t, uint8_t
from Deeploy.DeeployTypes import CodeTransformation, NodeBinding
from Deeploy.FutureExtension.CodeTransformationPasses.FutureCodeTransformation import FutureGeneration
from Deeploy.MemoryLevelExtension.CodeTransformationPasses.Closure import MemoryAwareClosureGeneration
from Deeploy.Targets.Generic.Templates import ConcatTemplate, GatherTemplate, MatMulTemplate, ReshapeTemplate, \
    iNoNormTemplate
from Deeploy.Targets.Generic.TypeCheckers import AddChecker, ConcatChecker, DivChecker, GEMMChecker, HardswishChecker, \
    MatMulChecker, MulChecker, RMSNormChecker, RQAddChecker, SoftmaxChecker, gather_checker, iNoNormChecker, \
    reshape_checker, transpose_checker
from Deeploy.Targets.Snitch.CodeTransformationPasses import SnitchClusterTiling, SnitchCoreFilterPass, \
    SnitchSynchCoresPass
from Deeploy.Targets.Snitch.DMA.SnitchDma import SnitchDma
from Deeploy.Targets.Snitch.Templates import AddTemplate, FloatGemmTemplate, FloatMatMulTemplate, RQAddTemplate, \
    TransposeTemplate, iSoftmaxTemplate
from Deeploy.Targets.Snitch.Templates.FloatAddTemplate import reference_template as FloatAddTemplate
from Deeploy.Targets.Snitch.Templates.FloatDivTemplate import reference_template as FloatDivTemplate
from Deeploy.Targets.Snitch.Templates.FloatHardSwishTemplate import reference_template as FloatHardSwishTemplate
from Deeploy.Targets.Snitch.Templates.FloatMulTemplate import reference_template as FloatMulTemplate
from Deeploy.Targets.Snitch.Templates.FloatRMSNormTemplate import ssr_frep_template as FloatRMSNormTemplate
from Deeploy.Targets.Snitch.Templates.FloatSoftmaxTemplate import float_softmax_template
from Deeploy.Targets.Snitch.Templates.GemmTemplate import snitch_gemm_template
from Deeploy.Targets.Snitch.Templates.RqGemmTemplate import snitch_rq_gemm_template
from Deeploy.TilingExtension.CodeTransformationPasses.TilingVariableReplacement import TilingVariableReplacement, \
    TilingVariableReplacementUpdate

tiling_call_closure = partial(ClosureGeneration, closure_suffix = "_tiling_closure")
memory_aware_function_call_closure = partial(MemoryAwareClosureGeneration,
                                             closure_suffix = "_closure",
                                             start_region = "L2",
                                             end_region = "L1")

skip_transformer = CodeTransformation([
    SnitchSynchCoresPass(),
    ArgumentStructGeneration(),
    MemoryPassthroughGeneration("L.*"),
    MemoryPassthroughGeneration(),
    FutureGeneration()
])

tiled_transformer = CodeTransformation([
    SnitchCoreFilterPass("compute"),
    TilingVariableReplacement("L1"),
    tiling_call_closure(writeback = False),
    SnitchSynchCoresPass(),
    TilingVariableReplacementUpdate("L1"),
    SnitchClusterTiling("L2", "L1", SnitchDma()),
    ArgumentStructGeneration(),
    MemoryManagementGeneration("L1"),
    memory_aware_function_call_closure(writeback = False, generate_struct = True),
    MemoryManagementGeneration("L2"),
    MemoryManagementGeneration()
])

snitch_i_softmax_bindings = [
    NodeBinding(SoftmaxChecker([pointer_class(_type)], [pointer_class(uint8_t)]), iSoftmaxTemplate.reference_template,
                tiled_transformer) for _type in [int8_t, uint8_t]
] + [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]), float_softmax_template,
                tiled_transformer)
]

snitch_i_no_norm_bindings = [
    NodeBinding(
        iNoNormChecker([pointer_class(_type), pointer_class(int8_t),
                        pointer_class(int32_t)], [pointer_class(int8_t)]), iNoNormTemplate.reference_template,
        tiled_transformer) for _type in [int8_t]
]
snitch_rq_add_bindings = [
    NodeBinding(RQAddChecker([pointer_class(_type), pointer_class(_type)], [pointer_class(_type)]),
                RQAddTemplate.reference_template, tiled_transformer) for _type in [int8_t]
]
snitch_add_bindings = [
    NodeBinding(AddChecker([pointer_class(_type), pointer_class(_type)], [pointer_class(int32_t)]),
                AddTemplate.reference_template, tiled_transformer) for _type in [int8_t]
] + [
    # fp32 support
    NodeBinding(AddChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatAddTemplate, tiled_transformer)
]

snitch_gemm_bindings = [
    NodeBinding(
        GEMMChecker([pointer_class(int8_t), pointer_class(int8_t),
                     pointer_class(int32_t)], [pointer_class(int32_t)]), snitch_gemm_template, tiled_transformer)
] + [
    NodeBinding(
        GEMMChecker(
            [pointer_class(float32_t), pointer_class(float32_t),
             pointer_class(float32_t)], [pointer_class(float32_t)]), FloatGemmTemplate.reference_template,
        tiled_transformer)
]
snitch_rq_gemm_bindings = [
    NodeBinding(
        GEMMChecker([
            pointer_class(int8_t),
            pointer_class(int8_t),
            pointer_class(int32_t),
            pointer_class(int32_t),
            pointer_class(int32_t)
        ], [pointer_class(int8_t)]), snitch_rq_gemm_template, tiled_transformer)
]

snitch_rms_norm_bindings = [
    NodeBinding(RMSNormChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatRMSNormTemplate, tiled_transformer)
]

snitch_hard_swish_bindings = [
    NodeBinding(HardswishChecker([pointer_class(float32_t)], [pointer_class(float32_t)]), FloatHardSwishTemplate,
                tiled_transformer)
]

snitch_div_bindings = [
    NodeBinding(DivChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatDivTemplate, tiled_transformer)
]

snitch_mul_bindings = [
    NodeBinding(MulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMulTemplate, tiled_transformer)
]

# MatMul Bindings (Tiled)
snitch_mat_mul_bindings = [
    NodeBinding(MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
                MatMulTemplate.reference_template, tiled_transformer),
    NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                FloatMatMulTemplate.reference_template, tiled_transformer)
]

# Concat Bindings (Tiled)
snitch_concat_bindings = [
    NodeBinding(ConcatChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                ConcatTemplate.reference_template, tiled_transformer)
]

snitch_transpose_bindings = [
    NodeBinding(transpose_checker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                TransposeTemplate.reference_template, tiled_transformer)
]

# Reshape Bindings (pointer passthrough, no DMA needed)
snitch_reshape_bindings = [
    NodeBinding(reshape_checker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                ReshapeTemplate.reference_template, skip_transformer)
]

# Gather Bindings (Tiled)
snitch_gather_bindings = [
    NodeBinding(gather_checker([pointer_class(float32_t), pointer_class(int32_t)], [pointer_class(float32_t)]),
                GatherTemplate.reference_template, tiled_transformer)
]
