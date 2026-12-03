# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial

from deeploy.abstract_data_types import pointer_class
from deeploy.common.code_transformation_passes.closure import ClosureGeneration
from deeploy.common.code_transformation_passes.memory_allocation import ArgumentStructGeneration, \
    MemoryManagementGeneration, MemoryPassthroughGeneration
from deeploy.common.data_types import float32_t, int8_t, int32_t, uint8_t
from deeploy.deeploy_types import CodeTransformation, NodeBinding
from deeploy.futures.code_transformation_passes.future_code_transformation import FutureGeneration
from deeploy.memory_hierarchy.code_transformation_passes.closure import MemoryAwareClosureGeneration
from deeploy.targets.generic.templates import concat_template, gather_template, i_no_norm_template, mat_mul_template, \
    reshape_template
from deeploy.targets.generic.type_checkers import AddChecker, ConcatChecker, DivChecker, GatherChecker, GEMMChecker, \
    HardswishChecker, MatMulChecker, MulChecker, ReshapeChecker, RMSNormChecker, RQAddChecker, SoftmaxChecker, \
    TransposeChecker, iNoNormChecker
from deeploy.targets.snitch.code_transformation_passes import SnitchClusterTiling, SnitchCoreFilterPass, \
    SnitchSynchCoresPass
from deeploy.targets.snitch.dma.snitch_dma import SnitchDma
from deeploy.targets.snitch.templates import add_template, float_gemm_template, float_mat_mul_template, \
    i_softmax_template, rq_add_template, transpose_template
from deeploy.targets.snitch.templates.float_add_template import reference_template as FloatAddTemplate
from deeploy.targets.snitch.templates.float_div_template import reference_template as FloatDivTemplate
from deeploy.targets.snitch.templates.float_hard_swish_template import reference_template as FloatHardSwishTemplate
from deeploy.targets.snitch.templates.float_mul_template import reference_template as FloatMulTemplate
from deeploy.targets.snitch.templates.float_rms_norm_template import ssr_frep_template as FloatRMSNormTemplate
from deeploy.targets.snitch.templates.float_softmax_template import float_softmax_template
from deeploy.targets.snitch.templates.gemm_template import snitch_gemm_template
from deeploy.targets.snitch.templates.rq_gemm_template import snitch_rq_gemm_template
from deeploy.tiling.code_transformation_passes.tiling_variable_replacement import TilingVariableReplacement, \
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
    NodeBinding(SoftmaxChecker([pointer_class(_type)], [pointer_class(uint8_t)]), i_softmax_template.reference_template,
                tiled_transformer) for _type in [int8_t, uint8_t]
] + [
    NodeBinding(SoftmaxChecker([pointer_class(float32_t)], [pointer_class(float32_t)]), float_softmax_template,
                tiled_transformer)
]

snitch_i_no_norm_bindings = [
    NodeBinding(
        iNoNormChecker([pointer_class(_type), pointer_class(int8_t),
                        pointer_class(int32_t)], [pointer_class(int8_t)]), i_no_norm_template.reference_template,
        tiled_transformer) for _type in [int8_t]
]
snitch_rq_add_bindings = [
    NodeBinding(RQAddChecker([pointer_class(_type), pointer_class(_type)], [pointer_class(_type)]),
                rq_add_template.reference_template, tiled_transformer) for _type in [int8_t]
]
snitch_add_bindings = [
    NodeBinding(AddChecker([pointer_class(_type), pointer_class(_type)], [pointer_class(int32_t)]),
                add_template.reference_template, tiled_transformer) for _type in [int8_t]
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
             pointer_class(float32_t)], [pointer_class(float32_t)]), float_gemm_template.reference_template,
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
                mat_mul_template.reference_template, tiled_transformer),
    NodeBinding(MatMulChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                float_mat_mul_template.reference_template, tiled_transformer)
]

# Concat Bindings (Tiled)
snitch_concat_bindings = [
    NodeBinding(ConcatChecker([pointer_class(float32_t), pointer_class(float32_t)], [pointer_class(float32_t)]),
                concat_template.reference_template, tiled_transformer)
]

snitch_transpose_bindings = [
    NodeBinding(TransposeChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                transpose_template.reference_template, tiled_transformer)
]

# Reshape Bindings (pointer passthrough, no DMA needed)
snitch_reshape_bindings = [
    NodeBinding(ReshapeChecker([pointer_class(float32_t)], [pointer_class(float32_t)]),
                reshape_template.reference_template, skip_transformer)
]

# Gather Bindings (Tiled)
snitch_gather_bindings = [
    NodeBinding(GatherChecker([pointer_class(float32_t), pointer_class(int32_t)], [pointer_class(float32_t)]),
                gather_template.reference_template, tiled_transformer)
]
