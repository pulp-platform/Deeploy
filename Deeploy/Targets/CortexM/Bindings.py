# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration, \
    MemoryManagementGeneration
from Deeploy.CommonExtensions.DataTypes import int8_t, int16_t, int32_t, int64_t
from Deeploy.DeeployTypes import CodeTransformation, NodeBinding
from Deeploy.FutureExtension.CodeTransformationPasses.FutureCodeTransformation import FutureGeneration
from Deeploy.Targets.CortexM.Templates import CLCATemplate, ConvTemplate, DWConvTemplate, GEMMTemplate, \
    LinearAttentionTemplate, MaxPool2DTemplate
from Deeploy.Targets.CortexM.TypeCheckers import CMSISConvChecker, CMSISLinearChecker, CMSISMaxPoolChecker
from Deeploy.Targets.Generic.TypeCheckers import CLCAChecker, LinearAttentionChecker

basic_transformer = CodeTransformation([ArgumentStructGeneration(), MemoryManagementGeneration(), FutureGeneration()])

cmsis_clca_binding = NodeBinding(
    CLCAChecker([pointer_class(int8_t), pointer_class(int8_t)] +
                [pointer_class(int8_t), pointer_class(int32_t)] * 3 +
                [pointer_class(int32_t), pointer_class(int32_t),
                 pointer_class(int32_t)] * 7, [pointer_class(int8_t)]), CLCATemplate.reference_template,
    basic_transformer)

cmsis_conv1d_binding_16 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int16_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int64_t),
        pointer_class(int32_t)
    ], [pointer_class(int16_t)]), ConvTemplate.cmsis1d_16_template, basic_transformer)
cmsis_conv1d_binding_8 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), ConvTemplate.cmsis1d_8_template, basic_transformer)
cmsis_conv1d_bindings = [cmsis_conv1d_binding_8, cmsis_conv1d_binding_16]

cmsis_conv2d_binding = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), ConvTemplate.cmsis2d_8_template, basic_transformer)

cmsis_dw_conv1d_binding_16 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int16_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int64_t),
        pointer_class(int32_t)
    ], [pointer_class(int16_t)]), DWConvTemplate.conv1d_16_template, basic_transformer)
cmsis_dw_conv1d_binding_8 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), DWConvTemplate.conv1d_8_template, basic_transformer)
cmsis_dw_conv1d_bindings = [cmsis_dw_conv1d_binding_8, cmsis_dw_conv1d_binding_16]

cmsis_dw_conv2d_binding = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), DWConvTemplate.conv2d_8_template, basic_transformer)

cmsis_gemm_16_binding = NodeBinding(
    CMSISLinearChecker([pointer_class(int16_t),
                        pointer_class(int16_t),
                        pointer_class(int64_t),
                        pointer_class(int64_t)], [pointer_class(int16_t)]), GEMMTemplate.linear_16_template,
    basic_transformer)
cmsis_gemm_8_binding = NodeBinding(
    CMSISLinearChecker([pointer_class(int8_t),
                        pointer_class(int8_t),
                        pointer_class(int32_t),
                        pointer_class(int32_t)], [pointer_class(int8_t)]), GEMMTemplate.linear_8_template,
    basic_transformer)
cmsis_gemm_bindings = [cmsis_gemm_8_binding, cmsis_gemm_16_binding]

cmsis_linear_attention_binding = NodeBinding(
    LinearAttentionChecker(
        [pointer_class(int16_t), pointer_class(int16_t),
         pointer_class(int16_t)] + [pointer_class(int8_t), pointer_class(int64_t)] * 4, [pointer_class(int16_t)]),
    LinearAttentionTemplate.reference_template, basic_transformer)

cmsis_max_pool2d_binding = NodeBinding(CMSISMaxPoolChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                       MaxPool2DTemplate.cmsis_template, basic_transformer)
