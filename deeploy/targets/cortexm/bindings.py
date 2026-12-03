# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.abstract_data_types import pointer_class
from deeploy.common.code_transformation_passes.memory_allocation import ArgumentStructGeneration, \
    MemoryManagementGeneration
from deeploy.common.data_types import int8_t, int16_t, int32_t, int64_t
from deeploy.deeploy_types import CodeTransformation, NodeBinding
from deeploy.futures.code_transformation_passes.future_code_transformation import FutureGeneration
from deeploy.targets.cortexm.templates import clca_template, conv_template, dw_conv_template, gemm_template, \
    linear_attention_template, max_pool2d_template
from deeploy.targets.cortexm.type_checkers import CMSISConvChecker, CMSISLinearChecker, CMSISMaxPoolChecker
from deeploy.targets.generic.type_checkers import CLCAChecker, LinearAttentionChecker

basic_transformer = CodeTransformation([ArgumentStructGeneration(), MemoryManagementGeneration(), FutureGeneration()])

cmsis_clca_binding = NodeBinding(
    CLCAChecker([pointer_class(int8_t), pointer_class(int8_t)] +
                [pointer_class(int8_t), pointer_class(int32_t)] * 3 +
                [pointer_class(int32_t), pointer_class(int32_t),
                 pointer_class(int32_t)] * 7, [pointer_class(int8_t)]), clca_template.reference_template,
    basic_transformer)

cmsis_conv1d_binding_16 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int16_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int64_t),
        pointer_class(int32_t)
    ], [pointer_class(int16_t)]), conv_template.cmsis1d_16_template, basic_transformer)
cmsis_conv1d_binding_8 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), conv_template.cmsis1d_8_template, basic_transformer)
cmsis_conv1d_bindings = [cmsis_conv1d_binding_8, cmsis_conv1d_binding_16]

cmsis_conv2d_binding = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), conv_template.cmsis2d_8_template, basic_transformer)

cmsis_dw_conv1d_binding_16 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int16_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int64_t),
        pointer_class(int32_t)
    ], [pointer_class(int16_t)]), dw_conv_template.conv1d_16_template, basic_transformer)
cmsis_dw_conv1d_binding_8 = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), dw_conv_template.conv1d_8_template, basic_transformer)
cmsis_dw_conv1d_bindings = [cmsis_dw_conv1d_binding_8, cmsis_dw_conv1d_binding_16]

cmsis_dw_conv2d_binding = NodeBinding(
    CMSISConvChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), dw_conv_template.conv2d_8_template, basic_transformer)

cmsis_gemm_16_binding = NodeBinding(
    CMSISLinearChecker([pointer_class(int16_t),
                        pointer_class(int16_t),
                        pointer_class(int64_t),
                        pointer_class(int64_t)], [pointer_class(int16_t)]), gemm_template.linear_16_template,
    basic_transformer)
cmsis_gemm_8_binding = NodeBinding(
    CMSISLinearChecker([pointer_class(int8_t),
                        pointer_class(int8_t),
                        pointer_class(int32_t),
                        pointer_class(int32_t)], [pointer_class(int8_t)]), gemm_template.linear_8_template,
    basic_transformer)
cmsis_gemm_bindings = [cmsis_gemm_8_binding, cmsis_gemm_16_binding]

cmsis_linear_attention_binding = NodeBinding(
    LinearAttentionChecker(
        [pointer_class(int16_t), pointer_class(int16_t),
         pointer_class(int16_t)] + [pointer_class(int8_t), pointer_class(int64_t)] * 4, [pointer_class(int16_t)]),
    linear_attention_template.reference_template, basic_transformer)

cmsis_max_pool2d_binding = NodeBinding(CMSISMaxPoolChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                       max_pool2d_template.cmsis_template, basic_transformer)
