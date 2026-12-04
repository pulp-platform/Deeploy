# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration, \
    MemoryManagementGeneration
from Deeploy.CommonExtensions.DataTypes import int8_t, int32_t, integer_data_types
from Deeploy.DeeployTypes import CodeTransformation, NodeBinding
from Deeploy.FutureExtension.CodeTransformationPasses.FutureCodeTransformation import FutureGeneration
from Deeploy.Targets.Generic.TypeCheckers import ConvChecker, GEMMChecker, MatMulChecker, MHSAChecker, \
    RequantShiftChecker, RQGEMMChecker, RQMatMulChecker, SoftmaxChecker, max_pool_checker
from Deeploy.Targets.MemPool.Templates import ConvTemplate, DWConvTemplate, GemmTemplate, ITAMaxTemplate, ITATemplate, \
    MatMulTemplate, MaxPoolTemplate, RequantShiftTemplate, RQGemmTemplate, RQMatMulTemplate

basic_transformer = CodeTransformation([MemoryManagementGeneration(), ArgumentStructGeneration(), FutureGeneration()])

mempool_conv1d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    ConvTemplate.mempool_parallel1d_template, basic_transformer)
mempool_conv2d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    ConvTemplate.mempool_parallel2d_template, basic_transformer)
mempool_dw_conv1d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    DWConvTemplate.mempool_parallel1d_template, basic_transformer)
mempool_dw_conv2d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    DWConvTemplate.mempool_parallel2d_template, basic_transformer)
mempool_gemm_binding_8_8_32_32 = NodeBinding(
    GEMMChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int32_t)], [pointer_class(int32_t)]), GemmTemplate.mempool_parallel_template,
    basic_transformer)
mempool_ita_softmax_binding_8_8 = NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                              ITAMaxTemplate.mempool_parallel_template, basic_transformer)
mempool_mat_mul_8_8_32_binding = NodeBinding(
    MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    MatMulTemplate.mempool_parallel_template, basic_transformer)
mempool_max_pool2d_8_8_binding = NodeBinding(max_pool_checker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                             MaxPoolTemplate.mempool_parallel_template, basic_transformer)
mempool_mhsa_1h_int8_binding = NodeBinding(
    MHSAChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int8_t)] + [pointer_class(int8_t), pointer_class(int32_t)] * 4, [pointer_class(int8_t)]),
    ITATemplate.mempool_parallel_template_1h, basic_transformer)
mempool_mhsa_2h_int8_binding = NodeBinding(
    MHSAChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int8_t)] + [pointer_class(int8_t), pointer_class(int32_t)] * 4, [pointer_class(int8_t)]),
    ITATemplate.mempool_parallel_template_2h, basic_transformer)
mempool_mhsa_4h_int8_binding = NodeBinding(
    MHSAChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int8_t)] + [pointer_class(int8_t), pointer_class(int32_t)] * 4, [pointer_class(int8_t)]),
    ITATemplate.mempool_parallel_template_4h, basic_transformer)
mempool_rq_gemm_binding_8_8_32_32_32_8 = NodeBinding(
    RQGEMMChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), RQGemmTemplate.mempool_parallel_template, basic_transformer)
mempool_rq_mat_mul_8_8_32_32_binding = NodeBinding(
    RQMatMulChecker([pointer_class(int8_t),
                     pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), RQMatMulTemplate.mempool_parallel_template,
    basic_transformer)
mempool_rqs_bindings_x_32_32_8 = [
    NodeBinding(
        RequantShiftChecker([pointer_class(_type), pointer_class(int32_t),
                             pointer_class(int32_t)], [pointer_class(int8_t)]),
        RequantShiftTemplate.mempool_parallel_template, basic_transformer) for _type in integer_data_types
]
