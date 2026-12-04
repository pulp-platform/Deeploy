# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.abstract_data_types import pointer_class
from deeploy.common.code_transformation_passes.memory_allocation import ArgumentStructGeneration, \
    MemoryManagementGeneration
from deeploy.common.data_types import int8_t, int32_t, integer_data_types
from deeploy.deeploy_types import CodeTransformation, NodeBinding
from deeploy.futures.code_transformation_passes.future_code_transformation import FutureGeneration
from deeploy.targets.generic.type_checkers import ConvChecker, GEMMChecker, MatMulChecker, MHSAChecker, \
    RequantShiftChecker, RQGEMMChecker, RQMatMulChecker, SoftmaxChecker, max_pool_checker
from deeploy.targets.mempool.templates import conv_template, dw_conv_template, gemm_template, ita_max_template, \
    ita_template, mat_mul_template, max_pool_template, requant_shift_template, rq_gemm_template, rq_mat_mul_template

basic_transformer = CodeTransformation([MemoryManagementGeneration(), ArgumentStructGeneration(), FutureGeneration()])

mempool_conv1d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    conv_template.mempool_parallel1d_template, basic_transformer)
mempool_conv2d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    conv_template.mempool_parallel2d_template, basic_transformer)
mempool_dw_conv1d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    dw_conv_template.mempool_parallel1d_template, basic_transformer)
mempool_dw_conv2d_8_8_32_binding = NodeBinding(
    ConvChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    dw_conv_template.mempool_parallel2d_template, basic_transformer)
mempool_gemm_binding_8_8_32_32 = NodeBinding(
    GEMMChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int32_t)], [pointer_class(int32_t)]), gemm_template.mempool_parallel_template,
    basic_transformer)
mempool_ita_softmax_binding_8_8 = NodeBinding(SoftmaxChecker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                              ita_max_template.mempool_parallel_template, basic_transformer)
mempool_mat_mul_8_8_32_binding = NodeBinding(
    MatMulChecker([pointer_class(int8_t), pointer_class(int8_t)], [pointer_class(int32_t)]),
    mat_mul_template.mempool_parallel_template, basic_transformer)
mempool_max_pool2d_8_8_binding = NodeBinding(max_pool_checker([pointer_class(int8_t)], [pointer_class(int8_t)]),
                                             max_pool_template.mempool_parallel_template, basic_transformer)
mempool_mhsa_1h_int8_binding = NodeBinding(
    MHSAChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int8_t)] + [pointer_class(int8_t), pointer_class(int32_t)] * 4, [pointer_class(int8_t)]),
    ita_template.mempool_parallel_template_1h, basic_transformer)
mempool_mhsa_2h_int8_binding = NodeBinding(
    MHSAChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int8_t)] + [pointer_class(int8_t), pointer_class(int32_t)] * 4, [pointer_class(int8_t)]),
    ita_template.mempool_parallel_template_2h, basic_transformer)
mempool_mhsa_4h_int8_binding = NodeBinding(
    MHSAChecker([pointer_class(int8_t), pointer_class(int8_t),
                 pointer_class(int8_t)] + [pointer_class(int8_t), pointer_class(int32_t)] * 4, [pointer_class(int8_t)]),
    ita_template.mempool_parallel_template_4h, basic_transformer)
mempool_rq_gemm_binding_8_8_32_32_32_8 = NodeBinding(
    RQGEMMChecker([
        pointer_class(int8_t),
        pointer_class(int8_t),
        pointer_class(int32_t),
        pointer_class(int32_t),
        pointer_class(int32_t)
    ], [pointer_class(int8_t)]), rq_gemm_template.mempool_parallel_template, basic_transformer)
mempool_rq_mat_mul_8_8_32_32_binding = NodeBinding(
    RQMatMulChecker([pointer_class(int8_t),
                     pointer_class(int8_t),
                     pointer_class(int32_t),
                     pointer_class(int32_t)], [pointer_class(int8_t)]), rq_mat_mul_template.mempool_parallel_template,
    basic_transformer)
mempool_rqs_bindings_x_32_32_8 = [
    NodeBinding(
        RequantShiftChecker([pointer_class(_type), pointer_class(int32_t),
                             pointer_class(int32_t)], [pointer_class(int8_t)]),
        requant_shift_template.mempool_parallel_template, basic_transformer) for _type in integer_data_types
]
