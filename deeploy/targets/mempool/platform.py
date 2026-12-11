# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.targets.generic.bindings import basic_add_bindings, basic_conv1d_bindings, basic_conv2d_bindings, \
    basic_debug_print_bindings, basic_div_bindings, basic_dw_conv1d_binding, basic_dw_conv2d_bindings, \
    basic_gather_bindings, basic_gelu_bindings, basic_layer_norm_bindings, basic_mul_bindings, basic_pad1d_bindings, \
    basic_pad2d_bindings, basic_reduce_mean_bindings, basic_reduce_sum_bindings, basic_reshape_bindings, \
    basic_rq_integer_div_binding, basic_rqs_gelu_binding, basic_slice_bindings, basic_softmax_bindings, \
    basic_transpose_bindings, dummy_binding
from deeploy.targets.generic.layers import AddLayer, ConvLayer, DebugPrintLayer, DivLayer, GatherLayer, GELULayer, \
    GEMMLayer, ITAMaxLayer, LayerNormLayer, MatMulLayer, MaxPoolLayer, MHSALayer, MulLayer, PadLayer, ReduceMeanLayer, \
    ReduceSumLayer, RequantShiftLayer, ReshapeLayer, RQGEMMLayer, RQIntegerDivLayer, RQMatMulLayer, RQSiGELULayer, \
    SliceLayer, SoftmaxLayer, TransposeLayer
from deeploy.targets.generic.parsers import AddParser, DebugParser, DummyParser, FlattenParser, GatherParser, \
    GELUParser, GenericConv1DParser, GenericConv2DParser, GenericDWConv1DParser, GenericDWConv2DParser, \
    GenericGEMMParser, GenericMaxPool2DParser, IntegerDivParser, ITAMaxParser, MatMulParser, MulParser, Pad1DParser, \
    Pad2DParser, ReduceMeanParser, ReduceSumParser, RequantShiftParser, ReshapeParser, RQGEMMParser, \
    RQIntegerDivParser, RQMatMulParser, RQSiGELUParser, SliceParser, TransposeParser, UnsqueezeParser, \
    iLayerNormParser, iSoftmaxParser
from deeploy.targets.generic.topology_optimization_passes.passes import ExtractPaddingFromConvPass, \
    ExtractPaddingFromPoolPass, MatMulAddMergePass, MergeConstAddAndRequantPass, SplitAddPass, iGELURequantMergePass
from deeploy.targets.mempool.bindings import mempool_conv1d_8_8_32_binding, mempool_conv2d_8_8_32_binding, \
    mempool_dw_conv1d_8_8_32_binding, mempool_dw_conv2d_8_8_32_binding, mempool_gemm_binding_8_8_32_32, \
    mempool_ita_softmax_binding_8_8, mempool_mat_mul_8_8_32_binding, mempool_max_pool2d_8_8_binding, \
    mempool_mhsa_1h_int8_binding, mempool_mhsa_2h_int8_binding, mempool_mhsa_4h_int8_binding, \
    mempool_rq_gemm_binding_8_8_32_32_32_8, mempool_rq_mat_mul_8_8_32_32_binding, mempool_rqs_bindings_x_32_32_8
from deeploy.targets.mempool.parsers import MemPoolITAM4HSAParser, MemPoolM1HSAParser, MemPoolM2HSAParser
from deeploy.targets.mempool.templates import allocate_template, free_template
from deeploy.targets.mempool.topology_optimization_passes.passes import MemPoolFuseMHSAPass, \
    MemPoolGEMMRequantMergePass, MemPoolMatMulRequantMergePass, MemPoolSplitMHSAPass

# Fallback bindings from the generic platform
# (they support a wider range of attribute values)
generic_conv1d_mapper = NodeMapper(GenericConv1DParser(), basic_conv1d_bindings)
generic_dw_conv1d_mapper = NodeMapper(GenericDWConv1DParser(), [basic_dw_conv1d_binding])
generic_conv2d_mapper = NodeMapper(GenericConv2DParser(), basic_conv2d_bindings)
generic_dw_conv2d_mapper = NodeMapper(GenericDWConv2DParser(), basic_dw_conv2d_bindings)

generic_conv_mappers = [
    generic_conv2d_mapper, generic_dw_conv2d_mapper, generic_conv1d_mapper, generic_dw_conv1d_mapper
]

# Basic bindings
add_mapper = NodeMapper(AddParser(), basic_add_bindings)
debug_print_mapper = NodeMapper(DebugParser(), basic_debug_print_bindings)
flatten_mapper = NodeMapper(FlattenParser(), basic_reshape_bindings)
gather_mapper = NodeMapper(GatherParser(), basic_gather_bindings)
gelu_mapper = NodeMapper(GELUParser(), basic_gelu_bindings)
i_layer_norm_mapper = NodeMapper(iLayerNormParser(), basic_layer_norm_bindings)
integer_div_mapper = NodeMapper(IntegerDivParser(), basic_div_bindings)
ita_max_mapper = NodeMapper(ITAMaxParser(), [mempool_ita_softmax_binding_8_8])
mul_mapper = NodeMapper(MulParser(), basic_mul_bindings)
pad1d_mapper = NodeMapper(Pad1DParser(), basic_pad1d_bindings)
pad2d_mapper = NodeMapper(Pad2DParser(), basic_pad2d_bindings)
reduce_mean_mapper = NodeMapper(ReduceMeanParser(), basic_reduce_mean_bindings)
reduce_sum_mapper = NodeMapper(ReduceSumParser(), basic_reduce_sum_bindings)
requant_shift_mapper = NodeMapper(RequantShiftParser(), mempool_rqs_bindings_x_32_32_8)
reshape_mapper = NodeMapper(ReshapeParser(), basic_reshape_bindings)
rq_gelu_mapper = NodeMapper(RQSiGELUParser(), [basic_rqs_gelu_binding])
rq_integer_div_mapper = NodeMapper(RQIntegerDivParser(), [basic_rq_integer_div_binding])
softmax_mapper = NodeMapper(iSoftmaxParser(), basic_softmax_bindings)
transpose_mapper = NodeMapper(TransposeParser(), basic_transpose_bindings)
unsqueeze_mapper = NodeMapper(UnsqueezeParser(), basic_reshape_bindings)

# MemPool specific bindings
conv1d_mapper = NodeMapper(GenericConv1DParser(), [mempool_conv1d_8_8_32_binding])
conv2d_mapper = NodeMapper(GenericConv2DParser(), [mempool_conv2d_8_8_32_binding])
dw_conv1d_mapper = NodeMapper(GenericDWConv1DParser(), [mempool_dw_conv1d_8_8_32_binding])
dw_conv2d_mapper = NodeMapper(GenericDWConv2DParser(), [mempool_dw_conv2d_8_8_32_binding])
gemm_mapper = NodeMapper(GenericGEMMParser(), [mempool_gemm_binding_8_8_32_32])
mat_mul_mapper = NodeMapper(MatMulParser(), [mempool_mat_mul_8_8_32_binding])
max_pool_mapper = NodeMapper(GenericMaxPool2DParser(), [mempool_max_pool2d_8_8_binding])
m1_hsa_mapper = NodeMapper(MemPoolM1HSAParser(), [mempool_mhsa_1h_int8_binding])
m2_hsa_mapper = NodeMapper(MemPoolM2HSAParser(), [mempool_mhsa_2h_int8_binding])
m4_hsa_mapper = NodeMapper(MemPoolITAM4HSAParser(), [mempool_mhsa_4h_int8_binding])
rq_mat_mul_mapper = NodeMapper(RQMatMulParser(), [mempool_rq_mat_mul_8_8_32_32_binding])
rq_gemm_mapper = NodeMapper(RQGEMMParser(), [mempool_rq_gemm_binding_8_8_32_32_32_8])

mhsa_mappers = [m4_hsa_mapper, m2_hsa_mapper, m1_hsa_mapper]

conv_mappers = [conv2d_mapper, dw_conv2d_mapper, conv1d_mapper, dw_conv1d_mapper]

slice_mapper = NodeMapper(SliceParser(), basic_slice_bindings)

# Dummy nodes are intended for development purposes only!
# They should always generate compiler errors to not accidentally end up in production code
dummy_mapper = NodeMapper(DummyParser(), [dummy_binding])

mempool_mapping = {
    'Add': AddLayer([add_mapper]),
    'Conv': ConvLayer(conv_mappers + generic_conv_mappers),  # Mapper with higher priority should be placed first!
    'DebugPrint': DebugPrintLayer([debug_print_mapper]),
    'Div': DivLayer([integer_div_mapper]),
    'Flatten': ReshapeLayer([flatten_mapper]),
    'Gather': GatherLayer([gather_mapper]),
    'Gemm': GEMMLayer([gemm_mapper]),
    'iGELU': GELULayer([gelu_mapper]),
    'iLayerNorm': LayerNormLayer([i_layer_norm_mapper]),
    'IntegerDiv': DivLayer([integer_div_mapper]),
    'IntegerMean': ReduceMeanLayer([reduce_mean_mapper]),
    'iSoftmax': SoftmaxLayer([softmax_mapper]),
    'ITAMax': ITAMaxLayer([ita_max_mapper]),
    'MatMul': MatMulLayer([mat_mul_mapper]),
    'MatMulInteger': MatMulLayer([mat_mul_mapper]),
    'MaxPool': MaxPoolLayer([max_pool_mapper]),
    'MHSA': MHSALayer(mhsa_mappers),
    'Mul': MulLayer([mul_mapper]),
    'Pad': PadLayer([pad1d_mapper, pad2d_mapper]),
    'ReduceMean': ReduceMeanLayer([reduce_mean_mapper]),
    'ReduceSum': ReduceSumLayer([reduce_sum_mapper]),
    'RequantizediGELU': RQSiGELULayer([rq_gelu_mapper]),
    'RequantShift': RequantShiftLayer([requant_shift_mapper]),
    'Reshape': ReshapeLayer([reshape_mapper]),
    'RQIntegerDiv': RQIntegerDivLayer([rq_integer_div_mapper]),
    'RQGemm': RQGEMMLayer([rq_gemm_mapper]),
    'RQMatMul': RQMatMulLayer([rq_mat_mul_mapper]),
    'Transpose': TransposeLayer([transpose_mapper]),
    'Unsqueeze': ReshapeLayer([unsqueeze_mapper]),
    'Slice': SliceLayer([slice_mapper])
}


class MemPoolVariableBuffer(VariableBuffer):

    init_template = allocate_template.mempool_init_template
    alloc_template = allocate_template.mempool_allocate_template
    dealloc_template = free_template.mempool_local_template


class MemPoolTransientBuffer(TransientBuffer):

    init_template = allocate_template.mempool_init_template
    alloc_template = allocate_template.mempool_allocate_template
    dealloc_template = free_template.mempool_local_template


class MemPoolConstantBuffer(ConstantBuffer):

    init_template = allocate_template.mempool_global_init_template
    alloc_template = allocate_template.mempool_global_allocate_template
    dealloc_template = free_template.mempool_global_template

    def _buffer_representation(self) -> dict:
        ret_dict = super()._buffer_representation()
        # WIESEP: Workaround for banshee simulations.
        # Due to problems wrongly copied bytes, we want array sized a multiple of 4
        bytes = np.prod(self.shape) * (self._type.type_width // 8)
        if bytes % 4 != 0:
            bytes = 4 * int((bytes / 4 + 1))
        size = (bytes * 8) // self._type.type_width
        ret_dict['size'] = int(size)
        return ret_dict


class MemPoolStructBuffer(StructBuffer):

    init_template = allocate_template.mempool_struct_init_template
    alloc_template = allocate_template.mempool_struct_allocate_template
    dealloc_template = NodeTemplate("")


mempool_optimizer = TopologyOptimizer(
    [
        MemPoolFuseMHSAPass(num_heads = 8, bias = False, pre_soft_max_rq = True, integer_div = False),
        MemPoolFuseMHSAPass(num_heads = 1, bias = False, pre_soft_max_rq = True, integer_div = False),
        MemPoolFuseMHSAPass(num_heads = -1, bias = False, pre_soft_max_rq = True, integer_div = False),
        MemPoolFuseMHSAPass(num_heads = -1, bias = True, pre_soft_max_rq = True, integer_div = False),
        MemPoolSplitMHSAPass(),
        iGELURequantMergePass(),
        MatMulAddMergePass(),
        SplitAddPass(),
        MergeConstAddAndRequantPass(),
        MemPoolMatMulRequantMergePass(),
        MemPoolGEMMRequantMergePass(),
        ExtractPaddingFromConvPass(),
        ExtractPaddingFromPoolPass(),
        # DebugPrintPass(r'.*[Mm]at[Mm]ul.*', position = 'after'),
    ],
    name = "MemPoolOptimizer")

include_list = ["DeeployMath.h", "runtime.h", "synchronization.h"]


class MemPoolEngine(DeploymentEngine):

    def __init__(self, name: str, mapping = mempool_mapping, init_code: str = "", include_list = include_list) -> None:
        super().__init__(name, mapping, init_code, include_list)


class MemPoolPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = MemPoolVariableBuffer,
                 constant_buffer = MemPoolConstantBuffer,
                 struct_buffer = MemPoolStructBuffer,
                 transient_buffer = MemPoolTransientBuffer):
        if engines is None:
            engines = [MemPoolEngine("MemPool")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
