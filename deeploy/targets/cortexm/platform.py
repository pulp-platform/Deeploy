# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.targets.cortexm.bindings import cmsis_clca_binding, cmsis_conv1d_bindings, cmsis_conv2d_binding, \
    cmsis_dw_conv1d_bindings, cmsis_dw_conv2d_binding, cmsis_gemm_bindings, cmsis_linear_attention_binding, \
    cmsis_max_pool2d_binding
from deeploy.targets.cortexm.layers import CMSISRQSConvLayer, CMSISRQSGEMMLayer
from deeploy.targets.cortexm.parsers import CMSISCLCAParser, CMSISConv1DParser, CMSISConv2DParser, \
    CMSISDWConv1DParser, CMSISDWConv2DParser, CMSISGEMMParser, CMSISLinearAttentionParser, CMSISMaxPool2DParser
from deeploy.targets.cortexm.topology_optimization_passes.passes import ConvRequantMergePass, GEMMRequantMergePass, \
    LinearAttentionAlignmentPass, MatMulRequantMergePass, MHSAAlignmentPass
from deeploy.targets.generic.bindings import basic_add_bindings, basic_debug_print_bindings, basic_div_bindings, \
    basic_gather_bindings, basic_gelu_bindings, basic_layer_norm_bindings, basic_mat_mul_bindings, basic_mul_bindings, \
    basic_pad1d_bindings, basic_pad2d_bindings, basic_reduce_mean_bindings, basic_reduce_sum_bindings, \
    basic_reshape_bindings, basic_rq_integer_div_binding, basic_rqs_bindings, basic_rqs_gelu_binding, \
    basic_slice_bindings, basic_softmax_bindings, basic_transpose_bindings, dummy_binding
from deeploy.targets.generic.layers import AddLayer, CLCALayer, DebugPrintLayer, DivLayer, GatherLayer, GELULayer, \
    LayerNormLayer, LinearAttentionLayer, MatMulLayer, MaxPoolLayer, MulLayer, PadLayer, ReduceMeanLayer, \
    ReduceSumLayer, RequantShiftLayer, ReshapeLayer, RQIntegerDivLayer, RQSiGELULayer, SliceLayer, SoftmaxLayer, \
    TransposeLayer
from deeploy.targets.generic.parsers import AddParser, DebugParser, DummyParser, FlattenParser, GatherParser, \
    GELUParser, IntegerDivParser, MatMulParser, MulParser, Pad1DParser, Pad2DParser, ReduceMeanParser, \
    ReduceSumParser, RequantShiftParser, ReshapeParser, RQIntegerDivParser, RQSiGELUParser, SliceParser, \
    TransposeParser, UnsqueezeParser, iLayerNormParser, iSoftmaxParser
from deeploy.targets.generic.templates import allocate_template, free_template
from deeploy.targets.generic.topology_optimization_passes.passes import IntegerDivRequantMergePass, \
    MergeConstAddAndRequantPass, iGELURequantMergePass

add_mapper = NodeMapper(AddParser(), basic_add_bindings)
clca_int8_mapper = NodeMapper(CMSISCLCAParser(), [cmsis_clca_binding])
conv1d_mapper = NodeMapper(CMSISConv1DParser(), cmsis_conv1d_bindings)
conv2d_int8_mapper = NodeMapper(CMSISConv2DParser(), [cmsis_conv2d_binding])
debug_print_mapper = NodeMapper(DebugParser(), basic_debug_print_bindings)
dw_conv1d_mapper = NodeMapper(CMSISDWConv1DParser(), cmsis_dw_conv1d_bindings)
dw_conv2d_int8_mapper = NodeMapper(CMSISDWConv2DParser(), [cmsis_dw_conv2d_binding])
flatten_mapper = NodeMapper(FlattenParser(), basic_reshape_bindings)
gather_mapper = NodeMapper(GatherParser(), basic_gather_bindings)
gelu_int8_mapper = NodeMapper(GELUParser(), basic_gelu_bindings)
gemm_mapper = NodeMapper(CMSISGEMMParser(), cmsis_gemm_bindings)
i_layer_norm_int8_mapper = NodeMapper(iLayerNormParser(), basic_layer_norm_bindings)
integer_div_mapper = NodeMapper(IntegerDivParser(), basic_div_bindings)
linear_attention_int16_mapper = NodeMapper(CMSISLinearAttentionParser(), [cmsis_linear_attention_binding])
mat_mul_mapper = NodeMapper(MatMulParser(), basic_mat_mul_bindings)
max_pool2d_mapper = NodeMapper(CMSISMaxPool2DParser(), [cmsis_max_pool2d_binding])
mul_mapper = NodeMapper(MulParser(), basic_mul_bindings)
pad1d_mapper = NodeMapper(Pad1DParser(), basic_pad1d_bindings)
pad2d_mapper = NodeMapper(Pad2DParser(), basic_pad2d_bindings)
reduce_mean_mapper = NodeMapper(ReduceMeanParser(), basic_reduce_mean_bindings)
reduce_sum_mapper = NodeMapper(ReduceSumParser(), basic_reduce_sum_bindings)
requant_shift_mapper = NodeMapper(RequantShiftParser(), basic_rqs_bindings)
reshape_mapper = NodeMapper(ReshapeParser(), basic_reshape_bindings)
rq_gelu_int8_mapper = NodeMapper(RQSiGELUParser(), [basic_rqs_gelu_binding])
rq_integer_div_mapper = NodeMapper(RQIntegerDivParser(), [basic_rq_integer_div_binding])
softmax_int8_mapper = NodeMapper(iSoftmaxParser(), basic_softmax_bindings)
transpose_mapper = NodeMapper(TransposeParser(), basic_transpose_bindings)
unsqueeze_mapper = NodeMapper(UnsqueezeParser(), basic_reshape_bindings)

slice_mapper = NodeMapper(SliceParser(), basic_slice_bindings)

# Dummy nodes are intended for development purposes only!
# They should always generate compiler errors to not accidentally end up in production code
dummy_mapper = NodeMapper(DummyParser(), [dummy_binding])

cmsis_mapping = {
    'Add': AddLayer([add_mapper]),
    'CLCA': CLCALayer([clca_int8_mapper]),
    'DebugPrint': DebugPrintLayer([debug_print_mapper]),
    'Flatten': ReshapeLayer([flatten_mapper]),
    'Gather': GatherLayer([gather_mapper]),
    'iGELU': GELULayer([gelu_int8_mapper]),
    'iLayerNorm': LayerNormLayer([i_layer_norm_int8_mapper]),
    'IntegerDiv': DivLayer([integer_div_mapper]),
    'IntegerMean': ReduceMeanLayer([reduce_mean_mapper]),
    'iSoftmax': SoftmaxLayer([softmax_int8_mapper]),
    'LinearAttention': LinearAttentionLayer([linear_attention_int16_mapper]),
    'MatMul': MatMulLayer([mat_mul_mapper]),
    'MaxPool': MaxPoolLayer([max_pool2d_mapper]),
    'Mul': MulLayer([mul_mapper]),
    'Pad': PadLayer([pad1d_mapper, pad2d_mapper]),
    'ReduceMean': ReduceMeanLayer([reduce_mean_mapper]),
    'ReduceSum': ReduceSumLayer([reduce_sum_mapper]),
    'RequantizedConv': CMSISRQSConvLayer([conv2d_int8_mapper, dw_conv2d_int8_mapper, conv1d_mapper, dw_conv1d_mapper]),
    'RequantizedGemm': CMSISRQSGEMMLayer([gemm_mapper]),
    'RequantizediGELU': RQSiGELULayer([rq_gelu_int8_mapper]),
    'RequantShift': RequantShiftLayer([requant_shift_mapper]),
    'Reshape': ReshapeLayer([reshape_mapper]),
    'RQIntegerDiv': RQIntegerDivLayer([rq_integer_div_mapper]),
    'Transpose': TransposeLayer([transpose_mapper]),
    'Unsqueeze': ReshapeLayer([unsqueeze_mapper]),
    'Slice': SliceLayer([slice_mapper])
}


class CMSISVariableBuffer(VariableBuffer):

    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class CMSISTransientBuffer(TransientBuffer):

    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class CMSISConstantBuffer(ConstantBuffer):

    init_template = allocate_template.reference_global_init_template
    alloc_template = allocate_template.reference_global_allocate_template
    dealloc_template = free_template.reference_global_template


class CMSISStructBuffer(StructBuffer):

    init_template = allocate_template.reference_struct_init_template
    alloc_template = allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


# ExtractPaddingFromConvPass(),ExtractPaddingFromPoolPass(),
cmsis_optimizer = TopologyOptimizer(
    [
        IntegerDivRequantMergePass(),
        iGELURequantMergePass(),
        LinearAttentionAlignmentPass(),
        MHSAAlignmentPass(),
        MergeConstAddAndRequantPass(),
        ConvRequantMergePass(),
        GEMMRequantMergePass(),
        MatMulRequantMergePass(),
        # DebugPass("Conv", position='before'),
        # DebugPass("Pad", position='after'),
    ],
    name = "CMSISOptimizer")

include_list = ["arm_nnfunctions.h", "DeeployMath.h"]


class CMSISEngine(DeploymentEngine):

    def __init__(self, name: str, mapping = cmsis_mapping, init_code: str = "", include_list = include_list) -> None:
        super().__init__(name, mapping, init_code, include_list)


class CMSISPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = CMSISVariableBuffer,
                 constant_buffer = CMSISConstantBuffer,
                 struct_buffer = CMSISStructBuffer,
                 transient_buffer = CMSISTransientBuffer):
        if engines is None:
            engines = [CMSISEngine("cmsis")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
