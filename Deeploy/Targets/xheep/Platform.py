# SPDX-FileCopyrightText: 2026 EPFL
#
# SPDX-License-Identifier: Apache-2.0
#
# File: Platform.py
# Author: Mohammad Hossein Nikkhah
# Description:


from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    RemoveEmptyConvBiasPass, RemoveOnlySingletonReduceMeanPass
from Deeploy.DeeployTypes import DeploymentEngine, NodeMapper, TopologyOptimizer
from Deeploy.Targets.Generic.Bindings import basic_add_bindings, basic_average_pool1d_bindings, \
    basic_average_pool2d_bindings, basic_batch_norm_bindings, basic_ceil_bindings, basic_clip_bindings, \
    basic_concat_bindings, basic_conv1d_bindings, basic_conv2d_bindings, basic_conv_transpose1d_bindings, \
    basic_conv_transpose2d_bindings, basic_debug_print_bindings, basic_dequant_bindings, basic_div_bindings, \
    basic_dw_conv1d_binding, basic_dw_conv2d_bindings, basic_exp_bindings, basic_floor_bindings, \
    basic_gather_bindings, basic_gelu_bindings, basic_gemm_bindings, basic_global_average_pool_bindings, \
    basic_global_max_pool_bindings, basic_group_norm_bindings, basic_hard_sigmoid_bindings, basic_hard_swish_bindings, \
    basic_instance_norm_bindings, basic_ita_partial_softmax_binding, basic_ita_softmax_binding, \
    basic_layer_norm_bindings, basic_mat_mul_bindings, basic_max_pool1d_bindings, basic_max_pool2d_bindings, \
    basic_mul_bindings, basic_pad1d_bindings, basic_pad2d_bindings, basic_pow_bindings, basic_quant_bindings, \
    basic_reduce_mean_bindings, basic_reduce_sum_bindings, basic_relu_binding, basic_reshape_bindings, \
    basic_rq_integer_div_binding, basic_rqs_bindings, basic_rqs_gelu_binding, basic_sigmoid_bindings, \
    basic_slice_bindings, basic_softmax_bindings, basic_sqrt_bindings, basic_sub_bindings, basic_swish_bindings, \
    basic_transpose_bindings
from Deeploy.Targets.Generic.Layers import AddLayer, AveragePoolLayer, BatchNormalizationLayer, CeilLayer, ClipLayer, \
    ConcatLayer, ConvLayer, ConvTransposeLayer, DebugPrintLayer, DequantLayer, DivLayer, ExpLayer, FloorLayer, \
    GatherLayer, GELULayer, GEMMLayer, GlobalAveragePoolLayer, GlobalMaxPoolLayer, GroupNormLayer, InstanceNormLayer, \
    ITAMaxLayer, LayerNormLayer, MatMulLayer, MaxPoolLayer, MulLayer, PadLayer, PowLayer, QuantLayer, ReduceMeanLayer, \
    ReduceSumLayer, ReluLayer, RequantShiftLayer, ReshapeLayer, RQIntegerDivLayer, RQSiGELULayer, SigmoidLayer, \
    SliceLayer, SoftmaxLayer, SqrtLayer, SubLayer, SwishLayer, TransposeLayer
from Deeploy.Targets.Generic.Parsers import AddParser, AveragePool1DParser, AveragePool2DParser, BatchNormParser, \
    CeilParser, ClipParser, ConcatParser, ConvTranspose1DParser, ConvTranspose2DParser, DebugParser, DequantParser, \
    DivParser, ExpParser, FlattenParser, FloorParser, GatherParser, GELUParser, GenericConv1DParser, \
    GenericConv2DParser, GenericDWConv1DParser, GenericDWConv2DParser, GenericGEMMParser, GenericMaxPool2DParser, \
    GlobalAveragePoolParser, GlobalMaxPoolParser, GroupNormParser, HardSigmoidParser, HardSwishParser, \
    InstanceNormParser, IntegerDivParser, ITAMaxParser, ITAPartialMaxParser, LayerNormParser, MatMulParser, \
    MaxPool1DParser, MulParser, Pad1DParser, Pad2DParser, PowParser, QuantParser, ReduceMeanParser, ReduceSumParser, \
    ReluParser, RequantShiftParser, ReshapeParser, RQIntegerDivParser, RQSiGELUParser, SigmoidParser, SliceParser, \
    SoftmaxParser, SqrtParser, SubParser, SwishParser, TransposeParser, UnsqueezeParser, iLayerNormParser, \
    iSoftmaxParser
from Deeploy.Targets.Generic.Platform import GenericConstantBuffer, GenericPlatform, GenericStructBuffer, \
    GenericTransientBuffer, GenericVariableBuffer
from Deeploy.Targets.Generic.TopologyOptimizationPasses.Passes import DequantPatternPass, ExtractPaddingFromConvPass, \
    ExtractPaddingFromPoolPass, MatMulAddMergePass, MergeConstAddAndRequantPass, QuantPatternPass, \
    iGELURequantMergePass

add_mapper = NodeMapper(AddParser(), basic_add_bindings)
sub_mapper = NodeMapper(SubParser(), basic_sub_bindings)
conv1d_mapper = NodeMapper(GenericConv1DParser(), basic_conv1d_bindings)
conv2d_mapper = NodeMapper(GenericConv2DParser(), basic_conv2d_bindings)
concat_mapper = NodeMapper(ConcatParser(), basic_concat_bindings)
debug_mapper = NodeMapper(DebugParser(), basic_debug_print_bindings)
dw_conv1d_mapper = NodeMapper(GenericDWConv1DParser(), [basic_dw_conv1d_binding])
dw_conv2d_mapper = NodeMapper(GenericDWConv2DParser(), basic_dw_conv2d_bindings)
flatten_mapper = NodeMapper(FlattenParser(), basic_reshape_bindings)
gather_mapper = NodeMapper(GatherParser(), basic_gather_bindings)
gelu_mapper = NodeMapper(GELUParser(), basic_gelu_bindings)
gemm_mapper = NodeMapper(GenericGEMMParser(), basic_gemm_bindings)
layer_norm_mapper = NodeMapper(LayerNormParser(), basic_layer_norm_bindings)
i_layer_norm_mapper = NodeMapper(iLayerNormParser(), basic_layer_norm_bindings)
div_mapper = NodeMapper(DivParser(), basic_div_bindings)
integer_div_mapper = NodeMapper(IntegerDivParser(), basic_div_bindings)
ita_max_mapper = NodeMapper(ITAMaxParser(), [basic_ita_softmax_binding])
ita_partial_max_mapper = NodeMapper(ITAPartialMaxParser(), [basic_ita_partial_softmax_binding])
mat_mul_mapper = NodeMapper(MatMulParser(), basic_mat_mul_bindings)
max_pool2d_mapper = NodeMapper(GenericMaxPool2DParser(), basic_max_pool2d_bindings)
max_pool1d_mapper = NodeMapper(MaxPool1DParser(), basic_max_pool1d_bindings)
mul_mapper = NodeMapper(MulParser(), basic_mul_bindings)
pow_mapper = NodeMapper(PowParser(), basic_pow_bindings)
sqrt_mapper = NodeMapper(SqrtParser(), basic_sqrt_bindings)
pad1d_mapper = NodeMapper(Pad1DParser(), basic_pad1d_bindings)
pad2d_mapper = NodeMapper(Pad2DParser(), basic_pad2d_bindings)
reduce_mean_mapper = NodeMapper(ReduceMeanParser(), basic_reduce_mean_bindings)
reduce_sum_mapper = NodeMapper(ReduceSumParser(), basic_reduce_sum_bindings)
relu_mapper = NodeMapper(ReluParser(), [basic_relu_binding])
requant_shift_mapper = NodeMapper(RequantShiftParser(), basic_rqs_bindings)
reshape_mapper = NodeMapper(ReshapeParser(), basic_reshape_bindings)
rq_gelu_mapper = NodeMapper(RQSiGELUParser(), [basic_rqs_gelu_binding])
rq_integer_div_mapper = NodeMapper(RQIntegerDivParser(), [basic_rq_integer_div_binding])
softmax_mapper = NodeMapper(SoftmaxParser(), basic_softmax_bindings)
i_softmax_mapper = NodeMapper(iSoftmaxParser(), basic_softmax_bindings)
transpose_mapper = NodeMapper(TransposeParser(), basic_transpose_bindings)
unsqueeze_mapper = NodeMapper(UnsqueezeParser(), basic_reshape_bindings)
quant_mapper = NodeMapper(QuantParser(), basic_quant_bindings)
dequant_mapper = NodeMapper(DequantParser(), basic_dequant_bindings)
batch_normalization_mapper = NodeMapper(BatchNormParser(), basic_batch_norm_bindings)
conv_transpose1d_mapper = NodeMapper(ConvTranspose1DParser(), basic_conv_transpose1d_bindings)
conv_transpose2d_mapper = NodeMapper(ConvTranspose2DParser(), basic_conv_transpose2d_bindings)
slice_mapper = NodeMapper(SliceParser(), basic_slice_bindings)
ceil_mapper = NodeMapper(CeilParser(), basic_ceil_bindings)
floor_mapper = NodeMapper(FloorParser(), basic_floor_bindings)
clip_mapper = NodeMapper(ClipParser(), basic_clip_bindings)
exp_mapper = NodeMapper(ExpParser(), basic_exp_bindings)
sigmoid_mapper = NodeMapper(SigmoidParser(), basic_sigmoid_bindings)
swish_mapper = NodeMapper(SwishParser(), basic_swish_bindings)
hard_sigmoid_mapper = NodeMapper(HardSigmoidParser(), basic_hard_sigmoid_bindings)
hard_swish_mapper = NodeMapper(HardSwishParser(), basic_hard_swish_bindings)
instance_norm_mapper = NodeMapper(InstanceNormParser(), basic_instance_norm_bindings)
group_norm_mapper = NodeMapper(GroupNormParser(), basic_group_norm_bindings)
average_pool1d_mapper = NodeMapper(AveragePool1DParser(), basic_average_pool1d_bindings)
average_pool2d_mapper = NodeMapper(AveragePool2DParser(), basic_average_pool2d_bindings)
global_average_pool_mapper = NodeMapper(GlobalAveragePoolParser(), basic_global_average_pool_bindings)
global_max_pool_mapper = NodeMapper(GlobalMaxPoolParser(), basic_global_max_pool_bindings)

xheep_mapping = {
    'Add': AddLayer([add_mapper]),
    'Sub': SubLayer([sub_mapper]),
    'Conv': ConvLayer([conv2d_mapper, dw_conv2d_mapper, conv1d_mapper, dw_conv1d_mapper]),
    'Concat': ConcatLayer([concat_mapper]),
    'DebugPrint': DebugPrintLayer([debug_mapper]),
    'Div': DivLayer([div_mapper]),
    'Flatten': ReshapeLayer([flatten_mapper]),
    'Gather': GatherLayer([gather_mapper]),
    'Gemm': GEMMLayer([gemm_mapper]),
    'iGELU': GELULayer([gelu_mapper]),
    'Gelu': GELULayer([gelu_mapper]),
    'LayerNormalization': LayerNormLayer([layer_norm_mapper]),
    'iLayerNorm': LayerNormLayer([i_layer_norm_mapper]),
    'IntegerDiv': DivLayer([integer_div_mapper]),
    'IntegerMean': ReduceMeanLayer([reduce_mean_mapper]),
    'Softmax': SoftmaxLayer([softmax_mapper]),
    'iSoftmax': SoftmaxLayer([i_softmax_mapper]),
    'ITAMax': ITAMaxLayer([ita_max_mapper]),
    'ITAPartialMax': ITAMaxLayer([ita_partial_max_mapper]),
    'MatMul': GEMMLayer([mat_mul_mapper]),
    'MatMulInteger': MatMulLayer([mat_mul_mapper]),
    'MaxPool': MaxPoolLayer([max_pool1d_mapper, max_pool2d_mapper]),
    'Mul': MulLayer([mul_mapper]),
    'Pow': PowLayer([pow_mapper]),
    'Sqrt': SqrtLayer([sqrt_mapper]),
    'Pad': PadLayer([pad1d_mapper, pad2d_mapper]),
    'ReduceMean': ReduceMeanLayer([reduce_mean_mapper]),
    'ReduceSum': ReduceSumLayer([reduce_sum_mapper]),
    'Relu': ReluLayer([relu_mapper]),
    'RequantizediGELU': RQSiGELULayer([rq_gelu_mapper]),
    'RequantShift': RequantShiftLayer([requant_shift_mapper]),
    'Reshape': ReshapeLayer([reshape_mapper]),
    'RQIntegerDiv': RQIntegerDivLayer([rq_integer_div_mapper]),
    'Squeeze': ReshapeLayer([unsqueeze_mapper]),
    'Transpose': TransposeLayer([transpose_mapper]),
    'Unsqueeze': ReshapeLayer([unsqueeze_mapper]),
    'Slice': SliceLayer([slice_mapper]),
    'Quant': QuantLayer([quant_mapper]),
    'Dequant': DequantLayer([dequant_mapper]),
    'BatchNormalization': BatchNormalizationLayer([batch_normalization_mapper]),
    'ConvTranspose': ConvTransposeLayer([conv_transpose1d_mapper, conv_transpose2d_mapper]),
    'Ceil': CeilLayer([ceil_mapper]),
    'Floor': FloorLayer([floor_mapper]),
    'Clip': ClipLayer([clip_mapper]),
    'Exp': ExpLayer([exp_mapper]),
    'Sigmoid': SigmoidLayer([sigmoid_mapper]),
    'Swish': SwishLayer([swish_mapper]),
    'HardSigmoid': SigmoidLayer([hard_sigmoid_mapper]),
    'HardSwish': SwishLayer([hard_swish_mapper]),
    'InstanceNormalization': InstanceNormLayer([instance_norm_mapper]),
    'GroupNormalization': GroupNormLayer([group_norm_mapper]),
    'AveragePool': AveragePoolLayer([average_pool1d_mapper, average_pool2d_mapper]),
    'GlobalAveragePool': GlobalAveragePoolLayer([global_average_pool_mapper]),
    'GlobalMaxPool': GlobalMaxPoolLayer([global_max_pool_mapper]),
}


class XHeepVariableBuffer(GenericVariableBuffer):

    def __init__(self, name = '', shape = ..., aliases = None):
        super().__init__(name, shape, aliases)


class XHeepTransientBuffer(GenericTransientBuffer):

    def __init__(self, name = '', size = 0):
        super().__init__(name, size)


class XHeepConstantBuffer(GenericConstantBuffer):

    def __init__(self, name = '', shape = ..., values = ...):
        super().__init__(name, shape, values)


class XHeepStructBuffer(GenericStructBuffer):

    def __init__(self, name, struct_dict):
        super().__init__(name, struct_dict)


xheep_optimizer = TopologyOptimizer(
    [
        QuantPatternPass(),
        DequantPatternPass(),
        iGELURequantMergePass(),
        MatMulAddMergePass(),
        MergeConstAddAndRequantPass(),
        ExtractPaddingFromConvPass(),
        ExtractPaddingFromPoolPass(),
        RemoveEmptyConvBiasPass(),
        RemoveOnlySingletonReduceMeanPass(),
        # DebugPrintPass(r'.*[Mm]at[Mm]ul.*', position = 'after'),
    ],
    name = "XHeepOptimizer")

## TODO: move to crt code
include_list = ["DeeployBasicMath.h", "csr.h"]
init_code = """
  CSR_SET_BITS(CSR_REG_MSTATUS, (0x1 << 13));       // ENABLES FP INSTRUCTIONS
"""


class XHeepEngine(DeploymentEngine):

    def __init__(self,
                 name: str,
                 mapping = xheep_mapping,
                 init_code: str = init_code,
                 include_list = include_list) -> None:
        super().__init__(name, mapping, init_code, include_list)


class XHeepPlatform(GenericPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = XHeepVariableBuffer,
                 constant_buffer = XHeepConstantBuffer,
                 struct_buffer = XHeepStructBuffer,
                 transient_buffer = XHeepTransientBuffer):
        if engines is None:
            engines = [XHeepEngine("XHeep")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
