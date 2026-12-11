# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.common.optimization_passes.topology_optimization_passes.lowering_optimization_passes import \
    RemoveEmptyConvBiasPass, RemoveOnlySingletonReduceMeanPass
from deeploy.deeploy_types import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from deeploy.targets.generic.bindings import basic_add_bindings, basic_average_pool1d_bindings, \
    basic_average_pool2d_bindings, basic_batch_norm_bindings, basic_ceil_bindings, basic_clip_bindings, \
    basic_col2_im_bindings, basic_concat_bindings, basic_conv1d_bindings, basic_conv2d_bindings, \
    basic_conv_transpose1d_bindings, basic_conv_transpose2d_bindings, basic_debug_print_bindings, \
    basic_dequant_bindings, basic_div_bindings, basic_dw_conv1d_binding, basic_dw_conv2d_bindings, basic_elu_bindings, \
    basic_exp_bindings, basic_floor_bindings, basic_gather_bindings, basic_gelu_bindings, basic_gemm_bindings, \
    basic_global_average_pool_bindings, basic_global_max_pool_bindings, basic_group_norm_bindings, \
    basic_hard_sigmoid_bindings, basic_hard_swish_bindings, basic_instance_norm_bindings, \
    basic_ita_partial_softmax_binding, basic_ita_softmax_binding, basic_layer_norm_bindings, \
    basic_leaky_relu_bindings, basic_mat_mul_bindings, basic_max_pool1d_bindings, basic_max_pool2d_bindings, \
    basic_mul_bindings, basic_pad1d_bindings, basic_pad2d_bindings, basic_pow_bindings, basic_quant_bindings, \
    basic_reduce_log_sum_exp_bindings, basic_reduce_mean_bindings, basic_reduce_sum_bindings, basic_relu_binding, \
    basic_reshape_bindings, basic_resize_bindings, basic_rq_integer_div_binding, basic_rqs_bindings, \
    basic_rqs_gelu_binding, basic_scatter_bindings, basic_selu_bindings, basic_sigmoid_bindings, basic_slice_bindings, \
    basic_softmax_bindings, basic_split_bindings, basic_sqrt_bindings, basic_sub_bindings, basic_swish_bindings, \
    basic_tanh_bindings, basic_transpose_bindings, dummy_binding
from deeploy.targets.generic.layers import AddLayer, AveragePoolLayer, BatchNormalizationLayer, CeilLayer, ClipLayer, \
    Col2ImLayer, ConcatLayer, ConvLayer, ConvTransposeLayer, DebugPrintLayer, DequantLayer, DivLayer, EluLayer, \
    ExpLayer, FloorLayer, GatherLayer, GELULayer, GEMMLayer, GlobalAveragePoolLayer, GlobalMaxPoolLayer, \
    GroupNormLayer, InstanceNormLayer, ITAMaxLayer, LayerNormLayer, LeakyReluLayer, MatMulLayer, MaxPoolLayer, \
    MulLayer, PadLayer, PowLayer, QuantLayer, ReduceLogSumExpLayer, ReduceMeanLayer, ReduceSumLayer, ReluLayer, \
    RequantShiftLayer, ReshapeLayer, ResizeLayer, RQIntegerDivLayer, RQSiGELULayer, ScatterLayer, SeluLayer, \
    SigmoidLayer, SliceLayer, SoftmaxLayer, SplitLayer, SqrtLayer, SubLayer, SwishLayer, TanhLayer, TransposeLayer
from deeploy.targets.generic.parsers import AddParser, AveragePool1DParser, AveragePool2DParser, BatchNormParser, \
    CeilParser, ClipParser, Col2ImParser, ConcatParser, ConvTranspose1DParser, ConvTranspose2DParser, DebugParser, \
    DequantParser, DivParser, DummyParser, EluParser, ExpParser, FlattenParser, FloorParser, GatherParser, GELUParser, \
    GenericConv1DParser, GenericConv2DParser, GenericDWConv1DParser, GenericDWConv2DParser, GenericGEMMParser, \
    GenericMaxPool2DParser, GlobalAveragePoolParser, GlobalMaxPoolParser, GroupNormParser, HardSigmoidParser, \
    HardSwishParser, InstanceNormParser, IntegerDivParser, ITAMaxParser, ITAPartialMaxParser, LayerNormParser, \
    LeakyReluParser, MatMulParser, MaxPool1DParser, MulParser, Pad1DParser, Pad2DParser, PowParser, QuantParser, \
    ReduceLogSumExpParser, ReduceMeanParser, ReduceSumParser, ReluParser, RequantShiftParser, ReshapeParser, \
    ResizeParser, RQIntegerDivParser, RQSiGELUParser, ScatterParser, SeluParser, SigmoidParser, SliceParser, \
    SoftmaxParser, SplitParser, SqrtParser, SubParser, SwishParser, TanhParser, TransposeParser, UnsqueezeParser, \
    iLayerNormParser, iSoftmaxParser
from deeploy.targets.generic.templates import allocate_template, free_template
from deeploy.targets.generic.topology_optimization_passes.passes import DequantPatternPass, \
    ExtractPaddingFromConvPass, ExtractPaddingFromPoolPass, MatMulAddMergePass, MergeConstAddAndRequantPass, \
    QuantPatternPass, iGELURequantMergePass

add_mapper = NodeMapper(AddParser(), basic_add_bindings)
sub_mapper = NodeMapper(SubParser(), basic_sub_bindings)
conv1d_mapper = NodeMapper(GenericConv1DParser(), basic_conv1d_bindings)
conv2d_mapper = NodeMapper(GenericConv2DParser(), basic_conv2d_bindings)
concat_mapper = NodeMapper(ConcatParser(), basic_concat_bindings)
split_mapper = NodeMapper(SplitParser(), basic_split_bindings)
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
reduce_log_sum_exp_mapper = NodeMapper(ReduceLogSumExpParser(), basic_reduce_log_sum_exp_bindings)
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
tanh_mapper = NodeMapper(TanhParser(), basic_tanh_bindings)
sigmoid_mapper = NodeMapper(SigmoidParser(), basic_sigmoid_bindings)
swish_mapper = NodeMapper(SwishParser(), basic_swish_bindings)
hard_sigmoid_mapper = NodeMapper(HardSigmoidParser(), basic_hard_sigmoid_bindings)
hard_swish_mapper = NodeMapper(HardSwishParser(), basic_hard_swish_bindings)
elu_mapper = NodeMapper(EluParser(), basic_elu_bindings)
selu_mapper = NodeMapper(SeluParser(), basic_selu_bindings)
leaky_relu_mapper = NodeMapper(LeakyReluParser(), basic_leaky_relu_bindings)
instance_norm_mapper = NodeMapper(InstanceNormParser(), basic_instance_norm_bindings)
group_norm_mapper = NodeMapper(GroupNormParser(), basic_group_norm_bindings)
average_pool1d_mapper = NodeMapper(AveragePool1DParser(), basic_average_pool1d_bindings)
average_pool2d_mapper = NodeMapper(AveragePool2DParser(), basic_average_pool2d_bindings)
global_average_pool_mapper = NodeMapper(GlobalAveragePoolParser(), basic_global_average_pool_bindings)
global_max_pool_mapper = NodeMapper(GlobalMaxPoolParser(), basic_global_max_pool_bindings)
scatter_mapper = NodeMapper(ScatterParser(), basic_scatter_bindings)
col2_im_mapper = NodeMapper(Col2ImParser(), basic_col2_im_bindings)
resize_mapper = NodeMapper(ResizeParser(), basic_resize_bindings)

# Dummy nodes are intended for development purposes only!
# They should always generate compiler errors to not accidentally end up in production code
dummy_mapper = NodeMapper(DummyParser(), [dummy_binding])

generic_mapping = {
    'Add': AddLayer([add_mapper]),
    'Sub': SubLayer([sub_mapper]),
    'Conv': ConvLayer([conv2d_mapper, dw_conv2d_mapper, conv1d_mapper, dw_conv1d_mapper]),
    'Concat': ConcatLayer([concat_mapper]),
    'DebugPrint': DebugPrintLayer([debug_mapper]),
    'Div': DivLayer([div_mapper]),
    'Elu': EluLayer([elu_mapper]),
    'Flatten': ReshapeLayer([flatten_mapper]),
    'Gather': GatherLayer([gather_mapper]),
    'Gemm': GEMMLayer([gemm_mapper]),
    'iGELU': GELULayer([gelu_mapper]),
    'Gelu': GELULayer([gelu_mapper]),
    'LayerNormalization': LayerNormLayer([layer_norm_mapper]),
    'LeakyRelu': LeakyReluLayer([leaky_relu_mapper]),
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
    'ReduceLogSumExp': ReduceLogSumExpLayer([reduce_log_sum_exp_mapper]),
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
    'Split': SplitLayer([split_mapper]),
    'Quant': QuantLayer([quant_mapper]),
    'Dequant': DequantLayer([dequant_mapper]),
    'BatchNormalization': BatchNormalizationLayer([batch_normalization_mapper]),
    'ConvTranspose': ConvTransposeLayer([conv_transpose1d_mapper, conv_transpose2d_mapper]),
    'Ceil': CeilLayer([ceil_mapper]),
    'Floor': FloorLayer([floor_mapper]),
    'Clip': ClipLayer([clip_mapper]),
    'Exp': ExpLayer([exp_mapper]),
    'Selu': SeluLayer([selu_mapper]),
    'Tanh': TanhLayer([tanh_mapper]),
    'Sigmoid': SigmoidLayer([sigmoid_mapper]),
    'Swish': SwishLayer([swish_mapper]),
    'HardSigmoid': SigmoidLayer([hard_sigmoid_mapper]),
    'HardSwish': SwishLayer([hard_swish_mapper]),
    'InstanceNormalization': InstanceNormLayer([instance_norm_mapper]),
    'GroupNormalization': GroupNormLayer([group_norm_mapper]),
    'AveragePool': AveragePoolLayer([average_pool1d_mapper, average_pool2d_mapper]),
    'GlobalAveragePool': GlobalAveragePoolLayer([global_average_pool_mapper]),
    'GlobalMaxPool': GlobalMaxPoolLayer([global_max_pool_mapper]),
    'Resize': ResizeLayer([resize_mapper]),
    'Scatter': ScatterLayer([scatter_mapper]),
    'ScatterElements': ScatterLayer([scatter_mapper]),
    'Col2Im': Col2ImLayer([col2_im_mapper]),
    # # For example, you can use the DummpyMapper, in case you want to test
    # # deployment or optimizations with GlobalAveragePool nodes but did not yet
    # # implement the corresponding kernel
    # 'GlobalAveragePool': ConvLayer([DummyMapper]),
}


class GenericVariableBuffer(VariableBuffer):

    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class GenericTransientBuffer(TransientBuffer):

    init_template = allocate_template.reference_init_template
    alloc_template = allocate_template.reference_allocate_template
    dealloc_template = free_template.reference_local_template


class GenericConstantBuffer(ConstantBuffer):

    init_template = allocate_template.reference_global_init_template
    alloc_template = allocate_template.reference_global_allocate_template
    dealloc_template = free_template.reference_global_template


class GenericStructBuffer(StructBuffer):

    init_template = allocate_template.reference_struct_init_template
    alloc_template = allocate_template.reference_struct_allocate_template
    dealloc_template = NodeTemplate("")


generic_optimizer = TopologyOptimizer(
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
    name = "GenericOptimizer")

include_list = ["DeeployBasicMath.h"]


class GenericEngine(DeploymentEngine):

    def __init__(self, name: str, mapping = generic_mapping, init_code: str = "", include_list = include_list) -> None:
        super().__init__(name, mapping, init_code, include_list)


class GenericPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variable_buffer = GenericVariableBuffer,
                 constant_buffer = GenericConstantBuffer,
                 struct_buffer = GenericStructBuffer,
                 transient_buffer = GenericTransientBuffer):
        if engines is None:
            engines = [GenericEngine("Generic")]
        super().__init__(engines, variable_buffer, constant_buffer, struct_buffer, transient_buffer)
