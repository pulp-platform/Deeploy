# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    RemoveEmptyConvBiasPass, RemoveOnlySingletonReduceMeanPass
from Deeploy.DeeployTypes import ConstantBuffer, DeploymentEngine, DeploymentPlatform, NodeMapper, NodeTemplate, \
    StructBuffer, TopologyOptimizer, TransientBuffer, VariableBuffer
from Deeploy.Targets.Generic.Bindings import BasicAddBindings, BasicAveragePool1DBindings, BasicAveragePool2DBindings, \
    BasicBatchNormBindings, BasicCeilBindings, BasicClipBindings, BasicCol2ImBindings, BasicConcatBindings, \
    BasicConv1DBindings, BasicConv2DBindings, BasicConvTranspose1DBindings, BasicConvTranspose2DBindings, \
    BasicDebugPrintBindings, BasicDequantBindings, BasicDivBindings, BasicDWConv1DBinding, BasicDWConv2DBindings, \
    BasicEluBindings, BasicExpBindings, BasicFloorBindings, BasicGatherBindings, BasicGELUBindings, BasicGEMMBindings, \
    BasicGlobalAveragePoolBindings, BasicGlobalMaxPoolBindings, BasicGroupNormBindings, BasicHardSigmoidBindings, \
    BasicHardSwishBindings, BasicInstanceNormBindings, BasicITAPartialSoftmaxBinding, BasicITASoftmaxBinding, \
    BasicLayerNormBindings, BasicLeakyReluBindings, BasicMatMulBindings, BasicMaxPool1DBindings, \
    BasicMaxPool2DBindings, BasicMulBindings, BasicPad1DBindings, BasicPad2DBindings, BasicPowBindings, \
    BasicQuantBindings, BasicReduceLogSumExpBindings, BasicReduceMeanBindings, BasicReduceSumBindings, \
    BasicReluBinding, BasicReshapeBindings, BasicResizeBindings, BasicRQIntegerDivBinding, BasicRQSBindings, \
    BasicRQSGELUBinding, BasicScatterBindings, BasicSeluBindings, BasicSigmoidBindings, BasicSliceBindings, \
    BasicSoftmaxBindings, BasicSplitBindings, BasicSqrtBindings, BasicSubBindings, BasicSwishBindings, \
    BasicTanhBindings, BasicTransposeBindings, DummyBinding
from Deeploy.Targets.Generic.Layers import AddLayer, AveragePoolLayer, BatchNormalizationLayer, CeilLayer, ClipLayer, \
    Col2ImLayer, ConcatLayer, ConvLayer, ConvTransposeLayer, DebugPrintLayer, DequantLayer, DivLayer, EluLayer, \
    ExpLayer, FloorLayer, GatherLayer, GELULayer, GEMMLayer, GlobalAveragePoolLayer, GlobalMaxPoolLayer, \
    GroupNormLayer, InstanceNormLayer, ITAMaxLayer, LayerNormLayer, LeakyReluLayer, MatMulLayer, MaxPoolLayer, \
    MulLayer, PadLayer, PowLayer, QuantLayer, ReduceLogSumExpLayer, ReduceMeanLayer, ReduceSumLayer, ReluLayer, \
    RequantShiftLayer, ReshapeLayer, ResizeLayer, RQIntegerDivLayer, RQSiGELULayer, ScatterLayer, SeluLayer, \
    SigmoidLayer, SliceLayer, SoftmaxLayer, SplitLayer, SqrtLayer, SubLayer, SwishLayer, TanhLayer, TransposeLayer
from Deeploy.Targets.Generic.Parsers import AddParser, AveragePool1DParser, AveragePool2DParser, BatchNormParser, \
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
from Deeploy.Targets.Generic.Templates import AllocateTemplate, FreeTemplate
from Deeploy.Targets.Generic.TopologyOptimizationPasses.Passes import DequantPatternPass, ExtractPaddingFromConvPass, \
    ExtractPaddingFromPoolPass, MatMulAddMergePass, MergeConstAddAndRequantPass, QuantPatternPass, \
    iGELURequantMergePass

AddMapper = NodeMapper(AddParser(), BasicAddBindings)
SubMapper = NodeMapper(SubParser(), BasicSubBindings)
Conv1DMapper = NodeMapper(GenericConv1DParser(), BasicConv1DBindings)
Conv2DMapper = NodeMapper(GenericConv2DParser(), BasicConv2DBindings)
ConcatMapper = NodeMapper(ConcatParser(), BasicConcatBindings)
SplitMapper = NodeMapper(SplitParser(), BasicSplitBindings)
DebugMapper = NodeMapper(DebugParser(), BasicDebugPrintBindings)
DWConv1DMapper = NodeMapper(GenericDWConv1DParser(), [BasicDWConv1DBinding])
DWConv2DMapper = NodeMapper(GenericDWConv2DParser(), BasicDWConv2DBindings)
FlattenMapper = NodeMapper(FlattenParser(), BasicReshapeBindings)
GatherMapper = NodeMapper(GatherParser(), BasicGatherBindings)
GELUMapper = NodeMapper(GELUParser(), BasicGELUBindings)
GEMMMapper = NodeMapper(GenericGEMMParser(), BasicGEMMBindings)
LayerNormMapper = NodeMapper(LayerNormParser(), BasicLayerNormBindings)
iLayerNormMapper = NodeMapper(iLayerNormParser(), BasicLayerNormBindings)
DivMapper = NodeMapper(DivParser(), BasicDivBindings)
IntegerDivMapper = NodeMapper(IntegerDivParser(), BasicDivBindings)
ITAMaxMapper = NodeMapper(ITAMaxParser(), [BasicITASoftmaxBinding])
ITAPartialMaxMapper = NodeMapper(ITAPartialMaxParser(), [BasicITAPartialSoftmaxBinding])
MatMulMapper = NodeMapper(MatMulParser(), BasicMatMulBindings)
MaxPool2DMapper = NodeMapper(GenericMaxPool2DParser(), BasicMaxPool2DBindings)
MaxPool1DMapper = NodeMapper(MaxPool1DParser(), BasicMaxPool1DBindings)
MulMapper = NodeMapper(MulParser(), BasicMulBindings)
PowMapper = NodeMapper(PowParser(), BasicPowBindings)
SqrtMapper = NodeMapper(SqrtParser(), BasicSqrtBindings)
Pad1DMapper = NodeMapper(Pad1DParser(), BasicPad1DBindings)
Pad2DMapper = NodeMapper(Pad2DParser(), BasicPad2DBindings)
ReduceMeanMapper = NodeMapper(ReduceMeanParser(), BasicReduceMeanBindings)
ReduceLogSumExpMapper = NodeMapper(ReduceLogSumExpParser(), BasicReduceLogSumExpBindings)
ReduceSumMapper = NodeMapper(ReduceSumParser(), BasicReduceSumBindings)
ReluMapper = NodeMapper(ReluParser(), [BasicReluBinding])
RequantShiftMapper = NodeMapper(RequantShiftParser(), BasicRQSBindings)
ReshapeMapper = NodeMapper(ReshapeParser(), BasicReshapeBindings)
RQGELUMapper = NodeMapper(RQSiGELUParser(), [BasicRQSGELUBinding])
RQIntegerDivMapper = NodeMapper(RQIntegerDivParser(), [BasicRQIntegerDivBinding])
SoftmaxMapper = NodeMapper(SoftmaxParser(), BasicSoftmaxBindings)
iSoftmaxMapper = NodeMapper(iSoftmaxParser(), BasicSoftmaxBindings)
TransposeMapper = NodeMapper(TransposeParser(), BasicTransposeBindings)
UnsqueezeMapper = NodeMapper(UnsqueezeParser(), BasicReshapeBindings)
QuantMapper = NodeMapper(QuantParser(), BasicQuantBindings)
DequantMapper = NodeMapper(DequantParser(), BasicDequantBindings)
BatchNormalizationMapper = NodeMapper(BatchNormParser(), BasicBatchNormBindings)
ConvTranspose1DMapper = NodeMapper(ConvTranspose1DParser(), BasicConvTranspose1DBindings)
ConvTranspose2DMapper = NodeMapper(ConvTranspose2DParser(), BasicConvTranspose2DBindings)
SliceMapper = NodeMapper(SliceParser(), BasicSliceBindings)
CeilMapper = NodeMapper(CeilParser(), BasicCeilBindings)
FloorMapper = NodeMapper(FloorParser(), BasicFloorBindings)
ClipMapper = NodeMapper(ClipParser(), BasicClipBindings)
ExpMapper = NodeMapper(ExpParser(), BasicExpBindings)
TanhMapper = NodeMapper(TanhParser(), BasicTanhBindings)
SigmoidMapper = NodeMapper(SigmoidParser(), BasicSigmoidBindings)
SwishMapper = NodeMapper(SwishParser(), BasicSwishBindings)
HardSigmoidMapper = NodeMapper(HardSigmoidParser(), BasicHardSigmoidBindings)
HardSwishMapper = NodeMapper(HardSwishParser(), BasicHardSwishBindings)
EluMapper = NodeMapper(EluParser(), BasicEluBindings)
SeluMapper = NodeMapper(SeluParser(), BasicSeluBindings)
LeakyReluMapper = NodeMapper(LeakyReluParser(), BasicLeakyReluBindings)
InstanceNormMapper = NodeMapper(InstanceNormParser(), BasicInstanceNormBindings)
GroupNormMapper = NodeMapper(GroupNormParser(), BasicGroupNormBindings)
AveragePool1DMapper = NodeMapper(AveragePool1DParser(), BasicAveragePool1DBindings)
AveragePool2DMapper = NodeMapper(AveragePool2DParser(), BasicAveragePool2DBindings)
GlobalAveragePoolMapper = NodeMapper(GlobalAveragePoolParser(), BasicGlobalAveragePoolBindings)
GlobalMaxPoolMapper = NodeMapper(GlobalMaxPoolParser(), BasicGlobalMaxPoolBindings)
ScatterMapper = NodeMapper(ScatterParser(), BasicScatterBindings)
Col2ImMapper = NodeMapper(Col2ImParser(), BasicCol2ImBindings)
ResizeMapper = NodeMapper(ResizeParser(), BasicResizeBindings)

# Dummy nodes are intended for development purposes only!
# They should always generate compiler errors to not accidentally end up in production code
DummyMapper = NodeMapper(DummyParser(), [DummyBinding])

GenericMapping = {
    'Add': AddLayer([AddMapper]),
    'Sub': SubLayer([SubMapper]),
    'Conv': ConvLayer([Conv2DMapper, DWConv2DMapper, Conv1DMapper, DWConv1DMapper]),
    'Concat': ConcatLayer([ConcatMapper]),
    'DebugPrint': DebugPrintLayer([DebugMapper]),
    'Div': DivLayer([DivMapper]),
    'Elu': EluLayer([EluMapper]),
    'Flatten': ReshapeLayer([FlattenMapper]),
    'Gather': GatherLayer([GatherMapper]),
    'Gemm': GEMMLayer([GEMMMapper]),
    'iGELU': GELULayer([GELUMapper]),
    'Gelu': GELULayer([GELUMapper]),
    'LayerNormalization': LayerNormLayer([LayerNormMapper]),
    'LeakyRelu': LeakyReluLayer([LeakyReluMapper]),
    'iLayerNorm': LayerNormLayer([iLayerNormMapper]),
    'IntegerDiv': DivLayer([IntegerDivMapper]),
    'IntegerMean': ReduceMeanLayer([ReduceMeanMapper]),
    'Softmax': SoftmaxLayer([SoftmaxMapper]),
    'iSoftmax': SoftmaxLayer([iSoftmaxMapper]),
    'ITAMax': ITAMaxLayer([ITAMaxMapper]),
    'ITAPartialMax': ITAMaxLayer([ITAPartialMaxMapper]),
    'MatMul': GEMMLayer([MatMulMapper]),
    'MatMulInteger': MatMulLayer([MatMulMapper]),
    'MaxPool': MaxPoolLayer([MaxPool1DMapper, MaxPool2DMapper]),
    'Mul': MulLayer([MulMapper]),
    'Pow': PowLayer([PowMapper]),
    'Sqrt': SqrtLayer([SqrtMapper]),
    'Pad': PadLayer([Pad1DMapper, Pad2DMapper]),
    'ReduceMean': ReduceMeanLayer([ReduceMeanMapper]),
    'ReduceLogSumExp': ReduceLogSumExpLayer([ReduceLogSumExpMapper]),
    'ReduceSum': ReduceSumLayer([ReduceSumMapper]),
    'Relu': ReluLayer([ReluMapper]),
    'RequantizediGELU': RQSiGELULayer([RQGELUMapper]),
    'RequantShift': RequantShiftLayer([RequantShiftMapper]),
    'Reshape': ReshapeLayer([ReshapeMapper]),
    'RQIntegerDiv': RQIntegerDivLayer([RQIntegerDivMapper]),
    'Squeeze': ReshapeLayer([UnsqueezeMapper]),
    'Transpose': TransposeLayer([TransposeMapper]),
    'Unsqueeze': ReshapeLayer([UnsqueezeMapper]),
    'Slice': SliceLayer([SliceMapper]),
    'Split': SplitLayer([SplitMapper]),
    'Quant': QuantLayer([QuantMapper]),
    'Dequant': DequantLayer([DequantMapper]),
    'BatchNormalization': BatchNormalizationLayer([BatchNormalizationMapper]),
    'ConvTranspose': ConvTransposeLayer([ConvTranspose1DMapper, ConvTranspose2DMapper]),
    'Ceil': CeilLayer([CeilMapper]),
    'Floor': FloorLayer([FloorMapper]),
    'Clip': ClipLayer([ClipMapper]),
    'Exp': ExpLayer([ExpMapper]),
    'Selu': SeluLayer([SeluMapper]),
    'Tanh': TanhLayer([TanhMapper]),
    'Sigmoid': SigmoidLayer([SigmoidMapper]),
    'Swish': SwishLayer([SwishMapper]),
    'HardSigmoid': SigmoidLayer([HardSigmoidMapper]),
    'HardSwish': SwishLayer([HardSwishMapper]),
    'InstanceNormalization': InstanceNormLayer([InstanceNormMapper]),
    'GroupNormalization': GroupNormLayer([GroupNormMapper]),
    'AveragePool': AveragePoolLayer([AveragePool1DMapper, AveragePool2DMapper]),
    'GlobalAveragePool': GlobalAveragePoolLayer([GlobalAveragePoolMapper]),
    'GlobalMaxPool': GlobalMaxPoolLayer([GlobalMaxPoolMapper]),
    'Resize': ResizeLayer([ResizeMapper]),
    'Scatter': ScatterLayer([ScatterMapper]),
    'ScatterElements': ScatterLayer([ScatterMapper]),
    'Col2Im': Col2ImLayer([Col2ImMapper]),
    # # For example, you can use the DummpyMapper, in case you want to test
    # # deployment or optimizations with GlobalAveragePool nodes but did not yet
    # # implement the corresponding kernel
    # 'GlobalAveragePool': ConvLayer([DummyMapper]),
}


class GenericVariableBuffer(VariableBuffer):

    initTemplate = AllocateTemplate.referenceInitTemplate
    allocTemplate = AllocateTemplate.referenceAllocateTemplate
    deallocTemplate = FreeTemplate.referenceLocalTemplate


class GenericTransientBuffer(TransientBuffer):

    initTemplate = AllocateTemplate.referenceInitTemplate
    allocTemplate = AllocateTemplate.referenceAllocateTemplate
    deallocTemplate = FreeTemplate.referenceLocalTemplate


class GenericConstantBuffer(ConstantBuffer):

    initTemplate = AllocateTemplate.referenceGlobalInitTemplate
    allocTemplate = AllocateTemplate.referenceGlobalAllocateTemplate
    deallocTemplate = FreeTemplate.referenceGlobalTemplate


class GenericStructBuffer(StructBuffer):

    initTemplate = AllocateTemplate.referenceStructInitTemplate
    allocTemplate = AllocateTemplate.referenceStructAllocateTemplate
    deallocTemplate = NodeTemplate("")


GenericOptimizer = TopologyOptimizer(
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

includeList = ["DeeployBasicMath.h"]


class GenericEngine(DeploymentEngine):

    def __init__(self, name: str, Mapping = GenericMapping, initCode: str = "", includeList = includeList) -> None:
        super().__init__(name, Mapping, initCode, includeList)


class GenericPlatform(DeploymentPlatform):

    def __init__(self,
                 engines = None,
                 variableBuffer = GenericVariableBuffer,
                 constantBuffer = GenericConstantBuffer,
                 structBuffer = GenericStructBuffer,
                 transientBuffer = GenericTransientBuffer):
        if engines is None:
            engines = [GenericEngine("Generic")]
        super().__init__(engines, variableBuffer, constantBuffer, structBuffer, transientBuffer)
