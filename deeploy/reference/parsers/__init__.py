# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.reference.parsers.activation import EluParser, GELUGradParser, GELUParser, HardSigmoidParser, \
    HardSwishParser, LeakyReluParser, ReluParser, RQSiGELUParser, RQSiHardswishParser, SeluParser, SigmoidParser, \
    SwishParser, TanhParser, iHardswishParser
from deeploy.reference.parsers.attention import CLCAParser, LinearAttentionParser, MHSAParser
from deeploy.reference.parsers.conv import Conv1DParser, Conv2DParser, ConvParser, GenericConv1DParser, \
    GenericConv2DParser, GenericDWConv1DParser, GenericDWConv2DParser, RQSConv1DParser, RQSConv2DParser
from deeploy.reference.parsers.conv_transpose import Col2ImParser, ConvTranspose1DParser, ConvTranspose2DParser
from deeploy.reference.parsers.debug import DebugParser, DummyParser
from deeploy.reference.parsers.elementwise import AddParser, DivParser, IntegerDivParser, MulParser, PowParser, \
    RQAddParser, RQIntegerDivParser, SubParser
from deeploy.reference.parsers.matmul import GEMMParser, GenericGEMMParser, MatMulParser, RQGEMMParser, RQMatMulParser
from deeploy.reference.parsers.normalization import BatchNormParser, GroupNormParser, InstanceNormParser, \
    LayerNormGradParser, LayerNormParser, iLayerNormParser, iNoNormParser, iRMSNormParser
from deeploy.reference.parsers.pool import AveragePool1DParser, AveragePool2DParser, GenericMaxPool2DParser, \
    GlobalAveragePoolParser, GlobalMaxPoolParser, MaxPool1DParser, MaxPool2DParser
from deeploy.reference.parsers.quantization import DequantParser, QuantParser, RequantShiftParser, RQSParserInterface, \
    UniformRequantShiftParser
from deeploy.reference.parsers.reduce import ReduceLogSumExpParser, ReduceMeanParser, ReduceSumParser
from deeploy.reference.parsers.shape import ConcatParser, FlattenParser, GatherParser, Pad1DParser, Pad2DParser, \
    ReshapeParser, ResizeParser, ScatterParser, SliceParser, SplitParser, TransposeParser, UnsqueezeParser
from deeploy.reference.parsers.softmax import ITAMaxParser, ITAPartialMaxParser, SoftmaxGradParser, SoftmaxParser, \
    iSoftmaxParser
from deeploy.reference.parsers.training import SGDParser, SoftmaxCrossEntropyLossGradParser, \
    SoftmaxCrossEntropyLossParser
from deeploy.reference.parsers.unary import CeilParser, ClipParser, ExpParser, FloorParser, SqrtParser

__all__ = [
    "AddParser",
    "AveragePool1DParser",
    "AveragePool2DParser",
    "BatchNormParser",
    "CLCAParser",
    "CeilParser",
    "ClipParser",
    "Col2ImParser",
    "ConcatParser",
    "Conv1DParser",
    "Conv2DParser",
    "ConvParser",
    "ConvTranspose1DParser",
    "ConvTranspose2DParser",
    "DebugParser",
    "DequantParser",
    "DivParser",
    "DummyParser",
    "EluParser",
    "ExpParser",
    "FlattenParser",
    "FloorParser",
    "GELUGradParser",
    "GELUParser",
    "GEMMParser",
    "GatherParser",
    "GenericConv1DParser",
    "GenericConv2DParser",
    "GenericDWConv1DParser",
    "GenericDWConv2DParser",
    "GenericGEMMParser",
    "GenericMaxPool2DParser",
    "GlobalAveragePoolParser",
    "GlobalMaxPoolParser",
    "GroupNormParser",
    "HardSigmoidParser",
    "HardSwishParser",
    "ITAMaxParser",
    "ITAPartialMaxParser",
    "InstanceNormParser",
    "IntegerDivParser",
    "LayerNormGradParser",
    "LayerNormParser",
    "LeakyReluParser",
    "LinearAttentionParser",
    "MHSAParser",
    "MatMulParser",
    "MaxPool1DParser",
    "MaxPool2DParser",
    "MulParser",
    "Pad1DParser",
    "Pad2DParser",
    "PowParser",
    "QuantParser",
    "RQAddParser",
    "RQGEMMParser",
    "RQIntegerDivParser",
    "RQMatMulParser",
    "RQSConv1DParser",
    "RQSConv2DParser",
    "RQSParserInterface",
    "RQSiGELUParser",
    "RQSiHardswishParser",
    "ReduceLogSumExpParser",
    "ReduceMeanParser",
    "ReduceSumParser",
    "ReluParser",
    "RequantShiftParser",
    "ReshapeParser",
    "ResizeParser",
    "SGDParser",
    "ScatterParser",
    "SeluParser",
    "SigmoidParser",
    "SliceParser",
    "SoftmaxCrossEntropyLossGradParser",
    "SoftmaxCrossEntropyLossParser",
    "SoftmaxGradParser",
    "SoftmaxParser",
    "SplitParser",
    "SqrtParser",
    "SubParser",
    "SwishParser",
    "TanhParser",
    "TransposeParser",
    "UniformRequantShiftParser",
    "UnsqueezeParser",
    "iHardswishParser",
    "iLayerNormParser",
    "iNoNormParser",
    "iRMSNormParser",
    "iSoftmaxParser",
]
