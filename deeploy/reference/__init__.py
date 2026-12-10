# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.reference.buffers import ReferenceConstantBuffer, ReferenceStructBuffer, ReferenceTransientBuffer, \
    ReferenceVariableBuffer
from deeploy.reference.layers import AddLayer, AveragePoolLayer, BatchNormalizationLayer, CeilLayer, CLCALayer, \
    ClipLayer, Col2ImLayer, ConcatLayer, ConvLayer, ConvTransposeLayer, DebugPrintLayer, DequantLayer, DivLayer, \
    EluLayer, ExpLayer, FloorLayer, GatherLayer, GELUGradLayer, GELULayer, GEMMLayer, GlobalAveragePoolLayer, \
    GlobalMaxPoolLayer, GroupNormLayer, HardSwishLayer, InstanceNormLayer, ITAMaxLayer, LayerNormGradLayer, \
    LayerNormLayer, LeakyReluLayer, LinearAttentionLayer, MatMulLayer, MaxPoolLayer, MHSALayer, MulLayer, PadLayer, \
    PowLayer, QuantLayer, ReduceLogSumExpLayer, ReduceMeanLayer, ReduceSumLayer, ReluLayer, RequantShiftLayer, \
    ReshapeLayer, ResizeLayer, RMSNormLayer, RQGEMMLayer, RQIntegerDivLayer, RQMatMulLayer, RQSConvLayer, \
    RQSiGELULayer, RQSiHardswishLayer, ScatterLayer, SeluLayer, SGDLayer, SigmoidLayer, SliceLayer, \
    SoftmaxCrossEntropyLossGradLayer, SoftmaxCrossEntropyLossLayer, SoftmaxGradLayer, SoftmaxLayer, SplitLayer, \
    SqrtLayer, SubLayer, SwishLayer, TanhLayer, TransposeLayer, iHardswishLayer, iNoNormLayer, iRMSNormLayer
from deeploy.reference.parsers import AddParser, AveragePool1DParser, AveragePool2DParser, BatchNormParser, \
    CeilParser, CLCAParser, ClipParser, Col2ImParser, ConcatParser, Conv1DParser, Conv2DParser, ConvParser, \
    ConvTranspose1DParser, ConvTranspose2DParser, DebugParser, DequantParser, DivParser, DummyParser, EluParser, \
    ExpParser, FlattenParser, FloorParser, GatherParser, GELUGradParser, GELUParser, GEMMParser, GenericConv1DParser, \
    GenericConv2DParser, GenericDWConv1DParser, GenericDWConv2DParser, GenericGEMMParser, GenericMaxPool2DParser, \
    GlobalAveragePoolParser, GlobalMaxPoolParser, GroupNormParser, HardSigmoidParser, HardSwishParser, \
    InstanceNormParser, IntegerDivParser, ITAMaxParser, ITAPartialMaxParser, LayerNormGradParser, LayerNormParser, \
    LeakyReluParser, LinearAttentionParser, MatMulParser, MaxPool1DParser, MaxPool2DParser, MHSAParser, MulParser, \
    Pad1DParser, Pad2DParser, PowParser, QuantParser, ReduceLogSumExpParser, ReduceMeanParser, ReduceSumParser, \
    ReluParser, RequantShiftParser, ReshapeParser, ResizeParser, RQAddParser, RQGEMMParser, RQIntegerDivParser, \
    RQMatMulParser, RQSConv1DParser, RQSConv2DParser, RQSiGELUParser, RQSiHardswishParser, RQSParserInterface, \
    ScatterParser, SeluParser, SGDParser, SigmoidParser, SliceParser, SoftmaxCrossEntropyLossGradParser, \
    SoftmaxCrossEntropyLossParser, SoftmaxGradParser, SoftmaxParser, SplitParser, SqrtParser, SubParser, SwishParser, \
    TanhParser, TransposeParser, UniformRequantShiftParser, UnsqueezeParser, iHardswishParser, iLayerNormParser, \
    iNoNormParser, iRMSNormParser, iSoftmaxParser
from deeploy.reference.passes.debug import DebugPrintMergePass, DebugPrintPass, EmulateCMSISRequantPass
from deeploy.reference.passes.layout import NCHWtoNHWCConvPass, NCHWtoNHWCMaxPoolPass, NCHWtoNHWCPadPass, \
    NCHWtoNHWCPass, RemoveGlobalOutputReshapePass, ReshapeConstOptPass, ReshapeMergePass, TransposeConstOptPass, \
    TransposeMatmulInputsPass, TransposeMergePass, TransposeNoPermOptPass, TransposeSplitPass, append_transpose, \
    create_reshape, is_depthwise, nchw_to_nhwc_dw_fun, nchw_to_nhwc_fun, prepend_transpose, single_node_pattern, \
    transform_layout_const, transform_layout_permutation
from deeploy.reference.passes.lowering import ExtractPaddingFromConvPass, ExtractPaddingFromPoolPass, \
    MatMulAddMergePass, RemoveEmptyConvBiasPass, RemoveOnlySingletonReduceMeanPass, RequantizedGemmToPwPass, \
    SkipEmptyConcatPass, SplitAddPass
from deeploy.reference.passes.quantization import AddRequantMergePass, DequantPatternPass, GEMMRequantMergePass, \
    IntegerDivRequantMergePass, MergeConstAddAndRequantPass, MergeTrueIntegerDivRequantShiftPass, QuantPatternPass, \
    RQSSplitPass, SkipUnityRequantPass, iGELURequantMergePass, iHardswishRequantMergePass
from deeploy.reference.templates import add_template, allocate_template, batch_normalization_template, \
    closure_template, col2im_template, concat_template, conv_template, conv_transpose_template, debug_print_template, \
    dequant_template, dummy_template, dw_conv_template, float_add_template, float_average_pool_template, \
    float_ceil_template, float_clip_template, float_conv_template, float_div_template, float_dw_conv_template, \
    float_elu_template, float_exp_template, float_floor_template, float_gelu_template, float_gemm_template, \
    float_global_average_pool_template, float_global_max_pool_template, float_group_norm_template, \
    float_hard_sigmoid_template, float_hard_swish_template, float_instance_norm_template, float_layernorm_template, \
    float_leaky_relu_template, float_mat_mul_template, float_max_pool_template, float_mul_template, \
    float_pad_template, float_pow_template, float_reduce_log_sum_exp_template, float_reduce_mean_template, \
    float_reduce_sum_template, float_relu_template, float_selu_template, float_sigmoid_template, \
    float_softmax_template, float_sqrt_template, float_sub_template, float_swish_template, float_tanh_template, \
    float_unary_template, free_template, gather_template, gemm_template, i_gelu_template, i_hardswish_template, \
    i_layernorm_template, i_no_norm_template, i_rms_norm_template, i_softmax_pre_allocated_buff_template, \
    i_softmax_template, integer_div_template, ita_max_template, ita_partial_max_template, mat_mul_template, \
    max_pool_template, mul_template, pad_template, quant_template, reduce_mean_template, reduce_sum_template, \
    requant_shift_template, reshape_template, resize_template, rq_add_template, rq_integer_div_template, \
    rqs_i_gelu_template, rqs_i_hardswish_template, scatter_template, skip_template, slice_template, split_template, \
    sub_template, transpose_template
from deeploy.reference.templates.i_softmax_pre_allocated_buff_template import iSoftmaxPreAllocatedBuffTemplate
from deeploy.reference.templates.pad_template import Pad2DTemplate
from deeploy.reference.templates.reshape_template import ReshapeTemplate
from deeploy.reference.templates.rq_add_template import RQAddTemplate
from deeploy.reference.templates.slice_template import SliceTemplate
from deeploy.reference.tile_constraints.add import AddTileConstraint
from deeploy.reference.tile_constraints.bop import BOPTileConstraint
from deeploy.reference.tile_constraints.concat import ConcatTileConstraint
from deeploy.reference.tile_constraints.i_hardswish import iHardswishTileConstraint
from deeploy.reference.tile_constraints.i_rms_norm import iRMSNormTileConstraint
from deeploy.reference.tile_constraints.mul import MulTileConstraint
from deeploy.reference.tile_constraints.nop import NOPTileConstraint
from deeploy.reference.tile_constraints.rqs_i_gelu import RQSiGELUTileConstraint
from deeploy.reference.tile_constraints.rqs_i_hardswish import RQSiHardswishTileConstraint
from deeploy.reference.tile_constraints.transpose import TransposeTileConstraint
from deeploy.reference.tile_constraints.unary import UnaryTileConstraint
from deeploy.reference.type_checkers import AddChecker, BatchNormChecker, CLCAChecker, ConcatChecker, ConvChecker, \
    DebugPrintChecker, DequantChecker, DivChecker, DummyChecker, FloatConcatChecker, GatherChecker, GELUChecker, \
    GEMMChecker, HardswishChecker, LayerNormChecker, LinearAttentionChecker, MatMulChecker, MaxPoolChecker, \
    MHSAChecker, MulChecker, PadChecker, PassThroughTypeChecker, QuantChecker, ReduceLogSumExpChecker, \
    ReduceMeanChecker, ReduceSumChecker, ReluChecker, RequantShiftChecker, ReshapeChecker, RMSNormChecker, \
    RQAddChecker, RQGEMMChecker, RQHardswishChecker, RQIntegerDivChecker, RQMatMulChecker, SGDChecker, SigmoidChecker, \
    SliceChecker, SoftmaxChecker, SoftmaxCrossEntropyLossChecker, SplitChecker, TransposeChecker, iNoNormChecker

__all__ = [
    "AddChecker",
    "AddLayer",
    "AddParser",
    "AddRequantMergePass",
    "AddTileConstraint",
    "AveragePool1DParser",
    "AveragePool2DParser",
    "AveragePoolLayer",
    "BOPTileConstraint",
    "BatchNormChecker",
    "BatchNormParser",
    "BatchNormalizationLayer",
    "CLCAChecker",
    "CLCALayer",
    "CLCAParser",
    "CeilLayer",
    "CeilParser",
    "ClipLayer",
    "ClipParser",
    "Col2ImLayer",
    "Col2ImParser",
    "ConcatChecker",
    "ConcatLayer",
    "ConcatParser",
    "ConcatTileConstraint",
    "Conv1DParser",
    "Conv2DParser",
    "ConvChecker",
    "ConvLayer",
    "ConvParser",
    "ConvTranspose1DParser",
    "ConvTranspose2DParser",
    "ConvTransposeLayer",
    "DebugParser",
    "DebugPrintChecker",
    "DebugPrintLayer",
    "DebugPrintMergePass",
    "DebugPrintPass",
    "DequantChecker",
    "DequantLayer",
    "DequantParser",
    "DequantPatternPass",
    "DivChecker",
    "DivLayer",
    "DivParser",
    "DummyChecker",
    "DummyParser",
    "EluLayer",
    "EluParser",
    "EmulateCMSISRequantPass",
    "ExpLayer",
    "ExpParser",
    "ExtractPaddingFromConvPass",
    "ExtractPaddingFromPoolPass",
    "FlattenParser",
    "FloatConcatChecker",
    "FloorLayer",
    "FloorParser",
    "GELUChecker",
    "GELUGradLayer",
    "GELUGradParser",
    "GELULayer",
    "GELUParser",
    "GEMMChecker",
    "GEMMLayer",
    "GEMMParser",
    "GEMMRequantMergePass",
    "GatherChecker",
    "GatherLayer",
    "GatherParser",
    "GenericConv1DParser",
    "GenericConv2DParser",
    "GenericDWConv1DParser",
    "GenericDWConv2DParser",
    "GenericGEMMParser",
    "GenericMaxPool2DParser",
    "GlobalAveragePoolLayer",
    "GlobalAveragePoolParser",
    "GlobalMaxPoolLayer",
    "GlobalMaxPoolParser",
    "GroupNormLayer",
    "GroupNormParser",
    "HardSigmoidParser",
    "HardSwishLayer",
    "HardSwishParser",
    "HardswishChecker",
    "ITAMaxLayer",
    "ITAMaxParser",
    "ITAPartialMaxParser",
    "InstanceNormLayer",
    "InstanceNormParser",
    "IntegerDivParser",
    "IntegerDivRequantMergePass",
    "LayerNormChecker",
    "LayerNormGradLayer",
    "LayerNormGradParser",
    "LayerNormLayer",
    "LayerNormParser",
    "LeakyReluLayer",
    "LeakyReluParser",
    "LinearAttentionChecker",
    "LinearAttentionLayer",
    "LinearAttentionParser",
    "MHSAChecker",
    "MHSALayer",
    "MHSAParser",
    "MatMulAddMergePass",
    "MatMulChecker",
    "MatMulLayer",
    "MatMulParser",
    "MaxPool1DParser",
    "MaxPool2DParser",
    "MaxPoolChecker",
    "MaxPoolLayer",
    "MergeConstAddAndRequantPass",
    "MergeTrueIntegerDivRequantShiftPass",
    "MulChecker",
    "MulLayer",
    "MulParser",
    "MulTileConstraint",
    "NCHWtoNHWCConvPass",
    "NCHWtoNHWCMaxPoolPass",
    "NCHWtoNHWCPadPass",
    "NCHWtoNHWCPass",
    "NOPTileConstraint",
    "Pad1DParser",
    "Pad2DParser",
    "Pad2DTemplate",
    "PadChecker",
    "PadLayer",
    "PassThroughTypeChecker",
    "PowLayer",
    "PowParser",
    "QuantChecker",
    "QuantLayer",
    "QuantParser",
    "QuantPatternPass",
    "RMSNormChecker",
    "RMSNormLayer",
    "RQAddChecker",
    "RQAddParser",
    "RQAddTemplate",
    "RQGEMMChecker",
    "RQGEMMLayer",
    "RQGEMMParser",
    "RQHardswishChecker",
    "RQIntegerDivChecker",
    "RQIntegerDivLayer",
    "RQIntegerDivParser",
    "RQMatMulChecker",
    "RQMatMulLayer",
    "RQMatMulParser",
    "RQSConv1DParser",
    "RQSConv2DParser",
    "RQSConvLayer",
    "RQSParserInterface",
    "RQSSplitPass",
    "RQSiGELULayer",
    "RQSiGELUParser",
    "RQSiGELUTileConstraint",
    "RQSiHardswishLayer",
    "RQSiHardswishParser",
    "RQSiHardswishTileConstraint",
    "ReduceLogSumExpChecker",
    "ReduceLogSumExpLayer",
    "ReduceLogSumExpParser",
    "ReduceMeanChecker",
    "ReduceMeanLayer",
    "ReduceMeanParser",
    "ReduceSumChecker",
    "ReduceSumLayer",
    "ReduceSumParser",
    "ReferenceConstantBuffer",
    "ReferenceStructBuffer",
    "ReferenceTransientBuffer",
    "ReferenceVariableBuffer",
    "ReluChecker",
    "ReluLayer",
    "ReluParser",
    "RemoveEmptyConvBiasPass",
    "RemoveGlobalOutputReshapePass",
    "RemoveOnlySingletonReduceMeanPass",
    "RequantShiftChecker",
    "RequantShiftLayer",
    "RequantShiftParser",
    "RequantizedGemmToPwPass",
    "ReshapeChecker",
    "ReshapeConstOptPass",
    "ReshapeLayer",
    "ReshapeMergePass",
    "ReshapeParser",
    "ReshapeTemplate",
    "ResizeLayer",
    "ResizeParser",
    "SGDChecker",
    "SGDLayer",
    "SGDParser",
    "ScatterLayer",
    "ScatterParser",
    "SeluLayer",
    "SeluParser",
    "SigmoidChecker",
    "SigmoidLayer",
    "SigmoidParser",
    "SkipEmptyConcatPass",
    "SkipUnityRequantPass",
    "SliceChecker",
    "SliceLayer",
    "SliceParser",
    "SliceTemplate",
    "SoftmaxChecker",
    "SoftmaxCrossEntropyLossChecker",
    "SoftmaxCrossEntropyLossGradLayer",
    "SoftmaxCrossEntropyLossGradParser",
    "SoftmaxCrossEntropyLossLayer",
    "SoftmaxCrossEntropyLossParser",
    "SoftmaxGradLayer",
    "SoftmaxGradParser",
    "SoftmaxLayer",
    "SoftmaxParser",
    "SplitAddPass",
    "SplitChecker",
    "SplitLayer",
    "SplitParser",
    "SqrtLayer",
    "SqrtParser",
    "SubLayer",
    "SubParser",
    "SwishLayer",
    "SwishParser",
    "TanhLayer",
    "TanhParser",
    "TransposeChecker",
    "TransposeConstOptPass",
    "TransposeLayer",
    "TransposeMatmulInputsPass",
    "TransposeMergePass",
    "TransposeNoPermOptPass",
    "TransposeParser",
    "TransposeSplitPass",
    "TransposeTileConstraint",
    "UnaryTileConstraint",
    "UniformRequantShiftParser",
    "UnsqueezeParser",
    "add_template",
    "allocate_template",
    "append_transpose",
    "batch_normalization_template",
    "closure_template",
    "col2im_template",
    "concat_template",
    "conv_template",
    "conv_transpose_template",
    "create_reshape",
    "debug_print_template",
    "dequant_template",
    "dummy_template",
    "dw_conv_template",
    "float_add_template",
    "float_average_pool_template",
    "float_ceil_template",
    "float_clip_template",
    "float_conv_template",
    "float_div_template",
    "float_dw_conv_template",
    "float_elu_template",
    "float_exp_template",
    "float_floor_template",
    "float_gelu_template",
    "float_gemm_template",
    "float_global_average_pool_template",
    "float_global_max_pool_template",
    "float_group_norm_template",
    "float_hard_sigmoid_template",
    "float_hard_swish_template",
    "float_instance_norm_template",
    "float_layernorm_template",
    "float_leaky_relu_template",
    "float_mat_mul_template",
    "float_max_pool_template",
    "float_mul_template",
    "float_pad_template",
    "float_pow_template",
    "float_reduce_log_sum_exp_template",
    "float_reduce_mean_template",
    "float_reduce_sum_template",
    "float_relu_template",
    "float_selu_template",
    "float_sigmoid_template",
    "float_softmax_template",
    "float_sqrt_template",
    "float_sub_template",
    "float_swish_template",
    "float_tanh_template",
    "float_unary_template",
    "free_template",
    "gather_template",
    "gemm_template",
    "iGELURequantMergePass",
    "iHardswishLayer",
    "iHardswishParser",
    "iHardswishRequantMergePass",
    "iHardswishTileConstraint",
    "iLayerNormParser",
    "iNoNormChecker",
    "iNoNormLayer",
    "iNoNormParser",
    "iRMSNormLayer",
    "iRMSNormParser",
    "iRMSNormTileConstraint",
    "iSoftmaxParser",
    "iSoftmaxPreAllocatedBuffTemplate",
    "i_gelu_template",
    "i_hardswish_template",
    "i_layernorm_template",
    "i_no_norm_template",
    "i_rms_norm_template",
    "i_softmax_pre_allocated_buff_template",
    "i_softmax_template",
    "integer_div_template",
    "is_depthwise",
    "ita_max_template",
    "ita_partial_max_template",
    "mat_mul_template",
    "max_pool_template",
    "mul_template",
    "nchw_to_nhwc_dw_fun",
    "nchw_to_nhwc_fun",
    "pad_template",
    "prepend_transpose",
    "quant_template",
    "reduce_mean_template",
    "reduce_sum_template",
    "requant_shift_template",
    "reshape_template",
    "resize_template",
    "rq_add_template",
    "rq_integer_div_template",
    "rqs_i_gelu_template",
    "rqs_i_hardswish_template",
    "scatter_template",
    "single_node_pattern",
    "skip_template",
    "slice_template",
    "split_template",
    "sub_template",
    "transform_layout_const",
    "transform_layout_permutation",
    "transpose_template",
]
