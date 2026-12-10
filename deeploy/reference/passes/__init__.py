# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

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

__all__ = [
    "AddRequantMergePass",
    "DebugPrintMergePass",
    "DebugPrintPass",
    "DequantPatternPass",
    "EmulateCMSISRequantPass",
    "ExtractPaddingFromConvPass",
    "ExtractPaddingFromPoolPass",
    "GEMMRequantMergePass",
    "IntegerDivRequantMergePass",
    "MatMulAddMergePass",
    "MergeConstAddAndRequantPass",
    "MergeTrueIntegerDivRequantShiftPass",
    "NCHWtoNHWCConvPass",
    "NCHWtoNHWCMaxPoolPass",
    "NCHWtoNHWCPadPass",
    "NCHWtoNHWCPass",
    "QuantPatternPass",
    "RQSSplitPass",
    "RemoveEmptyConvBiasPass",
    "RemoveGlobalOutputReshapePass",
    "RemoveOnlySingletonReduceMeanPass",
    "RequantizedGemmToPwPass",
    "ReshapeConstOptPass",
    "ReshapeMergePass",
    "SkipEmptyConcatPass",
    "SkipUnityRequantPass",
    "SplitAddPass",
    "TransposeConstOptPass",
    "TransposeMatmulInputsPass",
    "TransposeMergePass",
    "TransposeNoPermOptPass",
    "TransposeSplitPass",
    "append_transpose",
    "create_reshape",
    "iGELURequantMergePass",
    "iHardswishRequantMergePass",
    "is_depthwise",
    "nchw_to_nhwc_dw_fun",
    "nchw_to_nhwc_fun",
    "prepend_transpose",
    "single_node_pattern",
    "transform_layout_const",
    "transform_layout_permutation",
]
