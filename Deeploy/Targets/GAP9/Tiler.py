# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""
GAP9-specific tiler bindings using ClDma instead of MchanDma.

This module creates GAP9-specific tiling ready bindings that use ClDma
instead of the low-level MCHAN API.
"""

import copy

from Deeploy.Targets.GAP9.Bindings import gap9_add_bindings, gap9_concat_bindings, gap9_float_conv2d_bindings, \
    gap9_float_dw_conv2d_bindings, gap9_float_gelu_binding, gap9_float_gemm_bindings, gap9_gather_bindings, \
    gap9_layernorm_binding, gap9_mat_mul_bindings, gap9_max_pool2d_bindings, gap9_mul_bindings, \
    gap9_reduce_sum_bindings, gap9_relu_binding, gap9_reshape_bindings, gap9_rq_add_bindings, gap9_rqs_bindings, \
    gap9_rqs_conv2d_bindings, gap9_rqs_dw_conv2d_bindings, gap9_rqs_gemm_bindings, gap9_rqs_i_hardswish_bindings, \
    gap9_rqs_matrix_vec_bindings, gap9_rqs_pw_conv2d_bindings, gap9_rqs_stem_conv2d_bindings, \
    gap9_rqs_tall_gemm_bindings, gap9_sgd_bindings, gap9_softmax_bindings, gap9_softmax_cross_entropy_loss_bindings, \
    gap9_softmax_cross_entropy_loss_grad_bindings, gap9_softmax_grad_bindings, gap9_transpose_bindings, \
    gap9_uniform_rqs_bindings, gap9i_hardswish_bindings, gap9i_rms_norm_bindings, gap9i_rqs_gelu_bindings
from Deeploy.Targets.Generic.TileConstraints.AddTileConstraint import AddTileConstraint
from Deeploy.Targets.Generic.TileConstraints.ConcatTileConstraint import ConcatTileConstraint
from Deeploy.Targets.Generic.TileConstraints.iHardswishTileConstraint import iHardswishTileConstraint
from Deeploy.Targets.Generic.TileConstraints.iRMSNormTileConstraint import iRMSNormTileConstraint
from Deeploy.Targets.Generic.TileConstraints.MulTileConstraint import MulTileConstraint
from Deeploy.Targets.Generic.TileConstraints.NOPTileConstraint import NOPTileConstraint
from Deeploy.Targets.Generic.TileConstraints.RQSiGELUTileConstraint import RQSiGELUTileConstraint
from Deeploy.Targets.Generic.TileConstraints.RQSiHardswishTileConstraint import RQSiHardswishTileConstraint
from Deeploy.Targets.Generic.TileConstraints.TransposeTileConstraint import TransposeTileConstraint
from Deeploy.Targets.Generic.TileConstraints.UnaryTileConstraint import UnaryTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.ConvTileConstraint import Conv2DTileConstraint, RQConv2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.DWConvTileConstraint import DWConv2DTileConstraint, \
    RQDWConv2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.GatherTileConstraint import GatherTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.GEMMTileConstraint import FloatGEMMTileConstraint, GEMMTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.iSoftmaxTileConstraint import iSoftmaxTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.LayernormTileConstraint import LayernormTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.MatMulTileConstraint import MatMulTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.MaxPoolTileConstraint import MaxPoolCTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.PWConvTileConstraint import RQPWConv2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.RequantShiftTileConstraint import RequantShiftTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.SGDTileConstraint import SGDTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.SoftmaxCrossEntropyTileConstraint import \
    SoftmaxCrossEntropyGradTileConstraint, SoftmaxCrossEntropyTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.StemConvTileConstraint import RQStemConv2DTileConstraint
from Deeploy.TilingExtension.TilerExtension import tiling_ready_node_bindings
from Deeploy.TilingExtension.UntiledTileConstraint import UntiledTileConstraint

# GAP9-specific tiling ready bindings using ClDma
gap9_rqs_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_conv2d_bindings,
                                                                   tile_constraint = RQConv2DTileConstraint())

gap9_rqs_pw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_pw_conv2d_bindings,
                                                                      tile_constraint = RQPWConv2DTileConstraint())

gap9_rqs_stem_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_stem_conv2d_bindings,
                                                                        tile_constraint = RQStemConv2DTileConstraint())

gap9_rqs_dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_dw_conv2d_bindings,
                                                                      tile_constraint = RQDWConv2DTileConstraint())

gap9_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_float_conv2d_bindings,
                                                               tile_constraint = Conv2DTileConstraint())

gap9_dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_float_dw_conv2d_bindings,
                                                                  tile_constraint = DWConv2DTileConstraint())

gap9_rqs_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_gemm_bindings,
                                                                 tile_constraint = GEMMTileConstraint())

gap9_fp_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_float_gemm_bindings,
                                                                tile_constraint = FloatGEMMTileConstraint())

gap9_rqs_matrix_vec_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_matrix_vec_bindings,
                                                                       tile_constraint = GEMMTileConstraint())

gap9_rqs_tall_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_tall_gemm_bindings,
                                                                      tile_constraint = GEMMTileConstraint())

gap9_mat_mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_mat_mul_bindings,
                                                                tile_constraint = MatMulTileConstraint())

gap9_rq_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rq_add_bindings,
                                                               tile_constraint = AddTileConstraint())

gap9i_hardswish_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9i_hardswish_bindings,
                                                                   tile_constraint = iHardswishTileConstraint())

gap9_rqs_i_hardswish_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_i_hardswish_bindings,
                                                                        tile_constraint = RQSiHardswishTileConstraint())

_gap9_flatten_bindings = copy.deepcopy(gap9_reshape_bindings)

gap9_flatten_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = _gap9_flatten_bindings,
                                                                tile_constraint = NOPTileConstraint())

gap9_max_pool2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_max_pool2d_bindings,
                                                                   tile_constraint = MaxPoolCTileConstraint())

gap9_rqs_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_rqs_bindings,
                                                            tile_constraint = RequantShiftTileConstraint())

gap9_uniform_rqs_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_uniform_rqs_bindings,
                                                                    tile_constraint = UnaryTileConstraint())

gap9_transpose_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_transpose_bindings,
                                                                  tile_constraint = TransposeTileConstraint())

gap9_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_add_bindings,
                                                            tile_constraint = AddTileConstraint())

gap9_softmax_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_softmax_bindings,
                                                                tile_constraint = iSoftmaxTileConstraint())

gap9_concat_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_concat_bindings,
                                                               tile_constraint = ConcatTileConstraint())

gap9i_rms_norm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9i_rms_norm_bindings,
                                                                  tile_constraint = iRMSNormTileConstraint())

gap9i_rqs_gelu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9i_rqs_gelu_bindings,
                                                                  tile_constraint = RQSiGELUTileConstraint())

gap9_mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_mul_bindings,
                                                            tile_constraint = MulTileConstraint())

gap9_relu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [gap9_relu_binding],
                                                             tile_constraint = UnaryTileConstraint())

gap9_layernorm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [gap9_layernorm_binding],
                                                                  tile_constraint = LayernormTileConstraint())

gap9_fp_gelu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [gap9_float_gelu_binding],
                                                                tile_constraint = UnaryTileConstraint())

gap9_gather_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_gather_bindings,
                                                               tile_constraint = GatherTileConstraint())

gap9_softmax_cross_entropy_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = gap9_softmax_cross_entropy_loss_bindings, tile_constraint = SoftmaxCrossEntropyTileConstraint())

gap9_softmax_cross_entropy_grad_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = gap9_softmax_cross_entropy_loss_grad_bindings,
    tile_constraint = SoftmaxCrossEntropyGradTileConstraint())

gap9_softmax_grad_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_softmax_grad_bindings,
                                                                     tile_constraint = UntiledTileConstraint())

gap9_reduce_sum_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_reduce_sum_bindings,
                                                                   tile_constraint = UntiledTileConstraint())

gap9_sgd_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = gap9_sgd_bindings,
                                                            tile_constraint = SGDTileConstraint())
