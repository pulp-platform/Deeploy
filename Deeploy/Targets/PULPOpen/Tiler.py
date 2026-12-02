# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy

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
from Deeploy.Targets.PULPOpen.Bindings import pulp_add_bindings, pulp_batch_norm_bindings, pulp_concat_bindings, \
    pulp_float_conv2d_bindings, pulp_float_conv_transpose2d_bindings, pulp_float_dw_conv2d_bindings, \
    pulp_float_gelu_binding, pulp_float_gelu_grad_binding, pulp_float_gemm_bindings, pulp_gather_bindings, \
    pulp_i_hardswish_bindings, pulp_i_rms_norm_bindings, pulp_i_rqs_gelu_bindings, pulp_layernorm_binding, \
    pulp_layernorm_grad_binding, pulp_mat_mul_bindings, pulp_max_pool1d_bindings, pulp_max_pool2d_bindings, \
    pulp_mul_bindings, pulp_pad1d_bindings, pulp_pad2d_bindings, pulp_reduce_log_sum_exp_bindings, \
    pulp_reduce_mean_bindings, pulp_reduce_sum_bindings, pulp_relu_binding, pulp_reshape_bindings, \
    pulp_rq_add_bindings, pulp_rqs_bindings, pulp_rqs_conv1d_bindings, pulp_rqs_conv2d_bindings, \
    pulp_rqs_dw_conv2d_bindings, pulp_rqs_gemm_bindings, pulp_rqs_i_hardswish_bindings, pulp_rqs_matrix_vec_bindings, \
    pulp_rqs_pw_conv2d_bindings, pulp_rqs_stem_conv2d_bindings, pulp_rqs_tall_gemm_bindings, pulp_sgd_bindings, \
    pulp_slice_bindings, pulp_softmax_bindings, pulp_softmax_cross_entropy_loss_bindings, \
    pulp_softmax_cross_entropy_loss_grad_bindings, pulp_softmax_grad_bindings, pulp_transpose_bindings, \
    pulp_uniform_rqs_bindings
from Deeploy.Targets.PULPOpen.TileConstraints.ConvTileConstraint import Conv2DTileConstraint, RQConv1DTileConstraint, \
    RQConv2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.ConvTransposeTileConstraint import ConvTranspose2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.DWConvTileConstraint import DWConv2DTileConstraint, \
    RQDWConv2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.GatherTileConstraint import GatherTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.GeluTileConstraint import GeluGradTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.GEMMTileConstraint import FloatGEMMTileConstraint, GEMMTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.iSoftmaxTileConstraint import SoftmaxGradTileConstraint, \
    iSoftmaxTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.LayernormTileConstraint import LayernormGradTileConstraint, \
    LayernormTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.MatMulTileConstraint import MatMulTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.MaxPoolTileConstraint import MaxPoolCTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.PadTileConstraint import Pad2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.PWConvTileConstraint import RQPWConv2DTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.ReduceMeanConstraint import ReduceMeanTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.ReduceSumTileConstraint import ReduceSumTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.RequantShiftTileConstraint import RequantShiftTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.SGDTileConstraint import SGDTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.SliceConstraint import SliceTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.SoftmaxCrossEntropyTileConstraint import \
    SoftmaxCrossEntropyGradTileConstraint, SoftmaxCrossEntropyTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.StemConvTileConstraint import RQStemConv2DTileConstraint
from Deeploy.TilingExtension.TilerExtension import tiling_ready_node_bindings
from Deeploy.TilingExtension.UntiledTileConstraint import UntiledTileConstraint

pulp_rqs_conv1d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_conv1d_bindings,
                                                                   tile_constraint = RQConv1DTileConstraint())

pulp_rqs_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_conv2d_bindings,
                                                                   tile_constraint = RQConv2DTileConstraint())

pulp_rqs_pw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_pw_conv2d_bindings,
                                                                      tile_constraint = RQPWConv2DTileConstraint())

pulp_rqs_stem_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_stem_conv2d_bindings,
                                                                        tile_constraint = RQStemConv2DTileConstraint())

pulp_rqs_dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_dw_conv2d_bindings,
                                                                      tile_constraint = RQDWConv2DTileConstraint())

pulp_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_float_conv2d_bindings,
                                                               tile_constraint = Conv2DTileConstraint())

pulp_conv_transpose2d_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = pulp_float_conv_transpose2d_bindings, tile_constraint = ConvTranspose2DTileConstraint())

pulp_dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_float_dw_conv2d_bindings,
                                                                  tile_constraint = DWConv2DTileConstraint())

pulp_rqs_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_gemm_bindings,
                                                                 tile_constraint = GEMMTileConstraint())

pulp_fp_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_float_gemm_bindings,
                                                                tile_constraint = FloatGEMMTileConstraint())

pulp_rqs_matrix_vec_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_matrix_vec_bindings,
                                                                       tile_constraint = GEMMTileConstraint())

pulp_rqs_tall_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_tall_gemm_bindings,
                                                                      tile_constraint = GEMMTileConstraint())

pulp_mat_mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_mat_mul_bindings,
                                                                tile_constraint = MatMulTileConstraint())

pulp_rq_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rq_add_bindings,
                                                               tile_constraint = AddTileConstraint())

pulp_i_hardswish_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_i_hardswish_bindings,
                                                                    tile_constraint = iHardswishTileConstraint())

pulp_rqs_i_hardswish_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_i_hardswish_bindings,
                                                                        tile_constraint = RQSiHardswishTileConstraint())

_basic_flatten_bindings = copy.deepcopy(pulp_reshape_bindings)

pulp_flatten_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = _basic_flatten_bindings,
                                                                tile_constraint = NOPTileConstraint())

pulp_max_pool1d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_max_pool1d_bindings,
                                                                   tile_constraint = MaxPoolCTileConstraint())

pulp_max_pool2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_max_pool2d_bindings,
                                                                   tile_constraint = MaxPoolCTileConstraint())

pulp_rqs_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_rqs_bindings,
                                                            tile_constraint = RequantShiftTileConstraint())

pulp_uniform_rqs_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_uniform_rqs_bindings,
                                                                    tile_constraint = UnaryTileConstraint())

pulp_transpose_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_transpose_bindings,
                                                                  tile_constraint = TransposeTileConstraint())

pulp_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_add_bindings,
                                                            tile_constraint = AddTileConstraint())

pulp_softmax_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_softmax_bindings,
                                                                tile_constraint = iSoftmaxTileConstraint())

pulp_concat_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_concat_bindings,
                                                               tile_constraint = ConcatTileConstraint())

pulp_i_rms_norm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_i_rms_norm_bindings,
                                                                   tile_constraint = iRMSNormTileConstraint())

pulp_i_rqs_gelu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_i_rqs_gelu_bindings,
                                                                   tile_constraint = RQSiGELUTileConstraint())

pulp_mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_mul_bindings,
                                                            tile_constraint = MulTileConstraint())

pulp_relu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [pulp_relu_binding],
                                                             tile_constraint = UnaryTileConstraint())

pulp_layernorm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [pulp_layernorm_binding],
                                                                  tile_constraint = LayernormTileConstraint())

pulp_layernorm_grad_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [pulp_layernorm_grad_binding],
                                                                       tile_constraint = LayernormGradTileConstraint())

pulp_fp_gelu_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [pulp_float_gelu_binding],
                                                                tile_constraint = UnaryTileConstraint())

pulp_fp_gelu_grad_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = [pulp_float_gelu_grad_binding],
                                                                     tile_constraint = GeluGradTileConstraint())

pulp_gather_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_gather_bindings,
                                                               tile_constraint = GatherTileConstraint())

pulp_softmax_cross_entropy_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = pulp_softmax_cross_entropy_loss_bindings, tile_constraint = SoftmaxCrossEntropyTileConstraint())

pulp_softmax_cross_entropy_grad_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = pulp_softmax_cross_entropy_loss_grad_bindings,
    tile_constraint = SoftmaxCrossEntropyGradTileConstraint())

pulp_softmax_grad_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_softmax_grad_bindings,
                                                                     tile_constraint = SoftmaxGradTileConstraint())

pulp_reduce_sum_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_reduce_sum_bindings,
                                                                   tile_constraint = ReduceSumTileConstraint())

pulp_reduce_log_sum_exp_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = pulp_reduce_log_sum_exp_bindings, tile_constraint = UntiledTileConstraint())

pulp_sgd_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_sgd_bindings,
                                                            tile_constraint = SGDTileConstraint())

pulp_slice_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_slice_bindings,
                                                              tile_constraint = SliceTileConstraint())

pulp_reduce_mean_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_reduce_mean_bindings,
                                                                    tile_constraint = ReduceMeanTileConstraint())

pulp_batch_norm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_batch_norm_bindings,
                                                                   tile_constraint = UntiledTileConstraint())

pulp_pad1d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_pad1d_bindings,
                                                              tile_constraint = UntiledTileConstraint())

pulp_pad2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = pulp_pad2d_bindings,
                                                              tile_constraint = Pad2DTileConstraint())
