# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy

from deeploy.targets.generic.tile_constraints.add_tile_constraint import AddTileConstraint
from deeploy.targets.generic.tile_constraints.concat_tile_constraint import ConcatTileConstraint
from deeploy.targets.generic.tile_constraints.i_hardswish_tile_constraint import iHardswishTileConstraint
from deeploy.targets.generic.tile_constraints.i_rms_norm_tile_constraint import iRMSNormTileConstraint
from deeploy.targets.generic.tile_constraints.mul_tile_constraint import MulTileConstraint
from deeploy.targets.generic.tile_constraints.nop_tile_constraint import NOPTileConstraint
from deeploy.targets.generic.tile_constraints.rqs_i_gelu_tile_constraint import RQSiGELUTileConstraint
from deeploy.targets.generic.tile_constraints.rqs_i_hardswish_tile_constraint import RQSiHardswishTileConstraint
from deeploy.targets.generic.tile_constraints.transpose_tile_constraint import TransposeTileConstraint
from deeploy.targets.generic.tile_constraints.unary_tile_constraint import UnaryTileConstraint
from deeploy.targets.pulpopen.bindings import pulp_add_bindings, pulp_batch_norm_bindings, pulp_concat_bindings, \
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
from deeploy.targets.pulpopen.tile_constraints.conv_tile_constraint import Conv2DTileConstraint, \
    RQConv1DTileConstraint, RQConv2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.conv_transpose_tile_constraint import ConvTranspose2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.dw_conv_tile_constraint import DWConv2DTileConstraint, \
    RQDWConv2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.gather_tile_constraint import GatherTileConstraint
from deeploy.targets.pulpopen.tile_constraints.gelu_tile_constraint import GeluGradTileConstraint
from deeploy.targets.pulpopen.tile_constraints.gemm_tile_constraint import FloatGEMMTileConstraint, GEMMTileConstraint
from deeploy.targets.pulpopen.tile_constraints.i_softmax_tile_constraint import SoftmaxGradTileConstraint, \
    iSoftmaxTileConstraint
from deeploy.targets.pulpopen.tile_constraints.layernorm_tile_constraint import LayernormGradTileConstraint, \
    LayernormTileConstraint
from deeploy.targets.pulpopen.tile_constraints.mat_mul_tile_constraint import MatMulTileConstraint
from deeploy.targets.pulpopen.tile_constraints.max_pool_tile_constraint import MaxPoolCTileConstraint
from deeploy.targets.pulpopen.tile_constraints.pad_tile_constraint import Pad2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.pw_conv_tile_constraint import RQPWConv2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.reduce_mean_constraint import ReduceMeanTileConstraint
from deeploy.targets.pulpopen.tile_constraints.reduce_sum_tile_constraint import ReduceSumTileConstraint
from deeploy.targets.pulpopen.tile_constraints.requant_shift_tile_constraint import RequantShiftTileConstraint
from deeploy.targets.pulpopen.tile_constraints.sgd_tile_constraint import SGDTileConstraint
from deeploy.targets.pulpopen.tile_constraints.slice_constraint import SliceTileConstraint
from deeploy.targets.pulpopen.tile_constraints.softmax_cross_entropy_tile_constraint import \
    SoftmaxCrossEntropyGradTileConstraint, SoftmaxCrossEntropyTileConstraint
from deeploy.targets.pulpopen.tile_constraints.stem_conv_tile_constraint import RQStemConv2DTileConstraint
from deeploy.tiling.tiler_extension import tiling_ready_node_bindings
from deeploy.tiling.untiled_tile_constraint import UntiledTileConstraint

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
