# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""
GAP9-specific tiler bindings using ClDma instead of MchanDma.

This module creates GAP9-specific tiling ready bindings that use ClDma
instead of the low-level MCHAN API.
"""

import copy

from deeploy.targets.gap9.bindings import gap9_add_bindings, gap9_concat_bindings, gap9_float_conv2d_bindings, \
    gap9_float_dw_conv2d_bindings, gap9_float_gelu_binding, gap9_float_gemm_bindings, gap9_gather_bindings, \
    gap9_layernorm_binding, gap9_mat_mul_bindings, gap9_max_pool2d_bindings, gap9_mul_bindings, \
    gap9_reduce_sum_bindings, gap9_relu_binding, gap9_reshape_bindings, gap9_rq_add_bindings, gap9_rqs_bindings, \
    gap9_rqs_conv2d_bindings, gap9_rqs_dw_conv2d_bindings, gap9_rqs_gemm_bindings, gap9_rqs_i_hardswish_bindings, \
    gap9_rqs_matrix_vec_bindings, gap9_rqs_pw_conv2d_bindings, gap9_rqs_stem_conv2d_bindings, \
    gap9_rqs_tall_gemm_bindings, gap9_sgd_bindings, gap9_softmax_bindings, gap9_softmax_cross_entropy_loss_bindings, \
    gap9_softmax_cross_entropy_loss_grad_bindings, gap9_softmax_grad_bindings, gap9_transpose_bindings, \
    gap9_uniform_rqs_bindings, gap9i_hardswish_bindings, gap9i_rms_norm_bindings, gap9i_rqs_gelu_bindings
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
from deeploy.targets.pulpopen.tile_constraints.conv_tile_constraint import Conv2DTileConstraint, RQConv2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.dw_conv_tile_constraint import DWConv2DTileConstraint, \
    RQDWConv2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.gather_tile_constraint import GatherTileConstraint
from deeploy.targets.pulpopen.tile_constraints.gemm_tile_constraint import FloatGEMMTileConstraint, GEMMTileConstraint
from deeploy.targets.pulpopen.tile_constraints.i_softmax_tile_constraint import iSoftmaxTileConstraint
from deeploy.targets.pulpopen.tile_constraints.layernorm_tile_constraint import LayernormTileConstraint
from deeploy.targets.pulpopen.tile_constraints.mat_mul_tile_constraint import MatMulTileConstraint
from deeploy.targets.pulpopen.tile_constraints.max_pool_tile_constraint import MaxPoolCTileConstraint
from deeploy.targets.pulpopen.tile_constraints.pw_conv_tile_constraint import RQPWConv2DTileConstraint
from deeploy.targets.pulpopen.tile_constraints.requant_shift_tile_constraint import RequantShiftTileConstraint
from deeploy.targets.pulpopen.tile_constraints.sgd_tile_constraint import SGDTileConstraint
from deeploy.targets.pulpopen.tile_constraints.softmax_cross_entropy_tile_constraint import \
    SoftmaxCrossEntropyGradTileConstraint, SoftmaxCrossEntropyTileConstraint
from deeploy.targets.pulpopen.tile_constraints.stem_conv_tile_constraint import RQStemConv2DTileConstraint
from deeploy.tiling.tiler_extension import tiling_ready_node_bindings
from deeploy.tiling.untiled_tile_constraint import UntiledTileConstraint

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
