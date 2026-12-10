# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.Targets.Generic.TileConstraints.AddTileConstraint import AddTileConstraint
from Deeploy.Targets.Generic.TileConstraints.ConcatTileConstraint import ConcatTileConstraint
from Deeploy.Targets.Generic.TileConstraints.iHardswishTileConstraint import iHardswishTileConstraint
from Deeploy.Targets.Generic.TileConstraints.iRMSNormTileConstraint import iRMSNormTileConstraint
from Deeploy.Targets.Generic.TileConstraints.MulTileConstraint import MulTileConstraint
from Deeploy.Targets.Generic.TileConstraints.NOPTileConstraint import NOPTileConstraint
from Deeploy.Targets.Generic.TileConstraints.TransposeTileConstraint import TransposeTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.GatherTileConstraint import GatherTileConstraint
from Deeploy.Targets.PULPOpen.TileConstraints.MatMulTileConstraint import MatMulTileConstraint
from Deeploy.Targets.Snitch.Bindings import snitch_add_bindings, snitch_concat_bindings, snitch_div_bindings, \
    snitch_gather_bindings, snitch_gemm_bindings, snitch_hard_swish_bindings, snitch_i_no_norm_bindings, \
    snitch_i_softmax_bindings, snitch_mat_mul_bindings, snitch_mul_bindings, snitch_reshape_bindings, \
    snitch_rms_norm_bindings, snitch_rq_add_bindings, snitch_rq_gemm_bindings, snitch_transpose_bindings
from Deeploy.Targets.Snitch.TileConstraints import iNoNormTileConstraint, iSoftmaxTileConstraint
from Deeploy.Targets.Snitch.TileConstraints.GemmTileConstraint import GemmTileConstraint
from Deeploy.Targets.Snitch.TileConstraints.RqGemmTileConstraint import RqGemmTileConstraint
from Deeploy.TilingExtension.TilerExtension import tiling_ready_node_bindings

snitch_i_softmax_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_i_softmax_bindings,
                                                                    tile_constraint = iSoftmaxTileConstraint())
snitch_i_no_norm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_i_no_norm_bindings,
                                                                    tile_constraint = iNoNormTileConstraint())
snitch_rq_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_rq_add_bindings,
                                                                 tile_constraint = AddTileConstraint())
snitch_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_gemm_bindings,
                                                               tile_constraint = GemmTileConstraint())
snitch_rq_gemm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_rq_gemm_bindings,
                                                                  tile_constraint = RqGemmTileConstraint())

snitch_add_tile_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_add_bindings,
                                                            tile_constraint = AddTileConstraint())

snitch_rms_norm_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_rms_norm_bindings,
                                                                   tile_constraint = iRMSNormTileConstraint())

snitch_hard_swish_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_hard_swish_bindings,
                                                                     tile_constraint = iHardswishTileConstraint())

snitch_div_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_div_bindings,
                                                              tile_constraint = MulTileConstraint())

snitch_mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_mul_bindings,
                                                              tile_constraint = MulTileConstraint())

snitch_mat_mul_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_mat_mul_bindings,
                                                                  tile_constraint = MatMulTileConstraint())

snitch_concat_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_concat_bindings,
                                                                 tile_constraint = ConcatTileConstraint())

snitch_transpose_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_transpose_bindings,
                                                                    tile_constraint = TransposeTileConstraint())

snitch_reshape_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_reshape_bindings,
                                                                  tile_constraint = NOPTileConstraint())

snitch_gather_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = snitch_gather_bindings,
                                                                 tile_constraint = GatherTileConstraint())
