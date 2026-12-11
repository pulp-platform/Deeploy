# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.targets.generic.tile_constraints.add_tile_constraint import AddTileConstraint
from deeploy.targets.generic.tile_constraints.concat_tile_constraint import ConcatTileConstraint
from deeploy.targets.generic.tile_constraints.i_hardswish_tile_constraint import iHardswishTileConstraint
from deeploy.targets.generic.tile_constraints.i_rms_norm_tile_constraint import iRMSNormTileConstraint
from deeploy.targets.generic.tile_constraints.mul_tile_constraint import MulTileConstraint
from deeploy.targets.generic.tile_constraints.nop_tile_constraint import NOPTileConstraint
from deeploy.targets.generic.tile_constraints.transpose_tile_constraint import TransposeTileConstraint
from deeploy.targets.pulpopen.tile_constraints.gather_tile_constraint import GatherTileConstraint
from deeploy.targets.pulpopen.tile_constraints.mat_mul_tile_constraint import MatMulTileConstraint
from deeploy.targets.snitch.bindings import snitch_add_bindings, snitch_concat_bindings, snitch_div_bindings, \
    snitch_gather_bindings, snitch_gemm_bindings, snitch_hard_swish_bindings, snitch_i_no_norm_bindings, \
    snitch_i_softmax_bindings, snitch_mat_mul_bindings, snitch_mul_bindings, snitch_reshape_bindings, \
    snitch_rms_norm_bindings, snitch_rq_add_bindings, snitch_rq_gemm_bindings, snitch_transpose_bindings
from deeploy.targets.snitch.tile_constraints import iNoNormTileConstraint, iSoftmaxTileConstraint
from deeploy.targets.snitch.tile_constraints.gemm_tile_constraint import GemmTileConstraint
from deeploy.targets.snitch.tile_constraints.rq_gemm_tile_constraint import RqGemmTileConstraint
from deeploy.tiling.tiler_extension import tiling_ready_node_bindings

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
