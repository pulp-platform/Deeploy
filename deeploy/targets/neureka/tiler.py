# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from deeploy.targets.neureka.bindings import neureka_dense_conv2d_bindings, neureka_dw_conv2d_bindings, \
    neureka_pw_conv2d_bindings, neureka_rqs_dense_conv2d_bindings, neureka_rqs_dw_conv2d_bindings, \
    neureka_rqs_pw_conv2d_bindings
from deeploy.targets.neureka.tile_constraints.neureka_dense_constraint import NeurekaDenseConv2DTileConstraint, \
    NeurekaRQSDenseConv2DTileConstraint
from deeploy.targets.neureka.tile_constraints.neureka_depthwise_constraint import NeurekaDWConv2DTileConstraint, \
    NeurekaRQSDWConv2DTileConstraint
from deeploy.targets.neureka.tile_constraints.neureka_pointwise_constraint import NeurekaPWConv2DTileConstraint, \
    NeurekaRQSPWConv2DTileConstraint
from deeploy.tiling.tiler_extension import tiling_ready_node_bindings

neureka_rqs_pw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = neureka_rqs_pw_conv2d_bindings, tile_constraint = NeurekaRQSPWConv2DTileConstraint())
neureka_pw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = neureka_pw_conv2d_bindings,
                                                                     tile_constraint = NeurekaPWConv2DTileConstraint())

neureka_rqs_dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = neureka_rqs_dw_conv2d_bindings, tile_constraint = NeurekaRQSDWConv2DTileConstraint())
neureka_dw_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = neureka_dw_conv2d_bindings,
                                                                     tile_constraint = NeurekaDWConv2DTileConstraint())

neureka_rqs_dense_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = neureka_rqs_dense_conv2d_bindings, tile_constraint = NeurekaRQSDenseConv2DTileConstraint())
neureka_dense_conv2d_tiling_ready_bindings = tiling_ready_node_bindings(
    node_bindings = neureka_dense_conv2d_bindings, tile_constraint = NeurekaDenseConv2DTileConstraint())
