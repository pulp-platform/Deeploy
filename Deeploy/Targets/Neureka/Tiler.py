# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0


from Deeploy.Targets.Neureka.Bindings import neureka_dense_conv2d_bindings, neureka_dw_conv2d_bindings, \
    neureka_pw_conv2d_bindings, neureka_rqs_dense_conv2d_bindings, neureka_rqs_dw_conv2d_bindings, \
    neureka_rqs_pw_conv2d_bindings
from Deeploy.Targets.Neureka.TileConstraints.NeurekaDenseConstraint import NeurekaDenseConv2DTileConstraint, \
    NeurekaRQSDenseConv2DTileConstraint
from Deeploy.Targets.Neureka.TileConstraints.NeurekaDepthwiseConstraint import NeurekaDWConv2DTileConstraint, \
    NeurekaRQSDWConv2DTileConstraint
from Deeploy.Targets.Neureka.TileConstraints.NeurekaPointwiseConstraint import NeurekaPWConv2DTileConstraint, \
    NeurekaRQSPWConv2DTileConstraint
from Deeploy.TilingExtension.TilerExtension import tiling_ready_node_bindings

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
