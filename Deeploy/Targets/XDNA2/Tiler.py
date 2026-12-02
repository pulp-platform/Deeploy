# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""XDNA2 tiling constraints and tiling-ready node bindings for MLIR code generation."""

from Deeploy.Targets.Generic.TileConstraints.AddTileConstraint import AddTileConstraint
from Deeploy.Targets.XDNA2.Bindings import xdna2_add_bindings
from Deeploy.TilingExtension.TilerExtension import tiling_ready_node_bindings

# For Add operator, reuse the generic BOP (Binary Operator) tile constraint
# which handles equal-dimension binary operations
xdna2_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = xdna2_add_bindings,
                                                             tile_constraint = AddTileConstraint())
