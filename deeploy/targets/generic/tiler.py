# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.targets.generic.bindings import basic_add_bindings, basic_concat_bindings, basic_reshape_bindings, \
    basic_transpose_bindings
from deeploy.targets.generic.tile_constraints.add_tile_constraint import AddTileConstraint
from deeploy.targets.generic.tile_constraints.concat_tile_constraint import ConcatTileConstraint
from deeploy.targets.generic.tile_constraints.nop_tile_constraint import NOPTileConstraint
from deeploy.targets.generic.tile_constraints.transpose_tile_constraint import TransposeTileConstraint
from deeploy.tiling.tiler_extension import tiling_ready_node_bindings

basic_transpose_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = basic_transpose_bindings,
                                                                   tile_constraint = TransposeTileConstraint())

basic_flatten_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = basic_reshape_bindings,
                                                                 tile_constraint = NOPTileConstraint())

basic_add_tiling_ready_bindings = tiling_ready_node_bindings(node_bindings = basic_add_bindings,
                                                             tile_constraint = AddTileConstraint())

basic_concat_tiling_ready_binding = tiling_ready_node_bindings(node_bindings = basic_concat_bindings,
                                                               tile_constraint = ConcatTileConstraint())
