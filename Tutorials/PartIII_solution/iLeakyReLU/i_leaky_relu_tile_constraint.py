# ----------------------------------------------------------------------
# File: i_leaky_relu_tile_constraint.py
#
# SoCDAML Part III - TA reference solution.
# Tiling + performance constraint for the iLeakyReLU op.
#
# Drop this file into:
#   deeploy/targets/pulpopen/tile_constraints/i_leaky_relu_tile_constraint.py
# ----------------------------------------------------------------------
# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Dict

from deeploy.deeploy_types import NetworkContext
from deeploy.targets.generic.tile_constraints.unary_tile_constraint import UnaryTileConstraint
from deeploy.tiling.tiler_model import TilerModel


class iLeakyReLUTileConstraint(UnaryTileConstraint):
    """
    Geometry is inherited from UnaryTileConstraint (input shape == output
    shape per axis; one shared cube per output tile). On top of that we
    add the Step 6a performance constraint: the innermost (last) tile
    dim must be a multiple of 16 so the 4-byte SIMD kernel can vectorize
    the per-core chunk without a tail iteration.
    """

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: Dict, ctxt: NetworkContext) -> TilerModel:
        tiler_model = UnaryTileConstraint.add_geometrical_constraint(tiler_model, parse_dict, ctxt)

        input_buffer_name = parse_dict['data_in']
        input_shape = ctxt.lookup(input_buffer_name).shape
        last_dim = len(input_shape) - 1
        last_dim_var = tiler_model.get_tensor_dim_var(tensor_name = input_buffer_name, dim_idx = last_dim)

        # Force the tiled inner dimension to be a multiple of 16.
        #
        # NOTE: this must be add_tile_size_divisible_constraint, not
        # add_min_tile_size_constraint. The latter only forces the *leftover*
        # tile to be at least `modulo` elements
        # Both read parse_dict[var_name] as the original axis size, so
        # inject it here.
        if input_shape[last_dim] >= 16:
            dim_key = f'dim_{last_dim}'
            parse_dict[dim_key] = int(input_shape[last_dim])
            tiler_model.add_tile_size_divisible_constraint(parse_dict, dim_key, last_dim_var, 16)

        return tiler_model
