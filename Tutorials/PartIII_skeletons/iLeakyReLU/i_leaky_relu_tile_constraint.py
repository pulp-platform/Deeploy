# ----------------------------------------------------------------------
# File: i_leaky_relu_tile_constraint.py  (SoCDAML Part III - Step 5+6a skeleton)
#
# Drop this file into:
#   deeploy/targets/pulpopen/tile_constraints/i_leaky_relu_tile_constraint.py
#
# UnaryTileConstraint already implements the geometry and serializer
# you need for an elementwise op. You only have to subclass it. In
# Step 6a you'll add a performance constraint on top.
# ----------------------------------------------------------------------
# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from typing import Dict

from deeploy.deeploy_types import NetworkContext
from deeploy.targets.generic.tile_constraints.unary_tile_constraint import UnaryTileConstraint
from deeploy.tiling.tiler_model import TilerModel


class iLeakyReLUTileConstraint(UnaryTileConstraint):

    @staticmethod
    def add_geometrical_constraint(tiler_model: TilerModel, parse_dict: Dict, ctxt: NetworkContext) -> TilerModel:
        tiler_model = UnaryTileConstraint.add_geometrical_constraint(tiler_model, parse_dict, ctxt)

        # TODO(student, Step 6a): add a performance constraint so the
        # innermost tile dim is a multiple of 16. Helpful API:
        #     tiler_model.add_tile_size_divisible_constraint(parse_dict, name,
        #                                                    tensor_dim_var, modulo)
        # See: deeploy/targets/pulpopen/tile_constraints/gemm_tile_constraint.py
        # for a usage example.

        return tiler_model
