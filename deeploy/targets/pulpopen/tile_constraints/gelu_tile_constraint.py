# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.targets.generic.tile_constraints.bop_tile_constraint import BOPTileConstraint


class GeluGradTileConstraint(BOPTileConstraint):

    data_in1_name = 'grad_in'
    data_in2_name = 'data_in'
    data_out_name = 'grad_out'