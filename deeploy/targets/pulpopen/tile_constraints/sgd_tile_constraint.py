# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.targets.generic.tile_constraints.bop_tile_constraint import BOPTileConstraint


class SGDTileConstraint(BOPTileConstraint):

    data_in1_name = 'weight'
    data_in2_name = 'grad'
    data_out_name = 'weight_updated'
