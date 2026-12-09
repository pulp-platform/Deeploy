# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.reference.tile_constraints.bop import BOPTileConstraint


class MulTileConstraint(BOPTileConstraint):
    data_in1_name = "A"
    data_in2_name = "B"
    data_out_name = "C"
