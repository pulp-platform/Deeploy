# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.Targets.Generic.TileConstraints.BOPTileConstraint import BOPTileConstraint


class SGDTileConstraint(BOPTileConstraint):

    data_in1_name = 'weight'
    data_in2_name = 'grad'
    data_out_name = 'weight_updated'
