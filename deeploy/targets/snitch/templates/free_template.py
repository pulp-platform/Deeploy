# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

snitch_l2_local_template = NodeTemplate("")
snitch_l2_global_template = NodeTemplate("")
snitch_l1_free_template = NodeTemplate("")
snitch_l1_global_free_template = NodeTemplate("")

snitch_generic_free = NodeTemplate("""
% if _memoryLevel == "L1":
//COMPILER BLOCK - L2 FREE not yet implemented \n
% elif _memoryLevel == "L2" or _memoryLevel is None:
//COMPILER BLOCK - L2 FREE not yet implemented \n
% else:
//COMPILER BLOCK - MEMORYLEVEL ${_memoryLevel} NOT FOUND \n
% endif
""")
