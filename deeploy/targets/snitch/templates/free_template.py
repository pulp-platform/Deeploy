# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NodeTemplate

snitch_l2_local_template = NodeTemplate("")
snitch_l2_global_template = NodeTemplate("")
snitch_l1_free_template = NodeTemplate("")
snitch_l1_global_free_template = NodeTemplate("")

snitch_generic_free = NodeTemplate("""
% if _memory_level == "L1":
//COMPILER BLOCK - L2 FREE not yet implemented \n
% elif _memory_level == "L2" or _memory_level is None:
//COMPILER BLOCK - L2 FREE not yet implemented \n
% else:
//COMPILER BLOCK - MEMORYLEVEL ${_memory_level} NOT FOUND \n
% endif
""")
