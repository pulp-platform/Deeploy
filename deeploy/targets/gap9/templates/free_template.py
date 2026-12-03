# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

gap9_l2_local_template = NodeTemplate("pi_l2_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});")
gap9_l2_global_template = NodeTemplate("pi_l2_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});")
gap9_l1_free_template = NodeTemplate("pi_l1_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});\n")
gap9_l1_global_free_template = NodeTemplate("")

gap9_generic_free = NodeTemplate("""
% if _memoryLevel == "L1":
pi_l1_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});
% elif _memoryLevel == "L2" or _memoryLevel is None:
pi_l2_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});
% elif _memoryLevel == "L3":
cl_ram_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});
% else:
//COMPILER BLOCK - MEMORYLEVEL ${_memoryLevel} NOT FOUND \n
% endif
""")
