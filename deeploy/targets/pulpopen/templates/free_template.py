# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NodeTemplate

pulp_l2_local_template = NodeTemplate("pi_l2_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});")
pulp_l2_global_template = NodeTemplate("pi_l2_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});")
pulp_l1_free_template = NodeTemplate(
    "pmsis_l1_malloc_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});\n")
pulp_l1_global_free_template = NodeTemplate("")

pulp_generic_free = NodeTemplate("""
% if _memory_level == "L1":
pmsis_l1_malloc_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});
% elif _memory_level == "L2" or _memory_level is None:
pi_l2_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});
% elif _memory_level == "L3":
cl_ram_free(${name}, sizeof(${type.referenced_type.type_name}) * ${size});
% else:
//COMPILER BLOCK - MEMORYLEVEL ${_memory_level} NOT FOUND \n
% endif
""")
