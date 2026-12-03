# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

gap9_l2_init_template = NodeTemplate("${type.type_name} ${name};\n")

gap9_l1_init_template = NodeTemplate("${type.type_name} ${name};\n")

gap9_l2_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) pi_l2_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n")

gap9_l1_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) pi_l1_malloc((void *) 0, sizeof(${type.referenced_type.type_name}) * ${size});\n")

gap9_l2_global_init_template = NodeTemplate(
    "static PI_L2 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n")

gap9_l1_global_init_template = NodeTemplate(
    "static PI_L1 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n")

gap9_l2_global_allocate_template = NodeTemplate("")

gap9_l1_global_allocate_template = NodeTemplate("")

gap9_l2_struct_init_template = NodeTemplate("""static PI_L2 ${type.type_name} ${name};
""")

gap9_l2_struct_allocate_template = NodeTemplate(""" % for key, value in structDict.items():
    ${name}.${key} = ${value};
% endfor """)

gap9_generic_struct_init_template = NodeTemplate("""
% if _memoryLevel == "L1":
static PI_L1 ${type.type_name} ${name};\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
static PI_L2 ${type.type_name} ${name};\n
% elif _memoryLevel == "L3":
// ${name} is allocated in L3 \n
% endif
""")

gap9_generic_global_init_template = NodeTemplate("""
% if _memoryLevel == "L1":
static PI_L1 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
static PI_L2 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memoryLevel == "L3":
// ${name} is allocated in L3 \n
static PI_L2 ${type.referenced_type.type_name}* ${name};
% endif
""")

gap9_generic_allocate = NodeTemplate("""
% if _memoryLevel == "L1":
${name} = (${type.type_name}) pi_l1_malloc((void *) 0, sizeof(${type.referenced_type.type_name}) * ${size});\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
${name} = (${type.type_name}) pi_l2_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n
% elif _memoryLevel == "L3":
${name} = (${type.type_name}) cl_ram_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n
% else:
//COMPILER BLOCK - MEMORYLEVEL ${_memoryLevel} NOT FOUND \n
${name} = (${type.type_name}) pi_l2_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n
// ${name} with size ${size} allocated in L2!
% endif
""")
