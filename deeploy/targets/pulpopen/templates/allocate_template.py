# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

pulp_l2_init_template = NodeTemplate("${type.type_name} ${name};\n")

pulp_l1_init_template = NodeTemplate("${type.type_name} ${name};\n")
#pulpL2AllocateTemplate = NodeTemplate("${name} = (${type.typeName}) pi_l2_malloc(${type.referencedType.typeWidth//8} * ${size});\n")
pulp_l2_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) pi_l2_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n")

pulp_l1_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) pmsis_l1_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n")

pulp_l2_global_init_template = NodeTemplate(
    "static PI_L2 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n")

pulp_l1_global_init_template = NodeTemplate(
    "static PI_L1 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n")

#pulpL2GlobalInitTemplate = NodeTemplate("static const ${type} ${name}[${size}];\n")
pulp_l2_global_allocate_template = NodeTemplate("")

pulp_l1_global_allocate_template = NodeTemplate("")

pulp_l2_struct_init_template = NodeTemplate("""static PI_L2 ${type.type_name} ${name};
""")
#static const ${type}* ${name} = &${name}_UL;

pulp_l2_struct_allocate_template = NodeTemplate(""" % for key, value in structDict.items():
    ${name}.${key} = ${value};
% endfor """)

pulp_generic_struct_init_template = NodeTemplate("""
% if _memoryLevel == "L1":
static PI_L1 ${type.type_name} ${name};\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
static PI_L2 ${type.type_name} ${name};\n
% elif _memoryLevel == "L3":
// ${name} is allocated in L3 \n
% endif
""")

pulp_generic_global_init_template = NodeTemplate("""
% if _memoryLevel == "L1":
static PI_L1 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
static PI_L2 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memoryLevel == "L3":
// ${name} is allocated in L3 \n
static PI_L2 ${type.referenced_type.type_name}* ${name};
% endif
""")

pulp_generic_allocate = NodeTemplate("""
% if _memoryLevel == "L1":
${name} = (${type.type_name}) pmsis_l1_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n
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
