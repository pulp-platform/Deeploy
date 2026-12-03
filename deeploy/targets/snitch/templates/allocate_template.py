# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

snitch_l2_init_template = NodeTemplate("${type.type_name} ${name};\n")

snitch_l1_init_template = NodeTemplate("${type.type_name} ${name};\n")

snitch_l2_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) snrt_l3alloc(sizeof(${type.referenced_type.type_name}) * ${size});\n")

snitch_l1_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) snrt_l1alloc(sizeof(${type.referenced_type.type_name}) * ${size});\n")

snitch_l2_global_init_template = NodeTemplate(
    "static ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n")

snitch_l1_global_init_template = NodeTemplate(
    "static ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n")

snitch_l2_global_allocate_template = NodeTemplate("")

snitch_l1_global_allocate_template = NodeTemplate("")

snitch_l2_struct_init_template = NodeTemplate("""static ${type.type_name} ${name};
""")

snitch_l2_struct_allocate_template = NodeTemplate(""" % for key, value in structDict.items():
    ${name}.${key} = ${value};
% endfor """)

snitch_generic_struct_init_template = NodeTemplate("""
% if _memoryLevel == "L1":
static ${type.type_name} ${name};\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
static ${type.type_name} ${name};\n
% endif
""")

snitch_generic_global_init_template = NodeTemplate("""
% if _memoryLevel == "L1":
static ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
static ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% endif
""")

snitch_generic_guarded_allocate = NodeTemplate("""
% if _memoryLevel == "L1":
if (snrt_is_dm_core()) { ${name} = (${type.type_name}) snrt_l1alloc(sizeof(${type.referenced_type.type_name}) * ${size}); }
snrt_cluster_hw_barrier();\n
% else:
if (snrt_is_dm_core()) { ${name} = (${type.type_name}) snrt_l3alloc(sizeof(${type.referenced_type.type_name}) * ${size}); }
snrt_cluster_hw_barrier();\n
% endif
""")
