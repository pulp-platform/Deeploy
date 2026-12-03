# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

softhier_init_template = NodeTemplate("${type.type_name} ${name} __attribute__((section(\".l1\")));\n")
softhier_allocate_template = NodeTemplate("""
if (core_id ==0) {
    % if _memoryLevel == "L1":
    ${name} = (${type.type_name}) flex_l1_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n
    % else:
    ${name} = (${type.type_name}) flex_hbm_malloc(sizeof(${type.referenced_type.type_name}) * ${size});\n
    % endif
}
""")

softhier_global_init_template = NodeTemplate(
    "static ${type.referenced_type.type_name} ${name}[${size}] __attribute__((section(\".l2\"))) = {${values}};\n")
softhier_global_allocate_template = NodeTemplate("")

softhier_struct_init_template = NodeTemplate("""
static ${type.type_name} ${name} __attribute__((section(\".l1\")));
""")

softhier_struct_allocate_template = NodeTemplate("""
if (core_id == 0) {
    ${name} = (${structDict.type_name}) ${str(structDict)};
}
""")
