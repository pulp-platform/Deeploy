# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

reference_init_template = NodeTemplate("${type.type_name} ${name};\n")
reference_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) deeploy_malloc(${type.referenced_type.type_width//8} * ${size});\n")

reference_global_init_template = NodeTemplate(
    "static ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n")

reference_global_allocate_template = NodeTemplate("")

reference_struct_init_template = NodeTemplate("""
static ${type.type_name} ${name};
""")
#static const ${type}* ${name} = &${name}_UL;

reference_struct_allocate_template = NodeTemplate("""
    ${name} = (${structDict.type_name}) ${str(structDict)};
""")
