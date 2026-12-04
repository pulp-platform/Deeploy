# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

mempool_init_template = NodeTemplate("${type.type_name} ${name} __attribute__((section(\".l1\")));\n")
mempool_allocate_template = NodeTemplate("""
if (core_id ==0) {
    ## #if DEEPLOY_TRACE_MALLOC
    ## deeploy_log("[Deeploy] Alloc ${name} (${type.referenced_type.type_name} * ${size})\\r\\n");
    ## alloc_dump(get_alloc_l1());
    ## #endif

    ${name} = (${type.type_name}) deeploy_malloc(sizeof(${type.referenced_type.type_name}) * ${size});

    ## #if DEEPLOY_TRACE_MALLOC
    ## deeploy_log("  -> @ %p\\r\\n", ${name});
    ## alloc_dump(get_alloc_l1());
    ## #endif
}
""")

mempool_global_init_template = NodeTemplate(
    "static ${type.referenced_type.type_name} ${name}[${size}] __attribute__((section(\".l2\"))) = {${values}};\n")
mempool_global_allocate_template = NodeTemplate("")

mempool_struct_init_template = NodeTemplate("""
static ${type.type_name} ${name} __attribute__((section(\".l1\")));
""")
#static const ${type}* ${name} = &${name}_UL;

mempool_struct_allocate_template = NodeTemplate("""
if (core_id == 0) {
    ${name} = (${structDict.type_name}) ${str(structDict)};
}
""")
