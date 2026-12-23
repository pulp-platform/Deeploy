# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NodeTemplate

neureka_generic_global_init_template = NodeTemplate("""
% if _memory_level == "L1":
static PI_L1 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memory_level == "L2" or _memory_level is None:
static PI_L2 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memory_level == "L3":
// ${name} is allocated in L3 \n
static PI_L2 ${type.referenced_type.type_name}* ${name};
% elif _memory_level == "WeightMemory_SRAM":
static __attribute__((section(".weightmem_sram"))) ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% endif
""")
