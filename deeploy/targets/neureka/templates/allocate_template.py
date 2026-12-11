# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

neureka_generic_global_init_template = NodeTemplate("""
% if _memoryLevel == "L1":
static PI_L1 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memoryLevel == "L2" or _memoryLevel is None:
static PI_L2 ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% elif _memoryLevel == "L3":
// ${name} is allocated in L3 \n
static PI_L2 ${type.referenced_type.type_name}* ${name};
% elif _memoryLevel == "WeightMemory_SRAM":
static __attribute__((section(".weightmem_sram"))) ${type.referenced_type.type_name} ${name}[${size}] = {${values}};\n
% endif
""")
