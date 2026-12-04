# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

memory_island_allocate_template = NodeTemplate(
    "${name} = (${type.type_name}) memory_island_malloc(${type.referenced_type.type_width//8} * ${size});\n")

memory_island_free_template = NodeTemplate("memory_island_free(${name})")
