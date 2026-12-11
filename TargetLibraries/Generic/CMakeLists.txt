# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

add_deeploy_library(deeploygeneric STATIC ${CMAKE_CURRENT_LIST_DIR}/src/utils.c)

target_link_libraries(deeploygeneric PUBLIC deeployruntime)
