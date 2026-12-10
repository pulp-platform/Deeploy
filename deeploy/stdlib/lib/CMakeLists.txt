# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

add_library(deeployruntime INTERFACE)
target_include_directories(deeployruntime INTERFACE ${CMAKE_CURRENT_LIST_DIR}/inc)

file(GLOB_RECURSE SOURCES
    "src/**"
)

add_deeploy_library(deeploystdlib STATIC ${SOURCES})

target_include_directories(deeploystdlib
    PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/inc
)

target_link_libraries(deeploystdlib PUBLIC deeployruntime)
