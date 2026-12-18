# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

include_directories(${GENERATED_SOURCE})

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(network OBJECT ${GENERATED_SOURCE}/Network.c)
target_link_libraries(network PUBLIC deeploylib)

add_subdirectory(${TEST_APP_DIR} app)
