# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

file(GLOB_RECURSE SOURCES
  "src/**"
)

add_deeploy_library(deeploycmsis STATIC ${SOURCES})

target_include_directories(deeploycmsis
  PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}/inc
)

# SCHEREMO: CMSIS-NN
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/CMSIS-NN ${CMAKE_BINARY_DIR}/cortexm/cmsis-nn)
target_compile_options(cmsis-nn
  PRIVATE
  -DARM_MATH_DSP
  -DARM_MATH_LOOPUNROLL
  -Ofast
  # SCHEREMO: Waive CMSIS-NN warnings
  -Wno-sign-conversion
  -Wno-conversion
)

target_link_libraries(deeploycmsis INTERFACE cmsis-nn)
