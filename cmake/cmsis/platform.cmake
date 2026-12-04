# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

# Cortex-M (CMSIS-NN on QEMU) build. Included by the top-level
# CMakeLists.txt through DEEPLOY_PLATFORM_CMAKE_DIR.

if(TOOLCHAIN STREQUAL LLVM)
  set(CMAKE_TOOLCHAIN_FILE ${CMAKE_CURRENT_LIST_DIR}/toolchain_llvm.cmake)
else()
  set(CMAKE_TOOLCHAIN_FILE ${CMAKE_CURRENT_LIST_DIR}/toolchain_gcc.cmake)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmsis.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/qemu.cmake)

project(deeploy LANGUAGES C ASM)

message(STATUS "============================= QEMU Configuration ==============================")
message(STATUS "[cMake  ]   CPU                    = " ${CPU})
message(STATUS "[cMake  ]   FABI                   = " ${FABI})
message(STATUS "[cMake  ]   FPU                    = " ${FPU})
message(STATUS "===============================================================================")
message(STATUS "")

# Test application, added by DeeployTest/CMakeLists.txt
set(DEEPLOY_PLATFORM_TEST_DIR ${CMAKE_SOURCE_DIR}/DeeployTest/Platforms/QEMU_ARM)

add_subdirectory(${CMAKE_SOURCE_DIR}/TargetLibraries/Generic)
add_subdirectory(${CMAKE_SOURCE_DIR}/TargetLibraries/CMSIS)
add_subdirectory(${CMAKE_SOURCE_DIR}/DeeployTest)

target_include_directories(deeploycmsis PUBLIC ${CMAKE_SOURCE_DIR}/TargetLibraries/Generic/inc)
target_link_libraries(deeploylib INTERFACE deeploybasic deeploycmsis)
