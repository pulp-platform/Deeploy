/*
 * SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __DEEPLOY_CHIMERA_MATH_HEADER_
#define __DEEPLOY_CHIMERA_MATH_HEADER_

#include "deeploy/runtime.h"

// Memory island allocator, defined in chimera-sdk generic_runtime/src/alloc.c
// (the SDK provides no header for it).
void *memory_island_malloc(size_t size);
void memory_island_free(void *ptr);

#endif //__DEEPLOY_CHIMERA_MATH_HEADER_
