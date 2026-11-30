/*
 * SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __DEEPLOY_MATH_GLOBALAVERAGEPOOL_KERNEL_HEADER_
#define __DEEPLOY_MATH_GLOBALAVERAGEPOOL_KERNEL_HEADER_

#include "DeeployPULPMath.h"

void PULP_GlobalAveragePool_fp32_fp32_HWC(const float32_t *__restrict__ pSrcA,
                                          uint32_t S, uint32_t C,
                                          float32_t *__restrict__ pDstC);

#endif // __DEEPLOY_MATH_GLOBALAVERAGEPOOL_KERNEL_HEADER_
