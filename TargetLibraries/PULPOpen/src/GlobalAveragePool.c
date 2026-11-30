/*
 * SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "DeeployPULPMath.h"
#include "pmsis.h"

void PULP_GlobalAveragePool_fp32_fp32_HWC(const float32_t *__restrict__ pSrcA,
                                          uint32_t S, uint32_t C,
                                          float32_t *__restrict__ pDstC) {

  int8_t core_id = pi_core_id();
  int8_t log2Core = LOG2(NUM_CORES);

  uint32_t ch_chunk = (C >> log2Core) + ((C & (NUM_CORES - 1)) != 0);
  uint32_t ch_start = MIN(ch_chunk * core_id, C);
  uint32_t ch_stop = MIN(ch_start + ch_chunk, C);

  float32_t scale = 1.0f / (float32_t)S;

  for (uint32_t c = ch_start; c < ch_stop; ++c) {
    const float32_t *pSrc = pSrcA + c;
    float32_t sum = 0.0f;
    for (uint32_t s = 0; s < S; ++s) {
      sum += *pSrc;
      pSrc += C;
    }
    pDstC[c] = sum * scale;
  }
}
