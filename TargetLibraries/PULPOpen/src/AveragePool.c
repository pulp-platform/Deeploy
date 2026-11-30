/*
 * SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "DeeployPULPMath.h"
#include "pmsis.h"

void PULP_AveragePool2d_fp32_fp32_HWC(
    const float32_t *__restrict__ pSrcA, uint32_t H, uint32_t W, uint32_t C,
    uint32_t P, uint32_t Q, uint32_t SP, uint32_t SQ,
    float32_t *__restrict__ pDstC, uint32_t H_out, uint32_t W_out,
    uint32_t pad_top, uint32_t pad_bottom, uint32_t pad_left,
    uint32_t pad_right, uint32_t count_include_pad) {

  int8_t core_id = pi_core_id();
  int8_t log2Core = LOG2(NUM_CORES);

  uint32_t ch_chunk = (C >> log2Core) + ((C & (NUM_CORES - 1)) != 0);
  uint32_t ch_start = MIN(ch_chunk * core_id, C);
  uint32_t ch_stop = MIN(ch_start + ch_chunk, C);
  if (ch_start == ch_stop) {
    return;
  }

  int32_t window = (int32_t)(P * Q);
  float32_t inv_window = 1.0f / (float32_t)window;

  for (uint32_t h_out = 0; h_out < H_out; ++h_out) {
    int32_t h_start = (int32_t)(h_out * SP) - (int32_t)pad_top;
    int32_t h_end = MIN(h_start + (int32_t)P, (int32_t)(H + pad_bottom));
    int32_t h_pool = h_end - h_start;
    h_start = MAX(h_start, 0);
    h_end = MIN(h_end, (int32_t)H);

    for (uint32_t w_out = 0; w_out < W_out; ++w_out) {
      int32_t w_start = (int32_t)(w_out * SQ) - (int32_t)pad_left;
      int32_t w_end = MIN(w_start + (int32_t)Q, (int32_t)(W + pad_right));
      int32_t w_pool = w_end - w_start;
      w_start = MAX(w_start, 0);
      w_end = MIN(w_end, (int32_t)W);

      int32_t count = count_include_pad
                          ? h_pool * w_pool
                          : MAX(h_end - h_start, 0) * MAX(w_end - w_start, 0);
      float32_t scale = inv_window;
      if (count != window) {
        scale = (count > 0) ? 1.0f / (float32_t)count : 0.0f;
      }

      float32_t *pDst = pDstC + (h_out * W_out + w_out) * C;
      for (uint32_t c = ch_start; c < ch_stop; ++c) {
        float32_t sum = 0.0f;
        for (int32_t h = h_start; h < h_end; ++h) {
          const float32_t *pSrc =
              pSrcA + ((uint32_t)h * W + (uint32_t)w_start) * C + c;
          for (int32_t w = w_start; w < w_end; ++w) {
            sum += *pSrc;
            pSrc += C;
          }
        }
        pDst[c] = sum * scale;
      }
    }
  }
}
