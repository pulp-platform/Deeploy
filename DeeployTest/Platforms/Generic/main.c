/*
 * SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "DeeployNetwork.h"
#include "DeeployNetwork_test_vectors.h"

#define FLOAT_TOLERANCE 1e-4f

static int32_t compare_bytes(uint32_t i) {
  int32_t errors = 0;
  int32_t diff;
  int32_t expected, actual;

  for (uint32_t j = 0; j < DeeployNetwork_outputs_bytes[i]; j++) {
    expected = ((const char *)DeeployNetwork_test_outputs[i])[j];
    actual = ((char *)DeeployNetwork_outputs[i])[j];
    diff = expected - actual;

    if (diff) {
      errors += 1;
      printf("Expected: %4" PRId32 "  ", expected);
      printf("Actual: %4" PRId32 "  ", actual);
      printf("Diff: %4" PRId32 " at Index %12" PRIu32 " in Output %" PRIu32
             "\r\n",
             diff, j, i);
    }
  }

  return errors;
}

static int32_t compare_floats(uint32_t i) {
  int32_t errors = 0;
  float diff;
  float expected, actual;

  for (uint32_t j = 0; j < DeeployNetwork_outputs_bytes[i] / sizeof(float);
       j++) {
    expected = ((const float *)DeeployNetwork_test_outputs[i])[j];
    actual = ((float *)DeeployNetwork_outputs[i])[j];
    diff = expected - actual;

    if (expected != actual && (isnan(diff) || fabsf(diff) > FLOAT_TOLERANCE)) {
      errors += 1;
      printf("Expected: %10.6f  ", (double)expected);
      printf("Actual: %10.6f  ", (double)actual);
      printf("Diff: %10.6f at Index %12" PRIu32 " in Output %" PRIu32 "\r\n",
             (double)diff, j, i);
    }
  }

  return errors;
}

static int32_t compare_outputs(void) {
  int32_t tot_err = 0;
  uint32_t tot = 0;

  for (uint32_t i = 0; i < DeeployNetwork_num_outputs; i++) {
    if (DeeployNetwork_test_outputs_is_float[i]) {
      tot += DeeployNetwork_outputs_bytes[i] / sizeof(float);
      tot_err += compare_floats(i);
    } else {
      tot += DeeployNetwork_outputs_bytes[i];
      tot_err += compare_bytes(i);
    }
  }
  printf("Errors: %" PRId32 " out of %" PRIu32 " \r\n", tot_err, tot);

  return tot_err;
}

int main(void) {
  DeeployNetwork_init();

  for (uint32_t i = 0; i < DeeployNetwork_num_inputs; i++) {
    memcpy(DeeployNetwork_inputs[i], DeeployNetwork_test_inputs[i],
           DeeployNetwork_inputs_bytes[i]);
  }

  DeeployNetwork_run();

  return compare_outputs();
}
