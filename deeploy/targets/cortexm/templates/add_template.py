# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate

add_int8_template = NodeTemplate("\
arm_add_q7(${data_in_1}, ${data_in_2}, ${data_out}, ${size});\
")
add_int16_template = NodeTemplate("\
arm_add_q15(${data_in_1}, ${data_in_2}, ${data_out}, ${size});\
")
add_int32_template = NodeTemplate("\
arm_add_q31(${data_in_1}, ${data_in_2}, ${data_out}, ${size});\
")
