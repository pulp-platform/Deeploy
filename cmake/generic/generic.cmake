# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

if(APPLE)
  add_link_options(
    -Wl,-dead_strip
  )
else()
  add_link_options(
    -Wl,--gc-sections
  )
endif()
