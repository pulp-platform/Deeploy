# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.data_types import Struct, VoidType, pointer_class, uint16_t


class SnitchDMACopy(Struct):
    type_name = "DMA_copy"
    struct_type_dict = {
        "dst": pointer_class(VoidType),
        "src": pointer_class(VoidType),
        "size": uint16_t,
        "dst_stride": uint16_t,
        "src_stride": uint16_t,
        "repeat": uint16_t,
        "tid": uint16_t
    }
