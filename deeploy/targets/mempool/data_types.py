# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from deeploy.abstract_data_types import Struct, pointer_class
from deeploy.common.data_types import int32_t, uint8_t


class ita_quant_t(Struct):
    type_name = "ita_quant_t"
    struct_type_dict = {
        'eps_mult': pointer_class(uint8_t),
        'right_shift': pointer_class(uint8_t),
        'add': pointer_class(int32_t)
    }


@dataclass
class MemPoolStructDataTypes():
    ita_quant_t = ita_quant_t
