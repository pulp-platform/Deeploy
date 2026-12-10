# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import Struct, VoidType, pointer_class
from Deeploy.CommonExtensions.DataTypes import int32_t


class cmsis_nn_context(Struct):
    type_name = "cmsis_nn_context"
    struct_type_dict = {"buf": pointer_class(VoidType), "size": int32_t}


class cmsis_nn_tile(Struct):
    type_name = "cmsis_nn_tile"
    struct_type_dict = {"w": int32_t, "h": int32_t}


class cmsis_nn_activation(Struct):
    type_name = "cmsis_nn_activation"
    struct_type_dict = {"min": int32_t, "max": int32_t}


class cmsis_nn_dims(Struct):
    type_name = "cmsis_nn_dims"
    struct_type_dict = {"n": int32_t, "h": int32_t, "w": int32_t, "c": int32_t}


class cmsis_nn_per_channel_quant_params(Struct):
    type_name = "cmsis_nn_per_channel_quant_params"
    struct_type_dict = {"multiplier": pointer_class(int32_t), "shift": pointer_class(int32_t)}


class cmsis_nn_per_tensor_quant_params(Struct):
    type_name = "cmsis_nn_per_tensor_quant_params"
    struct_type_dict = {"multiplier": int32_t, "shift": int32_t}


class cmsis_nn_conv_params(Struct):
    type_name = "cmsis_nn_conv_params"
    struct_type_dict = {
        "input_offset": int32_t,
        "output_offset": int32_t,
        "stride": cmsis_nn_tile,
        "padding": cmsis_nn_tile,
        "dilation": cmsis_nn_tile,
        "activation": cmsis_nn_activation
    }


class cmsis_nn_fc_params(Struct):
    type_name = "cmsis_nn_fc_params"
    struct_type_dict = {
        "input_offset": int32_t,
        "filter_offset": int32_t,
        "output_offset": int32_t,
        "activation": cmsis_nn_activation
    }


class cmsis_nn_pool_params(Struct):
    type_name = "cmsis_nn_pool_params"
    struct_type_dict = {"stride": cmsis_nn_tile, "padding": cmsis_nn_tile, "activation": cmsis_nn_activation}


class cmsis_nn_dw_conv_params(Struct):
    type_name = "cmsis_nn_dw_conv_params"
    struct_type_dict = {
        "input_offset": int32_t,
        "output_offset": int32_t,
        "ch_mult": int32_t,
        "stride": cmsis_nn_tile,
        "padding": cmsis_nn_tile,
        "dilation": cmsis_nn_tile,
        "activation": cmsis_nn_activation
    }
