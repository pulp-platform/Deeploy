# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from abc import abstractmethod

import numpy as np

from deeploy.deeploy_types import ConstantBuffer, NetworkContext, NodeTemplate, OperatorRepresentation


def _get_num_tiles(full_dim: int, tile_dim: int) -> int:
    return int(np.ceil(full_dim / tile_dim))


def _get_border_tile_size(full_dim: int, tile_dim: int) -> int:
    return full_dim % tile_dim if full_dim % tile_dim > 0 else tile_dim


def io_strides_from_dimensions(width: int, channel: int, bits: int) -> tuple[int, int]:
    """stridesFromDimensions
    Returns strides in bytes.
    """
    width_stride = channel * bits // 8
    height_stride = width * width_stride
    return height_stride, width_stride


def get_norm_quant_conf0(use_relu: bool, layerwise_output_shift: int, scale_bits: int, use_bias: bool,
                         use_shift: bool) -> int:
    conf0 = 0
    conf0 |= 1 << 4  # Use Normalization and quantization
    if scale_bits == 32:
        conf0 |= 2 << 12
    conf0 |= layerwise_output_shift << 16
    if not use_relu:
        conf0 |= 1 << 23
    if use_shift:
        conf0 |= 1 << 24
    if use_bias:
        conf0 |= 1 << 25
    return conf0


def get_input_addr_offset(width_in: int, width_in_stride: int, padding_top: int, padding_left: int) -> int:
    return (padding_top * width_in + padding_left) * width_in_stride


class NeurekaConvTemplate(NodeTemplate):

    def __init__(self, template_str: str):
        super().__init__(template_str)

    @classmethod
    @abstractmethod
    def get_counters(cls, channel_in: int, height_out: int, width_out: int, channel_out: int, padding_bottom: int,
                     padding_right: int,
                     op_repr: OperatorRepresentation) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        pass

    @classmethod
    @abstractmethod
    def get_weight_strides(cls, channel_in: int) -> tuple[int, int, int]:
        pass

    @classmethod
    @abstractmethod
    def get_conf0(cls, output_bits: int, weight_bits: int, input_signed: bool, use_wmem: bool) -> int:
        pass

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        data_in: ConstantBuffer = ctxt.lookup(op_repr['data_in'])
        data_out: ConstantBuffer = ctxt.lookup(op_repr['data_out'])
        weight: ConstantBuffer = ctxt.lookup(op_repr['weight'])

        op_repr['input_signed'] = data_in._type.referenced_type.type_min < 0
        op_repr['use_relu'] = data_out._type.referenced_type.type_min >= 0

        op_repr['input_bits'] = data_in._type.referenced_type.type_width
        op_repr['output_bits'] = data_out._type.referenced_type.type_width
        op_repr['weight_bits'] = weight._type.referenced_type.type_width

        op_repr["input_typeWidth_bytes"] = int(np.ceil(data_in._type.referenced_type.type_width / 8))
        op_repr["output_typeWidth_bytes"] = int(np.ceil(data_out._type.referenced_type.type_width / 8))

        op_repr["weight_addr_offset"] = 0

        op_repr["use_wmem"] = hasattr(weight, "_memoryLevel") and weight._memoryLevel == "WeightMemory_SRAM"

        dim_im_in_x_stride, dim_im_in_y_stride = io_strides_from_dimensions(op_repr["dim_im_in_y"], op_repr["ch_im_in"],
                                                                            op_repr["input_bits"])
        op_repr["dim_im_in_y_stride"] = dim_im_in_y_stride
        op_repr["dim_im_in_x_stride"] = dim_im_in_x_stride

        dim_im_out_x_stride, dim_im_out_y_stride = io_strides_from_dimensions(op_repr["dim_im_out_y"],
                                                                              op_repr["ch_im_out"],
                                                                              op_repr["output_bits"])
        op_repr["dim_im_out_y_stride"] = dim_im_out_y_stride
        op_repr["dim_im_out_x_stride"] = dim_im_out_x_stride

        op_repr["input_addr_offset"] = get_input_addr_offset(op_repr["dim_im_in_y"], op_repr["dim_im_in_y_stride"],
                                                             op_repr["padding_y_top"], op_repr["padding_x_left"])

        n_ko, n_ki, n_ho, n_wo, b_ko, b_ki, b_ho, b_wo, b_hi, b_wi = self.get_counters(
            op_repr["ch_im_in"], op_repr["dim_im_out_x"], op_repr["dim_im_out_y"], op_repr["ch_im_out"],
            op_repr["padding_y_bottom"], op_repr["padding_x_right"], op_repr)

        op_repr["nKo"] = n_ko
        op_repr["nKi"] = n_ki
        op_repr["nHo"] = n_ho
        op_repr["nWo"] = n_wo
        op_repr["bKo"] = b_ko
        op_repr["bKi"] = b_ki
        op_repr["bHo"] = b_ho
        op_repr["bWo"] = b_wo
        op_repr["bHi"] = b_hi
        op_repr["bWi"] = b_wi

        weight_stride_d0, weight_stride_d1, weight_stride_d2 = self.get_weight_strides(op_repr["ch_im_in"])

        op_repr["weightStrideD0"] = weight_stride_d0
        op_repr["weightStrideD1"] = weight_stride_d1
        op_repr["weightStrideD2"] = weight_stride_d2

        op_repr["conf0"] = self.get_conf0(op_repr["output_bits"], op_repr["weight_bits"], op_repr["input_signed"],
                                          op_repr["use_wmem"])

        op_repr["wmem_addr_offset"] = 0x10400000 if op_repr["use_wmem"] else 0

        # If requantized
        if op_repr["mul"] != "NULL":
            mul_buff = ctxt.lookup(op_repr["mul"])
            mul_bits = mul_buff._type.referenced_type.type_width
            op_repr["conf0"] |= get_norm_quant_conf0(op_repr["use_relu"], op_repr["log2D"], mul_bits, "add" in op_repr,
                                                     False)
        return ctxt, op_repr, []


class Neureka2DPWConvTemplate(NeurekaConvTemplate):

    def __init__(self, template_str: str):
        super().__init__(template_str)

    @classmethod
    def get_counters(cls, channel_in: int, height_out: int, width_out: int, channel_out: int, padding_bottom: int,
                     padding_right: int,
                     op_repr: OperatorRepresentation) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        n_channel_out_subtiles = _get_num_tiles(channel_out, 32)
        n_channel_in_subtiles = _get_num_tiles(channel_in, 32)
        n_height_out_subtiles = _get_num_tiles(height_out, 6)
        n_width_out_subtiles = _get_num_tiles(width_out, 6)

        channel_out_border = _get_border_tile_size(channel_out, 32)
        channel_in_border = _get_border_tile_size(channel_in, 32)
        height_out_border = _get_border_tile_size(height_out, 6)
        width_out_border = _get_border_tile_size(width_out, 6)
        height_in_border = height_out_border - padding_bottom
        width_in_border = width_out_border - padding_right

        return (n_channel_out_subtiles, n_channel_in_subtiles, n_height_out_subtiles, n_width_out_subtiles,
                channel_out_border, channel_in_border, height_out_border, width_out_border, height_in_border,
                width_in_border)

    @classmethod
    def get_weight_strides(cls, channel_in: int) -> tuple[int, int, int]:
        n_channel_in = _get_num_tiles(channel_in, 32)
        _neureka_weight_bandwidth_bytes = 32
        return _neureka_weight_bandwidth_bytes, _neureka_weight_bandwidth_bytes * n_channel_in, 0

    @classmethod
    def get_conf0(cls, output_bits: int, weight_bits: int, input_signed: bool, use_wmem: bool) -> int:
        conf0 = 0
        conf0 |= weight_bits - 1
        conf0 |= 2 << 5  # PW MODE
        if use_wmem:
            conf0 |= 1 << 9
        conf0 |= 1 << 15  # Layerwise weight offset mode
        if output_bits == 32:
            conf0 |= 2 << 21
        if input_signed:
            conf0 |= 1 << 26
        return conf0


class Neureka2DDWConvTemplate(NeurekaConvTemplate):

    def __init__(self, template_str: str):
        super().__init__(template_str)

    @classmethod
    def get_counters(cls, channel_in: int, height_out: int, width_out: int, channel_out: int, padding_bottom: int,
                     padding_right: int,
                     op_repr: OperatorRepresentation) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        _ = op_repr  # operatorRepresentation not accessed for now because it's just for pointwise kernels

        n_channel_out_subtiles = _get_num_tiles(channel_out, 28)
        n_channel_in_subtiles = n_channel_out_subtiles
        n_height_out_subtiles = _get_num_tiles(height_out, 6)
        n_width_out_subtiles = _get_num_tiles(width_out, 6)

        channel_out_border = _get_border_tile_size(channel_out, 28)
        channel_in_border = channel_out_border
        height_out_border = _get_border_tile_size(height_out, 6)
        width_out_border = _get_border_tile_size(width_out, 6)
        height_in_border = height_out_border + 2 - padding_bottom
        width_in_border = width_out_border + 2 - padding_right

        return (n_channel_out_subtiles, n_channel_in_subtiles, n_height_out_subtiles, n_width_out_subtiles,
                channel_out_border, channel_in_border, height_out_border, width_out_border, height_in_border,
                width_in_border)

    @classmethod
    def get_weight_strides(cls, channel_in: int) -> tuple[int, int, int]:
        _neureka_weight_bandwidth_bytes = 32
        return _neureka_weight_bandwidth_bytes, 0, 0

    @classmethod
    def get_conf0(cls, output_bits: int, weight_bits: int, input_signed: bool, use_wmem: bool) -> int:
        conf0 = 0
        conf0 |= weight_bits - 1
        conf0 |= 1 << 5  # DW MODE
        if use_wmem:
            conf0 |= 1 << 9
        conf0 |= 1 << 15  # Layerwise weight offset mode
        if output_bits == 32:
            conf0 |= 2 << 21
        if input_signed:
            conf0 |= 1 << 26
        return conf0


class Neureka2DDenseConvTemplate(NeurekaConvTemplate):

    def __init__(self, template_str: str):
        super().__init__(template_str)

    @classmethod
    def get_counters(cls, channel_in: int, height_out: int, width_out: int, channel_out: int, padding_bottom: int,
                     padding_right: int,
                     op_repr: OperatorRepresentation) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        _ = op_repr  # operatorRepresentation not accessed for now because it's just for pointwise kernels

        n_channel_out_subtiles = _get_num_tiles(channel_out, 32)
        n_channel_in_subtiles = _get_num_tiles(channel_in, 28)
        n_height_out_subtiles = _get_num_tiles(height_out, 6)
        n_width_out_subtiles = _get_num_tiles(width_out, 6)

        channel_out_border = _get_border_tile_size(channel_out, 32)
        channel_in_border = _get_border_tile_size(channel_in, 28)
        height_out_border = _get_border_tile_size(height_out, 6)
        width_out_border = _get_border_tile_size(width_out, 6)
        height_in_border = height_out_border + 2 - padding_bottom
        width_in_border = width_out_border + 2 - padding_right

        return (n_channel_out_subtiles, n_channel_in_subtiles, n_height_out_subtiles, n_width_out_subtiles,
                channel_out_border, channel_in_border, height_out_border, width_out_border, height_in_border,
                width_in_border)

    @classmethod
    def get_weight_strides(cls, channel_in: int) -> tuple[int, int, int]:
        n_channel_in = _get_num_tiles(channel_in, 28)
        _neureka_weight_bandwidth_bytes = 32
        return _neureka_weight_bandwidth_bytes, _neureka_weight_bandwidth_bytes * 8 * n_channel_in, 0

    @classmethod
    def get_conf0(cls, output_bits: int, weight_bits: int, input_signed: bool, use_wmem: bool) -> int:
        conf0 = 0
        conf0 |= weight_bits - 1
        if use_wmem:
            conf0 |= 1 << 9
        conf0 |= 1 << 15  # Layerwise weight offset mode
        if output_bits == 32:
            conf0 |= 2 << 21
        if input_signed:
            conf0 |= 1 << 26
        return conf0


neureka_task_init_template_str = """
// N-EUREKA Task Init
neureka_task_t task = {
    .data = (neureka_task_data_t) {
        .weights_addr = (uint32_t)${weight} - ${wmem_addr_offset} + ${weight_addr_offset},
        .infeat_addr = (uint32_t)${data_in} - ${input_addr_offset},
        .outfeat_addr = (uint32_t)${data_out},
        .scale_addr = (uint32_t)${mul},
        .scale_shift_addr = (uint32_t)${shift},
        .scale_bias_addr = (uint32_t)${add},
        .cfg = (neureka_cfg_t) {
            .input_stride = (neureka_stride_t) {
                .d0 = ${dim_im_in_y_stride},
                .d1 = ${dim_im_in_x_stride},
                .d2 = 0
            },
            .output_stride = (neureka_stride_t) {
                .d0 = NEUREKA_OUTPUT_BANDWIDTH_BYTES,
                .d1 = ${dim_im_out_y_stride},
                .d2 = ${dim_im_out_x_stride}
            },
            task.data.cfg.weights_stride = (neureka_stride_t) {
                .d0 = ${weightStrideD0},
                .d1 = ${weightStrideD1},
                .d2 = ${weightStrideD2}
            },
            .subtile = (neureka_subtile_t) {
                .number = {
                    .KoKi = nnx_concat_half(${nKo}, ${nKi}),
                    .HoWo = nnx_concat_half(${nHo}, ${nWo})
                },
                .remainder = {
                    .KoKi = nnx_concat_half(${bKo}, ${bKi}),
                    .HoWo = nnx_concat_half(${bHo}, ${bWo}),
                    .HiWi = nnx_concat_half(${bHi}, ${bWi})
                }
            },
            .padding = (${padding_y_top} << 28) + (${padding_x_right} << 24) + (${padding_y_bottom} << 20) + (${padding_x_left} << 16),
            .weight_offset_factor = ${weight_offset},
            .filter_mask = 0,
            .conf0 = ${conf0},
        }
    }
};
"""

neureka_task_execution_template_str = """
// N-EUREKA Task Execution
neureka_nnx_dispatch_wait(neureka_siracusa_get_dev());
neureka_nnx_dispatch(neureka_siracusa_get_dev(), &task);
neureka_nnx_resolve_wait(neureka_siracusa_get_dev(), &task);
"""

neureka_rqnt_pw_conv2d_template = Neureka2DPWConvTemplate(neureka_task_init_template_str +
                                                          neureka_task_execution_template_str)
neureka_pw_conv2d_template = Neureka2DPWConvTemplate(neureka_task_init_template_str +
                                                     neureka_task_execution_template_str)

neureka_rqnt_dw_conv2d_template = Neureka2DDWConvTemplate(neureka_task_init_template_str +
                                                          neureka_task_execution_template_str)
neureka_dw_conv2d_template = Neureka2DDWConvTemplate(neureka_task_init_template_str +
                                                     neureka_task_execution_template_str)

neureka_rqnt_dense_conv2d_template = Neureka2DDenseConvTemplate(neureka_task_init_template_str +
                                                                neureka_task_execution_template_str)
neureka_dense_conv2d_template = Neureka2DDenseConvTemplate(neureka_task_init_template_str +
                                                           neureka_task_execution_template_str)
