# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.targets.cortexm.data_types import cmsis_nn_activation, cmsis_nn_context, cmsis_nn_conv_params, \
    cmsis_nn_dims, cmsis_nn_fc_params, cmsis_nn_per_channel_quant_params, cmsis_nn_per_tensor_quant_params


def bind_conv_params(ctxt, name, rep_name, batch, op_repr):

    name_list = []

    # Hoist the structs to the global ctxt

    # First the context
    # https://review.trustedfirmware.org/plugins/gitiles/mirror/ARM-software/CMSIS_5/+/refs/heads/bias_for_conv/CMSIS/NN/Source/ConvolutionFunctions/arm_convolve_s8.c
    buffer_size = 2 * op_repr['ch_im_in'] * op_repr['dim_kernel_x'] * op_repr['dim_kernel_y'] * 2

    ctxt_dict = {
        'buf': op_repr['ctxtBuffer'],  #f'{name}_ctxt_buffer',
        'size': buffer_size
    }

    name_list += [ctxt.hoist_struct(ctxt_dict, f'{name}_ctxt', cmsis_nn_context)]
    op_repr[f'{rep_name}_ctxt'] = f'{name}_ctxt'

    # Next the conv params
    # stride
    stride_dict = {
        'h': op_repr['stride_x'],
        'w': op_repr['stride_y'],
    }
    # padding
    padding_dict = {'h': op_repr['padding_x'], 'w': op_repr['padding_y']}
    # dilation
    dilation_dict = {'h': op_repr['dilation_x'], 'w': op_repr['dilation_y']}
    activation_dict = {'min': -(op_repr['n_levels'] // 2), 'max': (op_repr['n_levels'] // 2) - 1}

    if 'data_in' in op_repr:
        data_in = ctxt.lookup(op_repr['data_in'])
        data_in_signed = data_in._signed
    else:
        data_in_signed = op_repr['data_in_signed']

    if 'data_out' in op_repr:
        data_out = ctxt.lookup(op_repr['data_out'])
        data_out_signed = data_out._signed
    else:
        data_out_signed = op_repr['data_out_signed']

    assert data_in_signed is not None
    assert data_out_signed is not None

    conv_params_dict = {
        'input_offset': (data_in_signed == 0) * op_repr['n_levels'] // 2,
        'output_offset': -(data_out_signed == 0) * op_repr['n_levels'] // 2,
        'stride': stride_dict,
        'padding': padding_dict,
        'dilation': dilation_dict,
        'activation': activation_dict,
    }
    name_list += [ctxt.hoist_struct(conv_params_dict, f'{name}_conv_params', cmsis_nn_conv_params)]
    op_repr[f'{rep_name}_conv_params'] = ctxt.lookup(f'{name}_conv_params').name

    conv_quant_dict = {
        'multiplier': op_repr['mul'],
        'shift': op_repr['shift'],
    }
    name_list += [ctxt.hoist_struct(conv_quant_dict, f'{name}_quant_params', cmsis_nn_per_channel_quant_params)]
    op_repr[f'{rep_name}_quant_params'] = ctxt.lookup(f'{name}_quant_params').name

    input_dims_dict = {'n': batch, 'h': op_repr['dim_im_in_x'], 'w': op_repr['dim_im_in_y'], 'c': op_repr['ch_im_in']}
    name_list += [ctxt.hoist_struct(input_dims_dict, f'{name}_input_dims', cmsis_nn_dims)]
    op_repr[f'{rep_name}_input_dims'] = ctxt.lookup(f'{name}_input_dims').name

    filter_dims_dict = {
        'n': op_repr['ch_im_out'],
        'h': op_repr['dim_kernel_x'],
        'w': op_repr['dim_kernel_y'],
        'c': op_repr['ch_im_in']
    }
    name_list += [ctxt.hoist_struct(filter_dims_dict, f'{name}_filter_dims', cmsis_nn_dims)]
    op_repr[f'{rep_name}_filter_dims'] = ctxt.lookup(f'{name}_filter_dims').name

    output_dims_dict = {
        'n': batch,
        'h': op_repr['dim_im_out_x'],
        'w': op_repr['dim_im_out_y'],
        'c': op_repr['ch_im_out']
    }
    name_list += [ctxt.hoist_struct(output_dims_dict, f'{name}_output_dims', cmsis_nn_dims)]
    op_repr[f'{rep_name}_output_dims'] = ctxt.lookup(f'{name}_output_dims').name

    bias_dims_dict = {
        'n': 1,
        'h': 1,
        'w': 1,
        'c': op_repr['ch_im_out'],
    }
    name_list += [ctxt.hoist_struct(bias_dims_dict, f'{name}_bias_dims', cmsis_nn_dims)]
    op_repr[f'{rep_name}_bias_dims'] = ctxt.lookup(f'{name}_bias_dims').name

    return ctxt, op_repr


def bind_fc_params(ctxt, name, mul, shift, data_in, weight, op_repr, op_repr_prefix = '', bias = True):

    name_list = []

    op_repr['in_N'] = op_repr['M']
    op_repr['in_C'] = op_repr['N']
    op_repr['weight_N'] = op_repr['N']
    op_repr['weight_C'] = op_repr['O']

    ctxt_dict = {'buf': None, 'size': 0}

    name_list += [ctxt.hoist_struct(ctxt_dict, f'{name}_ctxt', cmsis_nn_context)]
    op_repr[f'{op_repr_prefix}ctxt'] = f'{name}_ctxt'

    # activation
    activation_dict = {'min': -(op_repr['n_levels'] // 2), 'max': (op_repr['n_levels'] // 2) - 1}
    name_list += [ctxt.hoist_struct(activation_dict, f'{name}_activation', cmsis_nn_activation)]

    data_out = ctxt.lookup(op_repr['data_out'])

    # SCHEREMO: Workaround for MHSA:
    if not hasattr(data_in, '_signed') or not hasattr(data_out, '_signed'):

        fc_params_dict = {
            'input_offset': 0,
            'output_offset': 0,
            'filter_offset': 0,
            'activation': activation_dict,
        }

    else:

        fc_params_dict = {
            'input_offset': (data_in._signed == 0) * op_repr['n_levels'] // 2,
            'output_offset': -(data_out._signed == 0) * op_repr['n_levels'] // 2,
            'filter_offset': 0,
            'activation': activation_dict,
        }

    name_list += [ctxt.hoist_struct(fc_params_dict, f'{name}_fc_params', cmsis_nn_fc_params)]
    op_repr[f'{op_repr_prefix}fc_params'] = ctxt.lookup(f'{name}_fc_params').name

    if isinstance(mul, str):
        __mul = ctxt.lookup(mul).values
        assert np.ndim(__mul) == 0, "Mul is not scalar!"
        _mul = int(__mul.item())
        ctxt.lookup(mul)._deploy = False
    else:
        _mul = int(mul)

    if isinstance(shift, str):
        __shift = ctxt.lookup(shift).values
        assert np.ndim(__shift) == 0, "Shift is not scalar!"
        _shift = __shift.item()
        ctxt.lookup(shift)._deploy = False
    else:
        _shift = shift

    gemm_quant_dict = {'multiplier': _mul, 'shift': _shift}

    name_list += [ctxt.hoist_struct(gemm_quant_dict, f'{name}_quant_params', cmsis_nn_per_tensor_quant_params)]
    op_repr[f'{op_repr_prefix}quant_params'] = ctxt.lookup(f'{name}_quant_params').name

    input_dims_dict = {
        'n': op_repr['in_N'],
        'h': 1,
        'w': 1,
        'c': op_repr['in_C'],
    }
    name_list += [ctxt.hoist_struct(input_dims_dict, f'{name}_input_dims', cmsis_nn_dims)]
    op_repr[f'{op_repr_prefix}input_dims'] = ctxt.lookup(f'{name}_input_dims').name

    filter_dims_dict = {'n': op_repr['weight_N'], 'h': 1, 'w': 1, 'c': op_repr['weight_C']}
    name_list += [ctxt.hoist_struct(filter_dims_dict, f'{name}_filter_dims', cmsis_nn_dims)]
    op_repr[f'{op_repr_prefix}filter_dims'] = ctxt.lookup(f'{name}_filter_dims').name

    output_dims_dict = {'n': op_repr['in_N'], 'h': 1, 'w': 1, 'c': op_repr['weight_C']}
    name_list += [ctxt.hoist_struct(output_dims_dict, f'{name}_output_dims', cmsis_nn_dims)]
    op_repr[f'{op_repr_prefix}output_dims'] = ctxt.lookup(f'{name}_output_dims').name

    bias_dims_dict = {
        'n': 1,
        'h': 1,
        'w': 1,
        'c': op_repr['weight_C'] * bias,
    }
    name_list += [ctxt.hoist_struct(bias_dims_dict, f'{name}_bias_dims', cmsis_nn_dims)]
    op_repr[f'{op_repr_prefix}bias_dims'] = ctxt.lookup(f'{name}_bias_dims').name

    return ctxt, op_repr, name_list
