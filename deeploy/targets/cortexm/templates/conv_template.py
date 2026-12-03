# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from ortools.constraint_solver.pywrapcp import IntVar

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation
from deeploy.targets.cortexm.data_types import cmsis_nn_context, cmsis_nn_conv_params, cmsis_nn_dims, \
    cmsis_nn_per_channel_quant_params


class _Conv2D8Template(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        name_list = []

        data_out_name = op_repr['data_out']
        ctxt_dict = {'buf': op_repr['ctxtBuffer'], 'size': op_repr['ctxtBufferSize']}
        name_list += [ctxt.hoist_struct(ctxt_dict, f'{data_out_name}_ctxt', cmsis_nn_context)]
        op_repr['ctxt'] = f'{data_out_name}_ctxt'

        stride_dict = {
            'h': op_repr['stride_x'],
            'w': op_repr['stride_y'],
        }
        padding_dict = {'h': op_repr['padding_x'], 'w': op_repr['padding_y']}
        dilation_dict = {'h': op_repr['dilation_x'], 'w': op_repr['dilation_y']}
        activation_dict = {'min': -(op_repr['n_levels'] // 2), 'max': (op_repr['n_levels'] // 2) - 1}

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        assert data_in._signed is not None
        assert data_out._signed is not None

        conv_params_dict = cmsis_nn_conv_params({
            'input_offset': (data_in._signed == 0) * op_repr['n_levels'] // 2,
            'output_offset': -(data_out._signed == 0) * op_repr['n_levels'] // 2,
            'stride': stride_dict,
            'padding': padding_dict,
            'dilation': dilation_dict,
            'activation': activation_dict,
        })
        name_list += [ctxt.hoist_struct(conv_params_dict, f'{data_out_name}_conv_params', cmsis_nn_conv_params)]
        op_repr['conv_params'] = ctxt.lookup(f'{data_out_name}_conv_params').name

        conv_quant_dict = cmsis_nn_per_channel_quant_params({
            'multiplier': op_repr['mul'],
            'shift': op_repr['shift'],
        }, ctxt)

        name_list += [
            ctxt.hoist_struct(conv_quant_dict, f'{data_out_name}_quant_params', cmsis_nn_per_channel_quant_params)
        ]
        op_repr['quant_params'] = ctxt.lookup(f'{data_out_name}_quant_params').name

        input_dims_dict = cmsis_nn_dims({
            'n': data_in.shape[0],
            'h': op_repr['dim_im_in_x'],
            'w': op_repr['dim_im_in_y'],
            'c': op_repr['ch_im_in']
        })
        name_list += [ctxt.hoist_struct(input_dims_dict, f'{data_out_name}_input_dims', cmsis_nn_dims)]
        op_repr['input_dims'] = ctxt.lookup(f'{data_out_name}_input_dims').name

        filter_dims_dict = cmsis_nn_dims({
            'n': op_repr['ch_im_out'],
            'h': op_repr['dim_kernel_x'],
            'w': op_repr['dim_kernel_y'],
            'c': op_repr['ch_im_in']
        })
        name_list += [ctxt.hoist_struct(filter_dims_dict, f'{data_out_name}_filter_dims', cmsis_nn_dims)]
        op_repr['filter_dims'] = ctxt.lookup(f'{data_out_name}_filter_dims').name

        output_dims_dict = cmsis_nn_dims({
            'n': data_in.shape[0],
            'h': op_repr['dim_im_out_x'],
            'w': op_repr['dim_im_out_y'],
            'c': op_repr['ch_im_out']
        })
        name_list += [ctxt.hoist_struct(output_dims_dict, f'{data_out_name}_output_dims', cmsis_nn_dims)]
        op_repr['output_dims'] = ctxt.lookup(f'{data_out_name}_output_dims').name

        bias_dims_dict = cmsis_nn_dims({
            'n': 1,
            'h': 1,
            'w': 1,
            'c': op_repr['ch_im_out'],
        })
        name_list += [ctxt.hoist_struct(bias_dims_dict, f'{data_out_name}_bias_dims', cmsis_nn_dims)]
        op_repr['bias_dims'] = ctxt.lookup(f'{data_out_name}_bias_dims').name

        return ctxt, op_repr, name_list

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        size = 2 * op_repr['ch_im_in'] * op_repr['dim_kernel_x'] * op_repr['dim_kernel_y'] * 2
        name = op_repr['nodeName'] + f"_buffer"
        return [(name, size)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # SCHEREMO: Hoist transient buffer
        # https://review.trustedfirmware.org/plugins/gitiles/mirror/ARM-software/CMSIS_5/+/refs/heads/bias_for_conv/CMSIS/NN/Source/ConvolutionFunctions/arm_convolve_s8.c

        name, size = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        ctxt.hoist_transient_buffer(name, size)
        op_repr['ctxtBuffer'] = name
        op_repr['ctxtBufferSize'] = size
        return ctxt, op_repr, [name]


cmsis2d_8_template = _Conv2D8Template("\
arm_convolve_wrapper_s8(&${ctxt}, &${conv_params}, &${quant_params}, &${input_dims}, ${data_in}, &${filter_dims}, ${weight}, &${bias_dims}, ${add}, &${output_dims}, ${data_out}); \n\
")


class _Conv1D16Template(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_out_name = op_repr['data_out']
        name_list = []

        # Hoist the structs to the global ctxt
        ctxt_dict = {'buf': op_repr['ctxtBuffer'], 'size': op_repr['ctxtBufferSize']}
        name_list += [ctxt.hoist_struct(ctxt_dict, f'{data_out_name}_ctxt', cmsis_nn_context)]
        op_repr['ctxt'] = f'{data_out_name}_ctxt'

        # Next the conv params
        # stride
        stride_dict = {
            'h': 1,
            'w': op_repr['stride_y'],
        }
        padding_dict = {'h': 0, 'w': op_repr['padding_y']}
        dilation_dict = {'h': 1, 'w': op_repr['dilation_y']}
        activation_dict = {'min': -(op_repr['n_levels'] // 2), 'max': (op_repr['n_levels'] // 2) - 1}

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        assert data_in._signed is not None
        assert data_out._signed is not None

        conv_params_dict = {
            'input_offset': (data_in._signed == 0) * op_repr['n_levels'] // 2,
            'output_offset': -(data_out._signed == 0) * op_repr['n_levels'] // 2,
            'stride': stride_dict,
            'padding': padding_dict,
            'dilation': dilation_dict,
            'activation': activation_dict,
        }
        name_list += [ctxt.hoist_struct(conv_params_dict, f'{data_out_name}_conv_params', cmsis_nn_conv_params)]
        op_repr['conv_params'] = ctxt.lookup(f'{data_out_name}_conv_params').name

        conv_quant_dict = {
            'multiplier': op_repr['mul'],
            'shift': op_repr['shift'],
        }
        name_list += [
            ctxt.hoist_struct(conv_quant_dict, f'{data_out_name}_quant_params', cmsis_nn_per_channel_quant_params)
        ]
        op_repr['quant_params'] = ctxt.lookup(f'{data_out_name}_quant_params').name

        input_dims_dict = {'n': data_in.shape[0], 'h': 1, 'w': op_repr['dim_im_in_y'], 'c': op_repr['ch_im_in']}
        name_list += [ctxt.hoist_struct(input_dims_dict, f'{data_out_name}_input_dims', cmsis_nn_dims)]
        op_repr['input_dims'] = ctxt.lookup(f'{data_out_name}_input_dims').name

        filter_dims_dict = {'n': op_repr['ch_im_out'], 'h': 1, 'w': op_repr['dim_kernel_y'], 'c': op_repr['ch_im_in']}
        name_list += [ctxt.hoist_struct(filter_dims_dict, f'{data_out_name}_filter_dims', cmsis_nn_dims)]
        op_repr['filter_dims'] = ctxt.lookup(f'{data_out_name}_filter_dims').name

        output_dims_dict = {'n': data_in.shape[0], 'h': 1, 'w': op_repr['dim_im_out_y'], 'c': op_repr['ch_im_out']}
        name_list += [ctxt.hoist_struct(output_dims_dict, f'{data_out_name}_output_dims', cmsis_nn_dims)]
        op_repr['output_dims'] = ctxt.lookup(f'{data_out_name}_output_dims').name

        bias_dims_dict = {
            'n': 1,
            'h': 1,
            'w': 1,
            'c': op_repr['ch_im_out'],
        }
        name_list += [ctxt.hoist_struct(bias_dims_dict, f'{data_out_name}_bias_dims', cmsis_nn_dims)]
        op_repr['bias_dims'] = ctxt.lookup(f'{data_out_name}_bias_dims').name

        return ctxt, op_repr, name_list

    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        size = 2 * op_repr['ch_im_in'] * op_repr['dim_kernel_y'] * 2
        name = op_repr['nodeName'] + f"_buffer"
        return [(name, size)]

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # SCHEREMO: Hoist transient buffer
        # https://review.trustedfirmware.org/plugins/gitiles/mirror/ARM-software/CMSIS_5/+/refs/heads/bias_for_conv/CMSIS/NN/Source/ConvolutionFunctions/arm_convolve_s8.c

        name_list = []
        name, size = self.compute_transient_buffers_size(ctxt, op_repr)[0]
        name_list += [ctxt.hoist_transient_buffer(name, size)]
        op_repr['ctxtBuffer'] = name
        op_repr['ctxtBufferSize'] = size
        return ctxt, op_repr, name_list


cmsis1d_16_template = _Conv1D16Template("""
arm_convolve_wrapper_s16(&${ctxt}, &${conv_params}, &${quant_params}, &${input_dims}, ${data_in}, &${filter_dims}, ${weight}, &${bias_dims}, ${add}, &${output_dims}, ${data_out});
""")

cmsis1d_8_template = _Conv1D16Template("""
arm_convolve_wrapper_s8(&${ctxt}, &${conv_params}, &${quant_params}, &${input_dims}, ${data_in}, &${filter_dims}, ${weight}, &${bias_dims}, ${add}, &${output_dims}, ${data_out});
""")
