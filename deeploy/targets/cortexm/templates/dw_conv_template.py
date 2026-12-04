# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation
from deeploy.targets.cortexm.data_types import cmsis_nn_activation, cmsis_nn_context, cmsis_nn_dims, \
    cmsis_nn_dw_conv_params, cmsis_nn_per_channel_quant_params, cmsis_nn_tile


class _Conv2DDW8Template(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        node_list = []

        # Hoist the structs to the global ctxt

        data_out_name = op_repr['data_out']

        ctxt_dict = {'buf': op_repr['ctxtBuffer'], 'size': op_repr['ctxtBufferSize']}

        node_list += [ctxt.hoist_struct(ctxt_dict, f'{data_out_name}_ctxt', cmsis_nn_context)]
        op_repr['ctxt'] = f'{data_out_name}_ctxt'

        # Next the conv params
        # stride
        stride_dict = {'h': op_repr['stride_x'], 'w': op_repr['stride_y']}
        node_list += [ctxt.hoist_struct(stride_dict, f'{data_out_name}_stride', cmsis_nn_tile)]
        # padding
        padding_dict = {'h': op_repr['padding_x'], 'w': op_repr['padding_y']}
        node_list += [ctxt.hoist_struct(padding_dict, f'{data_out_name}_padding', cmsis_nn_tile)]
        # dilation
        dilation_dict = {'h': op_repr['dilation_x'], 'w': op_repr['dilation_y']}
        node_list += [ctxt.hoist_struct(dilation_dict, f'{data_out_name}_dilation', cmsis_nn_tile)]
        # activation
        activation_dict = {'min': -(op_repr['n_levels'] // 2), 'max': (op_repr['n_levels'] // 2) - 1}

        # if operatorRepresentation[f'signed']:
        #     activationDict = {
        #         'min': -(operatorRepresentation[f'n_levels']//2),
        #         'max': (operatorRepresentation[f'n_levels']//2) - 1
        #     }
        # else:
        #     activationDict = {
        #         'min': 0,
        #         'max': (operatorRepresentation[f'n_levels'])-1
        #     }

        node_list += [ctxt.hoist_struct(activation_dict, f'{data_out_name}_activation', cmsis_nn_activation)]

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        conv_params_dict = {
            'input_offset': (data_in._signed == 0) * op_repr['n_levels'] // 2,
            'output_offset': -(data_out._signed == 0) * op_repr['n_levels'] // 2,
            'ch_mult': 1,
            'stride': stride_dict,
            'padding': padding_dict,
            'dilation': dilation_dict,
            'activation': activation_dict,
        }
        node_list += [ctxt.hoist_struct(conv_params_dict, f'{data_out_name}_dw_conv_params', cmsis_nn_dw_conv_params)]
        op_repr['dw_conv_params'] = ctxt.lookup(f'{data_out_name}_dw_conv_params').name

        conv_quant_dict = {
            'multiplier': op_repr['mul'],
            'shift': op_repr['shift'],
        }
        node_list += [
            ctxt.hoist_struct(conv_quant_dict, f'{data_out_name}_quant_params', cmsis_nn_per_channel_quant_params)
        ]
        op_repr['quant_params'] = ctxt.lookup(f'{data_out_name}_quant_params').name

        input_dims_dict = {'n': 1, 'h': op_repr['dim_im_in_x'], 'w': op_repr['dim_im_in_y'], 'c': op_repr['ch_im_in']}
        node_list += [ctxt.hoist_struct(input_dims_dict, f'{data_out_name}_input_dims', cmsis_nn_dims)]
        op_repr['input_dims'] = ctxt.lookup(f'{data_out_name}_input_dims').name

        filter_dims_dict = {
            'n': 1,
            'h': op_repr['dim_kernel_x'],
            'w': op_repr['dim_kernel_y'],
            'c': op_repr['ch_im_out']
        }
        node_list += [ctxt.hoist_struct(filter_dims_dict, f'{data_out_name}_filter_dims', cmsis_nn_dims)]
        op_repr['filter_dims'] = ctxt.lookup(f'{data_out_name}_filter_dims').name

        output_dims_dict = {
            'n': 1,
            'h': op_repr['dim_im_out_x'],
            'w': op_repr['dim_im_out_y'],
            'c': op_repr['ch_im_out']
        }
        node_list += [ctxt.hoist_struct(output_dims_dict, f'{data_out_name}_output_dims', cmsis_nn_dims)]
        op_repr['output_dims'] = ctxt.lookup(f'{data_out_name}_output_dims').name

        bias_dims_dict = {
            'n': 1,
            'h': 1,
            'w': 1,
            'c': op_repr['ch_im_out'],
        }
        node_list += [ctxt.hoist_struct(bias_dims_dict, f'{data_out_name}_bias_dims', cmsis_nn_dims)]
        op_repr['bias_dims'] = ctxt.lookup(f'{data_out_name}_bias_dims').name

        return ctxt, op_repr, node_list

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # SCHEREMO: Hoist transient buffer
        # https://review.trustedfirmware.org/plugins/gitiles/mirror/ARM-software/CMSIS_5/+/refs/heads/bias_for_conv/CMSIS/NN/Source/ConvolutionFunctions/arm_convolve_s8.c

        buffer_size = 2 * op_repr['ch_im_in'] * op_repr['dim_kernel_x'] * op_repr['dim_kernel_y'] * 2 + 4

        name = op_repr['nodeName'] + "_buffer"
        ctxt.hoist_transient_buffer(name, buffer_size)
        op_repr['ctxtBuffer'] = name
        op_repr['ctxtBufferSize'] = buffer_size
        return ctxt, op_repr, [name]


conv2d_8_template = _Conv2DDW8Template("""
<%
batchSizeIn = ch_im_in * dim_im_in_x * dim_im_in_y
batchSizeOut = ch_im_out * dim_im_out_x * dim_im_out_y
%>
for(int b=0; b<${batch}; b++){
arm_depthwise_conv_wrapper_s8(&${ctxt}, &${dw_conv_params}, &${quant_params}, &${input_dims}, (${data_in} + b*${batchSizeIn}), &${filter_dims}, ${weight}, &${bias_dims}, ${add}, &${output_dims}, (${data_out} + b*${batchSizeOut}));
}
""")
# int8_t* bias = int8_t* deeploy_malloc(sizeof(int8_t) * ${ch_im_in}); \n\
#                free(bias); \


class _Conv1DDW16Template(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        name_list = []
        # Hoist the structs to the global ctxt

        # First the context
        # https://review.trustedfirmware.org/plugins/gitiles/mirror/ARM-software/CMSIS_5/+/refs/heads/bias_for_conv/CMSIS/NN/Source/ConvolutionFunctions/arm_convolve_s8.c

        data_out_name = op_repr['data_out']

        ctxt_dict = {
            'buf': op_repr['ctxtBuffer'],  #f'{node.name}_ctxt_buffer',
            'size': op_repr['ctxtBufferSize']
        }

        name_list += [ctxt.hoist_struct(ctxt_dict, f'{data_out_name}_ctxt', cmsis_nn_context)]
        op_repr['ctxt'] = f'{data_out_name}_ctxt'

        # Next the conv params
        # stride
        stride_dict = {'h': 1, 'w': op_repr['stride_y']}
        # padding
        padding_dict = {'h': 0, 'w': op_repr['padding_y']}
        # dilation
        dilation_dict = {'h': 1, 'w': op_repr['dilation_y']}
        # activation
        activation_dict = {'min': -(op_repr['n_levels'] // 2), 'max': (op_repr['n_levels'] // 2) - 1}

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        conv_params_dict = {
            'input_offset': (data_in._signed == 0) * op_repr['n_levels'] // 2,
            'output_offset': -(data_out._signed == 0) * op_repr['n_levels'] // 2,
            'ch_mult': 1,
            'stride': stride_dict,
            'padding': padding_dict,
            'dilation': dilation_dict,
            'activation': activation_dict,
        }
        name_list += [ctxt.hoist_struct(conv_params_dict, f'{data_out_name}_dw_conv_params', cmsis_nn_dw_conv_params)]
        op_repr['dw_conv_params'] = ctxt.lookup(f'{data_out_name}_dw_conv_params').name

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

        filter_dims_dict = {'n': 1, 'h': 1, 'w': op_repr['dim_kernel_y'], 'c': op_repr['ch_im_out']}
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

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # SCHEREMO: Hoist transient buffer
        # https://review.trustedfirmware.org/plugins/gitiles/mirror/ARM-software/CMSIS_5/+/refs/heads/bias_for_conv/CMSIS/NN/Source/ConvolutionFunctions/arm_convolve_s8.c

        size = 2 * op_repr['ch_im_in'] * op_repr['dim_kernel_y'] * 2
        name = op_repr['nodeName'] + "_buffer"
        ctxt.hoist_transient_buffer(name, size)
        op_repr['ctxtBuffer'] = name
        op_repr['ctxtBufferSize'] = size
        return ctxt, op_repr, [name]


conv1d_16_template = _Conv1DDW16Template("""
<%
batchSizeIn = ch_im_in * dim_im_in_y
batchSizeOut = ch_im_out * dim_im_out_y
%>
for(int b=0; b<${batch}; b++){
arm_depthwise_conv_s16(&${ctxt}, &${dw_conv_params}, &${quant_params}, &${input_dims}, (${data_in} + b*${batchSizeIn}), &${filter_dims}, ${weight}, &${bias_dims}, ${add}, &${output_dims}, (${data_out} + b*${batchSizeOut}));
}
""")

conv1d_8_template = _Conv1DDW16Template("""
<%
batchSizeIn = ch_im_in * dim_im_in_x * dim_im_in_y
batchSizeOut = ch_im_out * dim_im_out_x * dim_im_out_y
%>
for(int b=0; b<${batch}; b++){
arm_depthwise_conv_wrapper_s8(&${ctxt}, &${dw_conv_params}, &${quant_params}, &${input_dims}, (${data_in} + b*${batchSizeIn}), &${filter_dims}, ${weight}, &${bias_dims}, ${add}, &${output_dims}, (${data_out} + b*${batchSizeOut}));
}
""")
