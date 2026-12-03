# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation
from deeploy.targets.cortexm.data_types import cmsis_nn_context, cmsis_nn_dims, cmsis_nn_pool_params


class _MaxPool2DTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        name_list = []

        data_out_name = op_repr['data_out']

        ctxt_dict = {'buf': None, 'size': 0}

        name_list += [ctxt.hoist_struct(ctxt_dict, f'{data_out_name}_ctxt', cmsis_nn_context)]
        op_repr['ctxt'] = f'{data_out_name}_ctxt'

        stride_dict = {'h': op_repr['stride_x'], 'w': op_repr['stride_y']}
        padding_dict = {'h': op_repr['padding_x'], 'w': op_repr['padding_y']}
        activation_dict = {'min': -2**7, 'max': 2**7 - 1}

        conv_params_dict = {
            'stride': stride_dict,
            'padding': padding_dict,
            'activation': activation_dict,
        }
        name_list += [ctxt.hoist_struct(conv_params_dict, f'{data_out_name}_pool_params', cmsis_nn_pool_params)]
        op_repr['pool_params'] = ctxt.lookup(f'{data_out_name}_pool_params').name

        input_dims_dict = {'n': 1, 'h': op_repr['dim_im_in_x'], 'w': op_repr['dim_im_in_y'], 'c': op_repr['ch_im_in']}
        name_list += [ctxt.hoist_struct(input_dims_dict, f'{data_out_name}_input_dims', cmsis_nn_dims)]
        op_repr['input_dims'] = ctxt.lookup(f'{data_out_name}_input_dims').name

        filter_dims_dict = {'n': 1, 'h': op_repr['dim_kernel_x'], 'w': op_repr['dim_kernel_y'], 'c': 1}
        name_list += [ctxt.hoist_struct(filter_dims_dict, f'{data_out_name}_filter_dims', cmsis_nn_dims)]
        op_repr['filter_dims'] = ctxt.lookup(f'{data_out_name}_filter_dims').name

        output_dims_dict = {
            'n': 1,
            'h': op_repr['dim_im_out_x'],
            'w': op_repr['dim_im_out_y'],
            'c': op_repr['ch_im_out']
        }
        name_list += [ctxt.hoist_struct(output_dims_dict, f'{data_out_name}_output_dims', cmsis_nn_dims)]
        op_repr['output_dims'] = ctxt.lookup(f'{data_out_name}_output_dims').name

        return ctxt, op_repr, name_list


cmsis_template = _MaxPool2DTemplate("""
<%
batchSizeIn = dim_im_in_x * dim_im_in_y * ch_im_in
batchSizeOut = dim_im_out_x * dim_im_out_y * ch_im_out
%>
// MaxPool2D
for(int b=0;b<${batch};b++){
arm_max_pool_s8(&${ctxt}, &${pool_params}, &${input_dims}, (${data_in}+b*${batchSizeIn}), &${filter_dims}, &${output_dims}, (${data_out} + b*${batchSizeOut}));
}
""")
