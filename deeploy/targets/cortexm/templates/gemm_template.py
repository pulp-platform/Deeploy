# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation

from .cmsis_utils import bind_fc_params


class _GEMM8Template(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        # Hoist the structs to the global ctxt
        data_in = ctxt.lookup(op_repr['A'])
        weight = ctxt.lookup(op_repr['B'])

        ctxt, op_repr, name_list = bind_fc_params(ctxt, op_repr['data_out'], op_repr['mul'], op_repr['shift'], data_in,
                                                  weight, op_repr)

        return ctxt, op_repr, name_list


linear_8_template = _GEMM8Template("""
// GEMM
int8_t* ref_${data_out}_${A} = ${A};
int8_t* ref_${data_out}_${B} = ${B};
int8_t* ref_${data_out}_${data_out} = ${data_out};
for(int i=0;i<${batch};i++){
    arm_fully_connected_s8(&${ctxt}, &${fc_params}, &${quant_params}, &${input_dims}, ref_${data_out}_${A}, &${filter_dims}, ref_${data_out}_${B}, &${bias_dims}, ${C}, &${output_dims}, ref_${data_out}_${data_out});
    ref_${data_out}_${A} += ${M} * ${N};
    ref_${data_out}_${B} += ${N} * ${O};
    ref_${data_out}_${data_out} += ${M} * ${O};
}
""")


class _GEMM16Template(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Hoist the structs to the global ctxt
        data_in = ctxt.lookup(op_repr['A'])
        weight = ctxt.lookup(op_repr['B'])

        ctxt, op_repr, name_list = bind_fc_params(ctxt, op_repr['data_out'], op_repr['mul'], op_repr['shift'], data_in,
                                                  weight, op_repr)

        return ctxt, op_repr, name_list


linear_16_template = _GEMM16Template("""
// FC
arm_fully_connected_s16(&${ctxt}, &${fc_params}, &${quant_params}, &${input_dims}, ${A}, &${filter_dims}, ${B}, &${bias_dims}, ${C}, &${output_dims}, ${data_out});
""")
