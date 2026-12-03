# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _ConcatTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        data_in1 = ctxt.lookup(op_repr['data_in_1'])
        data_in2 = ctxt.lookup(op_repr['data_in_2'])

        assert "data_in_3" not in op_repr.keys(), "Concat with more than two inputs not implemented!"

        data_in1_shape = data_in1.shape
        data_in2_shape = data_in2.shape

        axis = op_repr['axis']
        in1_transfer_length = np.prod(data_in1_shape[axis:]) * (data_in1._type.referenced_type.type_width // 8)
        in2_transfer_length = np.prod(data_in2_shape[axis:]) * (data_in2._type.referenced_type.type_width // 8)

        iterations1 = np.prod(data_in1_shape[:axis])
        iterations2 = np.prod(data_in2_shape[:axis])

        assert iterations1 == iterations2, f"iterations1 {iterations1} is not iterations2 {iterations2}; concat can't be applied!"

        op_repr['iterations'] = iterations1
        op_repr['in1TransferLength'] = in1_transfer_length
        op_repr['in2TransferLength'] = in2_transfer_length

        return ctxt, op_repr, []


reference_template = _ConcatTemplate("""

char* ${data_in_1}_tf = (char*) ${data_in_1};
char* ${data_in_2}_tf = (char*) ${data_in_2};
char* ${data_out}_tf = (char*) ${data_out};

for (int i=0; i<${iterations}; i++){
memcpy(${data_out}_tf, ${data_in_1}_tf, ${in1TransferLength});
${data_out}_tf += ${in1TransferLength};
${data_in_1}_tf += ${in1TransferLength};
memcpy(${data_out}_tf, ${data_in_2}_tf, ${in2TransferLength});
${data_out}_tf += ${in2TransferLength};
${data_in_2}_tf += ${in2TransferLength};
}
""")
