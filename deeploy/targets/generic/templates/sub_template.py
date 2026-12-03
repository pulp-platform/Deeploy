# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _SubTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, OperatorRepresentation, list[str]]:

        data_in_1 = ctxt.lookup(op_repr['data_in_1'])
        data_in_2 = ctxt.lookup(op_repr['data_in_2'])
        data_out = ctxt.lookup(op_repr['data_out'])

        input_1_offset = 0
        if hasattr(data_in_1, "_signed") and hasattr(data_in_1, "n_levels"):
            input_1_offset = -(data_in_1._signed == 0) * int(data_in_1.n_levels / 2)
        input_2_offset = 0
        if hasattr(data_in_2, "_signed") and hasattr(data_in_2, "n_levels"):
            input_2_offset = (data_in_2._signed == 0) * int(data_in_2.n_levels / 2)
        output_offset = 0
        if hasattr(data_out, "_signed") and hasattr(data_out, "n_levels"):
            output_offset = (data_out._signed == 0) * int(data_out.n_levels // 2)

        op_repr['offset'] = input_1_offset + input_2_offset + output_offset

        return ctxt, op_repr, []


reference_template = _SubTemplate("""
// Sub (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    for (uint32_t i = 0; i < ${size}; i++){
        ${data_out}[i] = ${data_in_1}[i] - ${data_in_2}[i] + ${offset};
    }
END_SINGLE_CORE
""")
