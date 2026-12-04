# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _iHardswishTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        op_repr['input_offset'] = (data_in._signed == 0) * int(data_in.n_levels / 2)

        return ctxt, op_repr, []


reference_template = _iHardswishTemplate("""
// iHardswish (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE iHardswish_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}(${data_in}, ${data_out}, ${size}, ${one_over_six}, ${three}, ${six}, ${input_offset});
""")
