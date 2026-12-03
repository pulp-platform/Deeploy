# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _ITAMaxTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        return ctxt, op_repr, []

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        size = op_repr['lastDimLength']
        name = op_repr['nodeName'] + f"_buffer"
        ctxt.hoist_transient_buffer(name, size)
        op_repr['ctxtBuffer'] = name
        op_repr['ctxtBufferSize'] = size

        return ctxt, op_repr, [name]


reference_template = _ITAMaxTemplate("""
// ITAMax (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE ITAMax_s${data_in_type.referenced_type.type_width}(${data_in}, ${data_out}, ${ctxtBuffer}, ${size}, ${lastDimLength}, ${n_levels});
""")
