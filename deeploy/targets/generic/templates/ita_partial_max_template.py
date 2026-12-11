# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _ITAPartialMaxTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        ctxt = ctxt.copy()
        return ctxt, op_repr, []


reference_template = _ITAPartialMaxTemplate("""
// ITAPartialMax (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE ITAPartialMax_s${data_in_type.referenced_type.type_width}(${data_in}, ${data_out}, ${size}, ${lastDimLength}, ${group_width}, ${n_levels});
""")
