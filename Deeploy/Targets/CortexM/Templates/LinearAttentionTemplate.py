# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation


class _LinearAttentionTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:
        return ctxt, op_repr


reference_template = _LinearAttentionTemplate("""
// PLACEHOLDER LINEAR ATTENTION
""")
