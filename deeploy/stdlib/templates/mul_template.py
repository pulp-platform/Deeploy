# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NetworkContext, NodeTemplate, OperatorRepresentation


class MulTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        c = ctxt.lookup(op_repr['C'])
        op_repr['A_offset'] = (not a._signed) * int(a.n_levels / 2)
        op_repr['B_offset'] = (not b._signed) * int(b.n_levels / 2)
        op_repr['C_offset'] = -(not c._signed) * int(c.n_levels / 2)

        return ctxt, op_repr, []


reference_template = MulTemplate("""
// Mul (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    for (uint32_t i=0;i<${size};i++){
        ${C}[i] = ((${A}[i] + ${A_offset}) * (${B}[${0 if sizeB == 1 else 'i'}] + ${B_offset}) + ${C_offset});
    }
END_SINGLE_CORE
""")
