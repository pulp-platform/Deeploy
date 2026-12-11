# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _MulTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        c = ctxt.lookup(op_repr['C'])
        op_repr['A_offset'] = 0
        op_repr['B_offset'] = 0
        op_repr['C_offset'] = 0
        if hasattr(a, "_signed") and hasattr(a, "n_levels"):
            op_repr['A_offset'] = (a._signed == 0) * int(a.n_levels / 2)
        if hasattr(b, "_signed") and hasattr(b, "n_levels"):
            op_repr['B_offset'] = (b._signed == 0) * int(b.n_levels / 2)
        if hasattr(c, "_signed") and hasattr(c, "n_levels"):
            op_repr['C_offset'] = -(c._signed == 0) * int(c.n_levels / 2)

        return ctxt, op_repr, []


reference_template = _MulTemplate("""
// Mul (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
    for (uint32_t i=0;i<${size};i++){
        ${C}[i] = ((${A}[i] + ${A_offset}) * (${B}[${0 if sizeB == 1 else 'i'}] + ${B_offset}) + ${C_offset});
    }
END_SINGLE_CORE
""")
