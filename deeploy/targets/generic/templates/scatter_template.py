# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.abstract_data_types import FloatImmediate
from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation

_REDUCTION_MAP = {
    "none": "SCATTER_REDUCTION_NONE",
    "add": "SCATTER_REDUCTION_ADD",
    "mul": "SCATTER_REDUCTION_MUL",
    "min": "SCATTER_REDUCTION_MIN",
    "max": "SCATTER_REDUCTION_MAX",
}


def _type_suffix(ref_type) -> str:
    if issubclass(ref_type, FloatImmediate):
        return f'fp{ref_type.type_width}'
    elif ref_type.signed:
        return f's{ref_type.type_width}'
    else:
        return f'u{ref_type.type_width}'


class _ScatterTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        op_repr['type_suffix'] = _type_suffix(data_in._type.referenced_type)
        op_repr['reduction_c'] = _REDUCTION_MAP[op_repr['reduction']]

        return ctxt, op_repr, []


reference_template = _ScatterTemplate("""
// Scatter (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
Scatter_${type_suffix}(${data_in}, ${indices}, ${updates}, ${data_out}, ${ndim},
    (int32_t[]){${', '.join(str(s) for s in data_shape)}},
    (int32_t[]){${', '.join(str(s) for s in indices_shape)}},
    ${axis}, ${reduction_c}
);
END_SINGLE_CORE
""")
