# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _GroupNormTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        data_in = ctxt.lookup(op_repr['data_in'])
        op_repr['type_width'] = data_in._type.referenced_type.type_width
        return ctxt, op_repr, []


reference_template = _GroupNormTemplate("""
// Group Normalization (Name: ${nodeName}, Op: ${nodeOp})
GroupNormalization_fp${type_width}_fp${type_width}(
    ${data_in}, ${data_out}, ${scale}, ${bias},
    ${batch_size}, ${num_channels}, ${spatial}, ${num_groups}, ${epsilon});
""")
