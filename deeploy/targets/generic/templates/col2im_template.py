# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.abstract_data_types import FloatImmediate
from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


def _type_suffix(ref_type) -> str:
    if issubclass(ref_type, FloatImmediate):
        return f'fp{ref_type.type_width}'
    elif ref_type.signed:
        return f's{ref_type.type_width}'
    else:
        return f'u{ref_type.type_width}'


class _Col2ImTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        op_repr['type_suffix'] = _type_suffix(data_in._type.referenced_type)

        return ctxt, op_repr, []


reference_template = _Col2ImTemplate("""
// Col2Im (Name: ${nodeName}, Op: ${nodeOp})
Col2Im_${type_suffix}(
    ${data_in}, ${data_out},
    ${batch_size}, ${channels}, ${spatial_dims},
    (int32_t[]){${', '.join(str(s) for s in image_shape)}},
    (int32_t[]){${', '.join(str(s) for s in block_shape)}},
    (int32_t[]){${', '.join(str(s) for s in dilations)}},
    (int32_t[]){${', '.join(str(s) for s in pads)}},
    (int32_t[]){${', '.join(str(s) for s in strides)}}
);
""")
