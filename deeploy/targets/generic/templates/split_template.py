# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _SplitTemplate(NodeTemplate):

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        # The chunk lengths are already encoded in the output shapes, so the
        # 'split' input is only needed at parse time and never deployed.
        # (inspired by ReshapeTemplate)
        if 'split' in op_repr.keys():
            split_buffer = ctxt.lookup(op_repr['split'])
            split_buffer._deploy = False
            split_buffer._live = False

        data_in = ctxt.lookup(op_repr['data_in'])
        axis: int = op_repr['axis']
        input_shape: tuple[int, ...] = tuple(data_in.shape)
        type_size: int = data_in._type.referenced_type.type_width // 8
        num_outputs: int = op_repr['num_outputs']

        # Along the split axis every chunk is contiguous, so one iteration per
        # element of the preceding dimensions is enough to cover the tensor.
        inner_size = int(np.prod(input_shape[axis + 1:])) * type_size
        op_repr['iterations'] = int(np.prod(input_shape[:axis]))
        op_repr['stride'] = int(np.prod(input_shape[axis:])) * type_size

        chunk_bytes = []
        chunk_offsets = []
        offset = 0
        for idx in range(num_outputs):
            data_out = ctxt.lookup(op_repr[f'data_out_{idx}'])
            num_bytes = data_out.shape[axis] * inner_size
            chunk_bytes.append(num_bytes)
            chunk_offsets.append(offset)
            offset += num_bytes

        assert offset == op_repr['stride'], \
            f"Split chunks cover {offset} bytes, but the split axis spans {op_repr['stride']} bytes!"

        op_repr['chunk_bytes'] = chunk_bytes
        op_repr['chunk_offsets'] = chunk_offsets

        return ctxt, op_repr, []


reference_template = _SplitTemplate("""
// Split (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE
for (uint32_t i = 0; i < ${iterations}; i++) {
% for idx in range(num_outputs):
memcpy((char*) ${pageargs['data_out_' + str(idx)]} + i * ${chunk_bytes[idx]},
       (char*) ${data_in} + i * ${stride} + ${chunk_offsets[idx]},
       ${chunk_bytes[idx]});
% endfor
}
END_SINGLE_CORE
""")
