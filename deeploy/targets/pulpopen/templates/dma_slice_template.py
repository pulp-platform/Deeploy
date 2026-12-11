# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation
from deeploy.targets.pulpopen.data_types import PULPStructDataTypes


class _SliceTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        assert ctxt.lookup(op_repr['data_in'])._memoryLevel in ["L2", "L1"], "input data needs to be on-chip!"
        assert ctxt.lookup(op_repr['data_out'])._memoryLevel in ["L2", "L1"], "output data needs to be on-chip!"
        assert ctxt.lookup(op_repr['data_in'])._memoryLevel != ctxt.lookup(
            op_repr['data_out'])._memoryLevel, "Can't move on same memory level with Cluster DMA!"

        buffer_list = []

        def _down_sample(starts, ends, axes, steps, data_in_shape, idx) -> bool:
            return steps[idx] != 1 or starts[idx] > 0 or ends[idx] < data_in_shape[axes[idx]]

        # Immediate-ify start
        starts_buffer = ctxt.lookup(op_repr['starts'])
        axes_buffer = ctxt.lookup(op_repr['axes'])
        ends_buffer = ctxt.lookup(op_repr['ends'])
        steps_buffer = ctxt.lookup(op_repr['steps'])

        starts_buffer._deploy = False
        axes_buffer._deploy = False
        ends_buffer._deploy = False
        steps_buffer._deploy = False

        op_repr['starts'] = starts_buffer.values
        op_repr['ends'] = ends_buffer.values
        op_repr['axes'] = axes_buffer.values
        op_repr['steps'] = steps_buffer.values

        op_repr['data_in_size'] = np.prod(op_repr['data_in_shape'])

        data_in_shape = op_repr['data_in_shape']
        data_in_size = op_repr['data_in_size']
        axes = op_repr['axes']
        starts = op_repr['starts']
        ends = op_repr['ends']
        steps = op_repr['steps']

        dim_steps = []
        dim_steps.append(data_in_size // data_in_shape[0])
        for dim in data_in_shape[1:]:
            dim_steps.append(dim_steps[-1] // dim)

        number_of_1d_copies = 1
        number_of_2d_copies = 1
        stride_1d = 0
        stride_2d = 0

        num_copies = []
        strides = []
        down_sample = []

        switch_idx = 0

        for i in range(len(axes)):
            num_copies.append(ends[i] - starts[i])
            strides.append(dim_steps[axes[i]])
            down_sample.append(_down_sample(starts, ends, axes, steps, data_in_shape, i))

        for idx, switch in enumerate(down_sample):
            if switch == True:
                switch_idx = idx
                break
            switch_idx = axes[idx] + 1

        op_repr["offset"] = starts[switch_idx] * dim_steps[axes[switch_idx]]

        op_repr['numberIterations'] = np.prod(data_in_shape[:axes[switch_idx]])

        input_offset = dim_steps[axes[switch_idx]] * data_in_shape[axes[switch_idx]]
        output_offset = int(input_offset * ((ends[switch_idx] - starts[switch_idx]) / data_in_shape[axes[switch_idx]]))
        consecutive_copies = output_offset
        transfer_size1d = consecutive_copies * op_repr['data_in_type'].referenced_type.type_width // 8

        if ctxt.lookup(op_repr['data_in'])._memoryLevel == "L2":
            # Target address:
            ext = op_repr['data_in']
            # Source address:
            loc = op_repr['data_out']
            _dir = 1
            op_repr["extOffset"] = input_offset
            op_repr["locOffset"] = output_offset
        else:
            # Target address:
            ext = op_repr['data_out']
            # Source address:
            loc = op_repr['data_in']
            _dir = 0
            op_repr["locOffset"] = input_offset
            op_repr["extOffset"] = output_offset

        op_repr["dir"] = _dir

        length_2d_copy = number_of_1d_copies * transfer_size1d
        mchan_flags = _dir + 0x2 + 0x8
        if number_of_1d_copies > 1 or number_of_2d_copies > 1:
            mchan_flags += 0x4
        mchan_cmd = length_2d_copy + (mchan_flags << 17)

        buffer_list += [
            ctxt.hoist_struct(
                {
                    "ext": ext,
                    "loc": loc,
                    "hwc_to_chw": 0,
                    "stride_2d": stride_2d,
                    "number_of_2d_copies": number_of_2d_copies,
                    "stride_1d": stride_1d,
                    "number_of_1d_copies": number_of_1d_copies,
                    "length_1d_copy": transfer_size1d,
                    "mchan_cmd": mchan_cmd,
                    "dir": _dir,
                    "tid": 0
                }, op_repr['nodeName'] + "_stateReference", PULPStructDataTypes.DMA_copy)
        ]

        op_repr['stateReference'] = op_repr['nodeName'] + "_stateReference"

        return ctxt, op_repr, buffer_list


reference_template = _SliceTemplate("""
// Slice (Name: ${nodeName}, Op: ${nodeOp})
// data_in : ${data_in_shape}
// data_out : ${data_out_shape}
% if dir == 1:
${stateReference}.ext += ${offset};
% else:
${stateReference}.loc += ${offset};
% endif
for(int j=0;j<${numberIterations};j++){
dory_dma_memcpy_async(&${stateReference});
${stateReference}.ext += ${extOffset};
${stateReference}.loc += ${locOffset};
}
""")
