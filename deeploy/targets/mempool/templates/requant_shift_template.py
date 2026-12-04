# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _RequantShiftTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])
        # operatorRepresentation['input_offset'] = (data_in._signed == 0) * operatorRepresentation['n_levels']//2
        # operatorRepresentation['output_offset'] = -(data_out._signed == 0) * operatorRepresentation['n_levels']//2
        op_repr['input_offset'] = (data_in._signed == 0) * int(data_in.n_levels / 2)
        op_repr['output_offset'] = -(data_out._signed == 0) * op_repr['n_levels'] // 2

        op_repr['output_min'] = -(op_repr['n_levels'] // 2)
        op_repr['output_max'] = (op_repr['n_levels'] // 2) - 1

        return ctxt, op_repr, []


mempool_parallel_template = _RequantShiftTemplate("""
<%
if isinstance(log2D, int):
    log2Dstring = log2D
else:
    log2Dstring = "*"+log2D
%>

// RequantShift Parallel (Name: ${nodeName}, Op: ${nodeOp})
mempool_barrier(numThreads);
% if channels_first:
    %if output_min==-128 and output_max==127 and data_in_type.referenced_type.type_width==32 and data_out_type.referenced_type.type_width==8 and size%4==0:
        RequantShift_unrolled_1x4_parallel_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_NCHW(
            ${data_in},
            ${size},
            ${mul},
            ${add},
            ${data_out},
            ${log2Dstring},
            ${channel_width},
            ${input_offset},
            ${output_offset},
            1,
            core_id,
            numThreads);
    %else:
        RequantShift_parallel_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_NCHW(
            ${data_in},
            ${size},
            ${mul},
            ${add},
            ${data_out},
            ${log2Dstring},
            ${channel_width},
            ${input_offset},
            ${output_offset},
            ${output_min},
            ${output_max},
            1,
            core_id,
            numThreads);
    %endif
% else:
    RequantShift_parallel_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_NHWC(
        ${data_in},
        ${size},
        ${mul}, ${add},
        ${data_out},
        ${log2Dstring},
        ${channels},
        ${input_offset},
        ${output_offset},
        ${output_min},
        ${output_max},
        1,
        core_id,
        numThreads
    );
%endif
mempool_barrier(numThreads);
""")
