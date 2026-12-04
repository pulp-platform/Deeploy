# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _SliceTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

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

        return ctxt, op_repr, []


reference_template = _SliceTemplate("""
// Slice (Name: ${nodeName}, Op: ${nodeOp})
<%
dimSteps = []
dimSteps.append(data_in_size//data_in_shape[0])
for dim in data_in_shape[1:]:
     dimSteps.append(dimSteps[-1]//dim)
%>
<%
transferSize = dimSteps[int(axes[-1])]
%>
<%
if int(axes[0]) > 0:
    preAxes = list(range(int(axes[0])))
else:
    preAxes = []
%>

${data_out_type.referenced_type.type_name}* ref_${data_out} = ${data_out};
% for axis in (list(preAxes) + list(axes)):
uint32_t ${data_out}_offset_${axis} = 0;
% endfor

% for axis, axisLen in zip(preAxes, list(data_in_shape)):
for(uint32_t i_${axis} = 0; i_${axis} < ${axisLen}; i_${axis}++){
% if axis == 0:
${data_out}_offset_0 =  ${dimSteps[axis]} * i_${axis};
% else:
${data_out}_offset_${axis} =  ${data_out}_offset_${axis-1} + ${dimSteps[axis]} * i_${axis};
% endif
% endfor
% for axis, start, end, step in zip(axes, starts, ends, steps):
for(uint32_t i_${axis} = ${start}; i_${axis} < ${end}; i_${axis} += ${step}){
% if axis == 0:
${data_out}_offset_0 =  ${dimSteps[axis]} * i_${axis};
% else:
${data_out}_offset_${axis} =  ${data_out}_offset_${axis-1} + ${dimSteps[axis]} * i_${axis};
% endif
% endfor
memcpy(ref_${data_out}, ${data_in} + ${data_out}_offset_${axis}, ${transferSize* data_out_type.referenced_type.type_width//8});
ref_${data_out} += ${transferSize};
% for axis in range(int(axes[-1])+1):
}
% endfor
""")
