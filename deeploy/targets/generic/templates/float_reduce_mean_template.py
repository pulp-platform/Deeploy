# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _FloatReduceMeanTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        op_repr['input_offset'] = 0
        if hasattr(data_in, "_signed") and hasattr(data_in, "n_levels"):
            op_repr['input_offset'] = (data_in._signed == 0) * int(data_in.n_levels / 2)

        op_repr['output_offset'] = 0
        if hasattr(data_out, "_signed") and hasattr(data_out, "n_levels"):
            op_repr['output_offset'] = -(data_out._signed == 0) * int(data_out.n_levels / 2)

        return ctxt, op_repr, []


reference_template = _FloatReduceMeanTemplate("""
## =============== Compute required variables ===============
<%
## Compute the total number of elements being reduced in one axis
reduceLength = 1

for i, axis in enumerate(axes):
    if axis < 0:
        axes[i] += len(data_in_shape)
    reduceLength = reduceLength * data_in_shape[axis]

## Compute the remaining dimensions after reduction
restDims = set(list(range(len(data_in_shape)))).difference(set(axes))

## =============== Prepare shape and access strings ===============
## shapeStr is going to have the [d1][d2]... format
## accessStr is going to have the [i_0][i_1]... format
shapeStr = ''
accessStr = ''

for idx, i in enumerate(data_in_shape[1:]):
    shapeStr += '['+str(i)+']'

for j in range(len(data_in_shape)):
    accessStr += '[i_'+str(j)+']'
%>

## =============== Start of the actual template ===============
## Prepare variables
// ReduceMean (Name: ${nodeName}, Op: ${nodeOp})
BEGIN_SINGLE_CORE

${data_out_type.referenced_type.type_name} ${data_out}_accumulator = 0;
${data_out_type.type_name} dummy_${data_out} = ${data_out};

## Iterate through non-reduced dimensions
% for i in list(restDims):
for(uint32_t i_${i} = 0; i_${i}<${data_in_shape[i]}; i_${i}++) {
% endfor
## Initialize accumulator
${data_out}_accumulator = ${input_offset}*${reduceLength};

## Iterate through reduced dimensions and accumulate
% for i in list(axes):
for(uint32_t i_${i} = 0; i_${i}<${data_in_shape[i]}; i_${i}++) {
% endfor
${data_out}_accumulator += ((${data_in_type.referenced_type.type_name} (*)${shapeStr})${data_in})${accessStr};
% for i in range(len(axes)):
}
% endfor

## Write back the mean value
% if keepdims:
*dummy_${data_out}++ = (${data_out_type.referenced_type.type_name}) (${data_out}_accumulator / ${reduceLength} + ${output_offset});
% else:
*dummy_${data_out}++ = (${data_out_type.referenced_type.type_name}) (${data_out}_accumulator / ${reduceLength});
% endif
% for i in range(len(restDims)):
}
% endfor

END_SINGLE_CORE
""")
