# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _UniformRequantShiftTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        data_in = ctxt.lookup(op_repr['data_in'])
        data_out = ctxt.lookup(op_repr['data_out'])

        op_repr["signedI"] = data_in._type.referenced_type.type_min < 0
        op_repr["signedO"] = data_out._type.referenced_type.type_min < 0

        op_repr['input_offset'] = 0
        if hasattr(data_in, "_signed") and hasattr(data_in, "n_levels"):
            op_repr['input_offset'] = (data_in._signed == 0) * int(data_in.n_levels / 2)
        op_repr['output_offset'] = 0
        if hasattr(data_out, "_signed") and hasattr(data_out, "n_levels"):
            op_repr['output_offset'] = -(data_out._signed == 0) * op_repr['n_levels'] // 2

        if op_repr["signed"]:
            op_repr['output_min'] = -(op_repr['n_levels'] // 2)
            op_repr['output_max'] = (op_repr['n_levels'] // 2) - 1
        else:
            op_repr['output_min'] = 0
            op_repr['output_max'] = op_repr['n_levels'] - 1

        op_repr['mul_immediate'] = ctxt.lookup(op_repr['mul']).values.flatten()[0]
        op_repr['add_immediate'] = ctxt.lookup(op_repr['add']).values.flatten()[0]

        # JUNGVI: Don't tile the mul and add tensors in case of uniform requantization
        mul_buffer = ctxt.lookup(op_repr['mul'])
        add_buffer = ctxt.lookup(op_repr['add'])
        mul_buffer._deploy = False
        add_buffer._deploy = False

        return ctxt, op_repr, []


reference_template = _UniformRequantShiftTemplate("""
<%
if isinstance(log2D, int):
    log2Dstring = log2D
else:
    log2Dstring = "*"+log2D

inSignage = "s" if signedI else "u"
outSignage = "s" if signedO else "u"
mul_int_immediate = int(mul_immediate)
add_int_immediate = int(add_immediate)
%>

// UniformRequantShift (Name: ${nodeName}, Op: ${nodeOp})
UniformRequantShift_${inSignage}${data_in_type.referenced_type.type_width}_${outSignage}${data_out_type.referenced_type.type_width}(${data_in}, ${size}, ${mul_int_immediate}, ${add_int_immediate}, ${data_out}, ${log2Dstring}, ${channel_width}, 0, 0 , ${output_min}, ${output_max}, 1);
""")
