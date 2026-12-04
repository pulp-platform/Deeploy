# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _iSoftmaxTemplate(NodeTemplate):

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
            op_repr['output_offset'] = -(data_out._signed == 0) * int(data_in.n_levels / 2)

        return ctxt, op_repr, []


reference_template = _iSoftmaxTemplate("""
// iSoftmax (Name: ${nodeName}, Op: ${nodeOp})
SINGLE_CORE Softmax_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}(${data_in}, ${data_out}, ${size}, ${lastDimLength}, ${coeffA}, ${coeffB}, ${coeffC}, ${log2}, ${n_levels});
""")
