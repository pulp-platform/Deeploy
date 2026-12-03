# SPDX-FileCopyrightText: 2024 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _iRMSNormTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        return ctxt, op_repr, []


reference_template = _iRMSNormTemplate("""
// iRMSnorm (Name: ${nodeName}, Op: ${nodeOp})
iRMSnorm_s${data_in_type.referenced_type.type_width}_s${data_out_type.referenced_type.type_width}_plp(${data_in}, ${data_out}, ${weight}, ${inputSize}, ${NormalizedAxesSize}, ${log2D});
""")
