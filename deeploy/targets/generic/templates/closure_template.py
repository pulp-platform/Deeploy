# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NodeTemplate, OperatorRepresentation


class ClosureTemplate(NodeTemplate, OperatorRepresentation):

    def __init__(self, template_str):
        super().__init__(template_str)


reference_template = ClosureTemplate("""
void ${nodeName}_closure(void* {nodeName}_args){
${nodeName}_args_t* args = (${nodeName}_args_t*) {nodeName}_args;
% for argName, argType in closureStructArgs.items():
${argType.type_name} ${argName} = args->${argName};
% endfor
${functionCall}
}
""")
