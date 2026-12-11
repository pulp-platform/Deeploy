# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import NodeTemplate

reference_template = NodeTemplate("""
void ${nodeName}_closure(void* {nodeName}_args){
${nodeName}_args_t* args = (${nodeName}_args_t*) {nodeName}_args;
% for argName, argType in closureStructArgs.items():
${argType.type_name} ${argName} = args->${argName};
% endfor
${functionCall}
}
""")
