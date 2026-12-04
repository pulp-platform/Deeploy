# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer


class _ReshapeTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        # SCHEREMO: Selectively mark 'indices' dead, since we don't need them
        if 'indices' in op_repr.keys():
            ctxt.global_objects[op_repr['indices']]._deploy = False
            ctxt.global_objects[op_repr['indices']]._live = False

        # Same for "shape"
        if "shape" in op_repr.keys():
            ctxt.global_objects[op_repr["shape"]]._deploy = False
            ctxt.global_objects[op_repr["shape"]]._live = False

        buffer_in = ctxt.lookup(op_repr['data_in'])
        assert isinstance(buffer_in, VariableBuffer)
        buffer_out = ctxt.lookup(op_repr['data_out'])
        assert isinstance(buffer_out, VariableBuffer)

        # Link aliases to each buffer
        buffer_in.aliases.add(buffer_out.name)
        buffer_out.aliases.add(buffer_in.name)
        # Directed storage parent for tiling / dealiasBuffer
        buffer_out.alias_of.add(buffer_in.name)

        return ctxt, op_repr, []


reference_template = _ReshapeTemplate("""
// Reshape (Name: ${nodeName}, Op: ${nodeOp})
${data_out} = ${data_in};
""")
