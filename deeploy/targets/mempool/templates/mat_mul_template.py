# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import NetworkContext, NodeTemplate, OperatorRepresentation


class _MatMulTemplate(NodeTemplate):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        data_out = ctxt.lookup(op_repr['data_out'])
        op_repr['A_offset'] = (a._signed == 0) * int(a.n_levels / 2)
        op_repr['B_offset'] = (b._signed == 0) * int(b.n_levels / 2)
        op_repr['offset_output'] = -(data_out._signed == 0) * int(data_out.n_levels / 2)

        # import ipdb; ipdb.set_trace()
        return ctxt, op_repr, []


mempool_parallel_template = _MatMulTemplate("""
// MatMul Parallel (Name: ${nodeName}, Op: ${nodeOp})
mempool_barrier(numThreads);
${A_type.type_name} ref_${data_out}_${A} = ${A};
${B_type.type_name} ref_${data_out}_${B} = ${B};
${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

for(uint32_t i=0;i<${batch};i++){
    MatMul_parallel_s${A_type.referenced_type.type_width}(
        ref_${data_out}_${A},
        ref_${data_out}_${B},
        ref_${data_out}_${data_out},
        ${M},
        ${N},
        ${O},
        ${A_offset}, ${B_offset}, ${offset_output},
        core_id,
        numThreads
    );

    ref_${data_out}_${A} += ${M} * ${N};
    ref_${data_out}_${B} += ${N} * ${O};
    ref_${data_out}_${data_out} += ${M} * ${O};
}
mempool_barrier(numThreads);
""")
