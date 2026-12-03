# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy.deeploy_types import ConstantBuffer, NetworkContext, NodeTemplate, OperatorRepresentation


class _RQGemmTemplate(NodeTemplate, OperatorRepresentation):

    def __init__(self, template_str):
        super().__init__(template_str)

    def align_to_context(self, ctxt: NetworkContext, op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict]:

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        c = ctxt.lookup(op_repr['C'])
        y = ctxt.lookup(op_repr['data_out'])
        op_repr['A_offset'] = (a._signed == 0) * int(a.n_levels / 2)
        op_repr['B_offset'] = (b._signed == 0) * int(b.n_levels / 2)
        op_repr['C_offset'] = -(c._signed == 0) * int(c.n_levels / 2)
        op_repr['Y_offset'] = -(y._signed == 0) * int(y.n_levels / 2)

        op_repr['output_min'] = -(op_repr['n_levels'] // 2)
        op_repr['output_max'] = (op_repr['n_levels'] // 2) - 1

        mul = ctxt.lookup(op_repr['mul'])
        # WIESEP: Per element and per column quantization is not supported for RQGemm

        if len(mul.shape) == 1:
            op_repr['perRowQuant'] = 0
        else:
            op_repr['perRowQuant'] = int(mul.shape[-2] != 1)

        return ctxt, op_repr, []

    def hoist_transient_buffers(self, ctxt: NetworkContext,
                                op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Allocate buffer in L1 if original data lives in L2 to speed up the calculation,
        # by first transferring it to L2 with the DMA.

        a = ctxt.lookup(op_repr['A'])
        b = ctxt.lookup(op_repr['B'])
        c = ctxt.lookup(op_repr['C'])

        names = []
        size = op_repr['M'] * op_repr['N'] * (a._type.referenced_type.type_width // 8)
        name = op_repr['nodeName'] + f"_buffer_A"
        op_repr['ctxtBuffer_A_size'] = size
        if isinstance(a, ConstantBuffer):
            buffer_name = ctxt.hoist_transient_buffer(name, size)
            names += [buffer_name]
            op_repr['ctxtBuffer_A'] = buffer_name
        else:
            op_repr['ctxtBuffer_A'] = op_repr['A']

        size = op_repr['N'] * op_repr['O'] * (b._type.referenced_type.type_width // 8)
        name = op_repr['nodeName'] + f"_buffer_B"
        op_repr['ctxtBuffer_B_size'] = size
        if isinstance(b, ConstantBuffer):
            buffer_name = ctxt.hoist_transient_buffer(name, size)
            names += [buffer_name]
            op_repr['ctxtBuffer_B'] = buffer_name
        else:
            op_repr['ctxtBuffer_B'] = op_repr['B']

        size = op_repr['M'] * op_repr['O'] * (c._type.referenced_type.type_width // 8)
        name = op_repr['nodeName'] + f"_buffer_C"
        op_repr['ctxtBuffer_C_size'] = size
        if isinstance(c, ConstantBuffer):
            buffer_name = ctxt.hoist_transient_buffer(name, size)
            names += [buffer_name]
            op_repr['ctxtBuffer_C'] = buffer_name
        else:
            op_repr['ctxtBuffer_C'] = op_repr['C']

        return ctxt, op_repr, names


mempool_parallel_template = _RQGemmTemplate("""
<%
if isinstance(log2D, int):
    log2Dstring = log2D
else:
    log2Dstring = "*"+log2D
%>

// RQGEMM Parallel (Name: ${nodeName}, Op: ${nodeOp})
mempool_barrier(numThreads);

%if ctxtBuffer_A != A:
// Fast copy data from L2 to L1
BEGIN_SINGLE_CORE
    #if USE_DMA
        dma_memcpy_blocking(${ctxtBuffer_A}, ${A}, ${ctxtBuffer_A_size});
    #else
        memcpy(${ctxtBuffer_A}, ${A}, ${ctxtBuffer_A_size});
    #endif
END_SINGLE_CORE
%endif

%if ctxtBuffer_B != B:
// Fast copy data from L2 to L1
BEGIN_SINGLE_CORE
    #if USE_DMA
        dma_memcpy_blocking(${ctxtBuffer_B}, ${B}, ${ctxtBuffer_B_size});
    #else
        memcpy(${ctxtBuffer_B}, ${B}, ${ctxtBuffer_B_size});
    #endif
END_SINGLE_CORE
%endif

%if ctxtBuffer_C != C:
// Fast copy data from L2 to L1
BEGIN_SINGLE_CORE
    #if USE_DMA
        dma_memcpy_blocking(${ctxtBuffer_C}, ${C}, ${ctxtBuffer_C_size});
    #else
        memcpy(${ctxtBuffer_C}, ${C}, ${ctxtBuffer_C_size});
    #endif
END_SINGLE_CORE
%endif

%if ctxtBuffer_A != A or ctxtBuffer_B != B or ctxtBuffer_C != C:
    mempool_barrier(numThreads);
%endif

${A_type.type_name} ref_${data_out}_${A} = ${ctxtBuffer_A};
${B_type.type_name} ref_${data_out}_${B} = ${ctxtBuffer_B};
${C_type.type_name} ref_${data_out}_${C} = ${ctxtBuffer_C};
${data_out_type.type_name} ref_${data_out}_${data_out} = ${data_out};

for(uint32_t i=0;i<${batch};i++){
%if M%4==0 and N%4==0 and O%4==0:
    RQGemm_offset_unrolled_2x2_parallel_s${A_type.referenced_type.type_width}(
        ref_${data_out}_${A},
        ref_${data_out}_${B},
        ref_${data_out}_${C},
        ref_${data_out}_${data_out},
        ${M},
        ${N},
        ${O},
        ${alpha},
        ${beta},
        ${transA},
        ${transB},
        ${mul},
        ${add},
        ${log2Dstring},
        1,
        ${perRowQuant},
        ${A_offset},
        ${B_offset},
        ${C_offset},
        ${Y_offset},
        core_id,
        numThreads
    );
%else:
    RQGemm_parallel_s${A_type.referenced_type.type_width}(
        ref_${data_out}_${A},
        ref_${data_out}_${B},
        ref_${data_out}_${C},
        ref_${data_out}_${data_out},
        ${M},
        ${N},
        ${O},
        ${alpha},
        ${beta},
        ${transA},
        ${transB},
        ${mul},
        ${add},
        ${log2Dstring},
        1,
        ${perRowQuant},
        ${A_offset},
        ${B_offset},
        ${C_offset},
        ${Y_offset},
        ${output_min},
        ${output_max},
        core_id,
        numThreads
    );
%endif

    ref_${data_out}_${A} += ${M} * ${N};
    ref_${data_out}_${B} += ${N} * ${O};
    ref_${data_out}_${data_out} += ${M} * ${O};
}
mempool_barrier(numThreads);
""")
