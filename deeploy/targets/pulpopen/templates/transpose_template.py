# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import CopyableTemplate, NetworkContext, NodeTemplate, OperatorRepresentation

_tile_header = NodeTemplate("""
const uint32_t coreId = pi_core_id();

% for i in range(numDims):
uint16_t dimLen_${i} = <%text>${</%text>${dimLenPtr[i]}<%text>}</%text>;\n
% endfor
""")

_tile_for_loop = NodeTemplate("""
const uint32_t baseChunk = dimLen_${i} / NUM_CORES;
const uint32_t leftover = dimLen_${i} - baseChunk * NUM_CORES;
const uint32_t offset = baseChunk * coreId + (coreId < leftover ? coreId : leftover);
const uint32_t chunk = coreId < leftover ? baseChunk + 1 : baseChunk;
for(uint32_t i_${i} = offset; i_${i} < offset + chunk; i_${i}++ ) {
""")

_for_loop = NodeTemplate("""
for(uint32_t i_${i} = 0; i_${i} < dimLen_${i} ; i_${i}++){
""")


class PULPTransposeTemplate(NodeTemplate):

    def __init__(self, template_str: str):
        self._indirect_template = CopyableTemplate(template_str)
        self.sub_templates = {}
        self.sub_template_generators = {}

    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, dict, list[str]]:
        # Layout (index strings + parallelDim) is computed in TransposeParser.
        # Here we only emit the per-dim loops and the tiling header.
        perm = op_repr['perm']
        parallel_dim = op_repr['parallelDim']

        f_rep = op_repr.copy()

        for_loops = []
        dim_len_ptrs = []
        for idx, i in enumerate(perm):
            dim_len_ptrs.append(f"dimLen_{idx}")
            if idx != parallel_dim:
                for_loops.append(_for_loop.generate({"i": i, "dimLenPtr": f"dimLen_{i}"}))
            else:
                for_loops.append(_tile_for_loop.generate({"i": i, "dimLenPtr": f"dimLen_{i}"}))

        f_rep['forLoops'] = for_loops
        f_rep['tileHeader'] = _tile_header.generate({"numDims": len(perm), "dimLenPtr": dim_len_ptrs})

        self.template = CopyableTemplate(self._indirect_template.render(**f_rep))

        return ctxt, op_repr, []


reference_template = PULPTransposeTemplate("""
// Transpose ${data_in_shape} -> ${data_out_shape} (Name: ${nodeName}, Op: ${nodeOp})
${tileHeader}
// RW: GCC Segmentation fault
${data_in_type.referenced_type.type_name} (*src)${shapeStr} = (${data_in_type.referenced_type.type_name} (*)${shapeStr})<%text>${data_in}</%text>;
${data_in_type.referenced_type.type_name} (*dst)${outShapeStr} = (${data_in_type.referenced_type.type_name} (*)${outShapeStr})<%text>${data_out}</%text>;
% for idx, i in enumerate(perm):
${forLoops[idx]}
% endfor
dst${outAccessStr} = src${accessStr};
% for idx, i in enumerate(perm):
}
% endfor
""")
