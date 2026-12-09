# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from deeploy import CopyableTemplate, NetworkContext, NodeTemplate, OperatorRepresentation

# Two-stage header: <%text>${</%text> escapes produce ${dimLen_N} template variables
# that survive the first render and get resolved during the second render
# (by operatorRepresentation in untiled mode, or TilingVariableReplacement in tiled mode)
_tile_header = NodeTemplate("""
const uint32_t _core_idx = snrt_cluster_core_idx();
const uint32_t _core_num = snrt_cluster_compute_core_num();

% for i in range(numDims):
uint32_t dimLen_${i} = <%text>${</%text>${dimLenPtr[i]}<%text>}</%text>;
% endfor
""")

_tile_for_loop = NodeTemplate("""
const uint32_t _baseChunk_${i} = dimLen_${i} / _core_num;
const uint32_t _leftover_${i} = dimLen_${i} - _baseChunk_${i} * _core_num;
const uint32_t _offset_${i} = _baseChunk_${i} * _core_idx + (_core_idx < _leftover_${i} ? _core_idx : _leftover_${i});
const uint32_t _chunk_${i} = _core_idx < _leftover_${i} ? _baseChunk_${i} + 1 : _baseChunk_${i};
for(uint32_t i_${i} = _offset_${i}; i_${i} < _offset_${i} + _chunk_${i}; i_${i}++) {
""")

_for_loop = NodeTemplate("""
for(uint32_t i_${i} = 0; i_${i} < dimLen_${i}; i_${i}++) {
""")


class SnitchTransposeTemplate(NodeTemplate):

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
                for_loops.append(_for_loop.generate({"i": i}))
            else:
                for_loops.append(_tile_for_loop.generate({"i": i}))

        f_rep['forLoops'] = for_loops
        f_rep['tileHeader'] = _tile_header.generate({"numDims": len(perm), "dimLenPtr": dim_len_ptrs})

        self.template = CopyableTemplate(self._indirect_template.render(**f_rep))

        return ctxt, op_repr, []


reference_template = SnitchTransposeTemplate("""
// Transpose ${data_in_shape} -> ${data_out_shape} (Name: ${nodeName}, Op: ${nodeOp})
${tileHeader}
% for idx, i in enumerate(perm):
${forLoops[idx]}
% endfor
((${data_in_type.referenced_type.type_name} (*)${outShapeStr})<%text>${data_out}</%text>)${outAccessStr} = ((${data_in_type.referenced_type.type_name} (*)${shapeStr})<%text>${data_in}</%text>)${accessStr};
% for idx, i in enumerate(perm):
}
% endfor
""")
