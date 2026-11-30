# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import NodeTemplate

referenceTemplate = NodeTemplate("""
// Float GlobalAveragePool Channel Parallel (Name: ${nodeName}, Op: ${nodeOp})
for (uint32_t n = 0; n < ${batch_size}; ++n) {
    PULP_GlobalAveragePool_fp${data_in_type.referencedType.typeWidth}_fp${data_out_type.referencedType.typeWidth}_HWC(
        ${data_in} + n * ${spatial_size} * ${ch_im_in},
        ${spatial_size}, ${ch_im_in},
        ${data_out} + n * ${ch_im_in}
    );
}
""")
