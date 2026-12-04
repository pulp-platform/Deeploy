# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer
from Deeploy.TilingExtension.AsyncDma import AsyncDma, BlockingDmaFromAsyncDmaAdapter, DmaDirection, Future, \
    PerTensorWaitingStrategy


class GAP9L3DmaFuture(Future):

    _init_template = NodeTemplate("pi_cl_ram_req_t ${name} = {0};")

    _deinit_template = NodeTemplate("")

    _alloc_template = NodeTemplate("")

    _wait_template = NodeTemplate("""
    if (${name}.size != 0) {
        pi_cl_ram_copy_wait(&${name});
    }""")


class GAP9L3Dma(AsyncDma):

    _transfer_templates = {
        2:
            NodeTemplate(
                "pi_cl_ram_copy_2d(get_ram_ptr(), ${ext}, ${loc}, ${transfer_size}, ${stride}, ${length}, ${ext2loc}, &${future});"
            )
    }
    _waiting_strategy = PerTensorWaitingStrategy(GAP9L3DmaFuture)

    def __init__(self, transfer_templates: dict[int, NodeTemplate] = _transfer_templates) -> None:
        super().__init__(transfer_templates)

    def check_transfer(self, ctxt: NetworkContext, external_buffer: VariableBuffer, local_buffer: VariableBuffer,
                       shape: tuple[int, ...], stride_ext: tuple[int, ...], stride_loc: tuple[int, ...],
                       direction: DmaDirection) -> None:
        super().check_transfer(ctxt, external_buffer, local_buffer, shape, stride_ext, stride_loc, direction)
        assert stride_ext[-1] == 1, \
            "GAP9 RAM API requires contiguous transfers of the innermost dimension for external memory"
        assert stride_loc[0] == shape[1] and stride_loc[1] == 1, \
            f"GAP9 RAM API requires contiguous transfers for local memory. Received local shape: {shape}, stride: {stride_loc}"

    def transfer_op_repr(self, external_buffer: VariableBuffer, local_buffer: VariableBuffer, shape: tuple[int, ...],
                         stride_ext: tuple[int, ...], stride_loc: tuple[int, ...], direction: DmaDirection,
                         future: Future) -> OperatorRepresentation:
        op_repr = super().transfer_op_repr(external_buffer, local_buffer, shape, stride_ext, stride_loc, direction,
                                           future)
        op_repr.update({
            "ext2loc": 1 if direction == "ExternalToLocal" else 0,
            "transfer_size": math.prod(shape),
            "length": shape[1],
            "stride": stride_ext[0],
        })
        return op_repr


# Blocking adapter for L3 DMA (used in GAP9 L3 tiling)
gap9_l3_dma_hack = BlockingDmaFromAsyncDmaAdapter(GAP9L3Dma())
