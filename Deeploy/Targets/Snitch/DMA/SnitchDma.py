# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer
from Deeploy.TilingExtension.AsyncDma import AsyncDma, DmaDirection, Future, PerTensorWaitingStrategy


class SnitchBarrierFuture(Future):
    _init_template = NodeTemplate("")
    _deinit_template = NodeTemplate("")
    _alloc_template = NodeTemplate("")
    _wait_template = NodeTemplate("if (snrt_is_dm_core()) snrt_dma_wait_all();")


# LMACAN: TODO: Add single transfer waiting
class SnitchFuture(Future):
    _init_template = NodeTemplate("snrt_dma_txid_t ${name} = (snrt_dma_txid_t) -1;")

    _deinit_template = NodeTemplate("")

    _alloc_template = NodeTemplate("")

    _wait_template = NodeTemplate(
        "if ( (${name} != ( (snrt_dma_txid_t) -1) ) && snrt_is_dm_core() ) snrt_dma_wait(${name});")


class SnitchDma(AsyncDma):

    _transfer_templates = {
        2:
            NodeTemplate("""
            if (snrt_is_dm_core()) {
                ${future} = snrt_dma_start_2d(${dest}, ${src}, ${size}, ${stride_dest}, ${stride_src}, ${repeat});
                // WIESEP: Hack as otherwise the last commited DMA transaction ID can never be resolved.
                snrt_dma_start_2d(${dest}, ${dest}, 1, 0, 0, 0);
            }
            """),
    }
    _waiting_strategy = PerTensorWaitingStrategy(SnitchFuture)

    def __init__(self, transfer_templates: dict[int, NodeTemplate] = _transfer_templates) -> None:
        super().__init__(transfer_templates)

    def check_transfer(self, ctxt: NetworkContext, external_buffer: VariableBuffer, local_buffer: VariableBuffer,
                       shape: tuple[int, ...], stride_ext: tuple[int, ...], stride_loc: tuple[int, ...],
                       direction: DmaDirection) -> None:
        super().check_transfer(ctxt, external_buffer, local_buffer, shape, stride_ext, stride_loc, direction)
        assert stride_loc[1] == 1 and stride_ext[1] == 1, f"Supports only contigous transfers in the innermost dimension"

    def transfer_op_repr(self, external_buffer: VariableBuffer, local_buffer: VariableBuffer, shape: tuple[int, ...],
                         stride_ext: tuple[int, ...], stride_loc: tuple[int, ...], direction: DmaDirection,
                         future: Future) -> OperatorRepresentation:
        op_repr: OperatorRepresentation = {
            "dest": local_buffer.name if direction == "ExternalToLocal" else external_buffer.name,
            "src": external_buffer.name if direction == "ExternalToLocal" else local_buffer.name,
            "repeat": shape[0],
            "size": shape[1],
            "stride_dest": stride_loc[0] if direction == "ExternalToLocal" else stride_ext[0],
            "stride_src": stride_ext[0] if direction == "ExternalToLocal" else stride_loc[0],
            "future": future.name
        }
        return op_repr
