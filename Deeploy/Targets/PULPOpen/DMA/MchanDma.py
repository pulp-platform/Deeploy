# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer
from Deeploy.TilingExtension.AsyncDma import AsyncDma, DirectionWaitingStrategy, DmaDirection, Future


class MchanChannelFuture(Future):

    _init_template = NodeTemplate("uint32_t ${name} = (uint32_t) -1;")

    _deinit_template = NodeTemplate("")

    _alloc_template = NodeTemplate("${name} = mchan_channel_alloc();")

    _wait_template = NodeTemplate("""
if (${name} <= MCHAN_CHANNEL_ID_MAX) {
    mchan_channel_wait(${name});
    mchan_channel_free(${name});
}
""")


class MchanDma(AsyncDma):

    _transfer_templates = {
        1: NodeTemplate("mchan_transfer_1d(${cmd}, ${loc}, ${ext});"),
        2: NodeTemplate("mchan_transfer_2d_ext_strided(${cmd}, ${loc}, ${ext}, ${size_1d}, ${stride_2d});"),
    }
    _waiting_strategy = DirectionWaitingStrategy(MchanChannelFuture, "channel")

    def __init__(self, transfer_templates: dict[int, NodeTemplate] = _transfer_templates) -> None:
        super().__init__(transfer_templates)

    def check_transfer(self, ctxt: NetworkContext, external_buffer: VariableBuffer, local_buffer: VariableBuffer,
                       shape: tuple[int, ...], stride_ext: tuple[int, ...], stride_loc: tuple[int, ...],
                       direction: DmaDirection) -> None:
        super().check_transfer(ctxt, external_buffer, local_buffer, shape, stride_ext, stride_loc, direction)

        transfer_rank = len(shape)
        assert stride_ext[
            -1] == 1, "Mchan supports only contigous transfers of the innermost dimension for external memory"
        if transfer_rank == 1:
            assert stride_loc[0] == 1, "Mchan supports only contigous transfers for local memory"
        else:
            assert stride_loc[0] == shape[1] and stride_loc[
                1] == 1, "Mchan supports only contigous transfers for local memory"

    def transfer_op_repr(self, external_buffer: VariableBuffer, local_buffer: VariableBuffer, shape: tuple[int, ...],
                         stride_ext: tuple[int, ...], stride_loc: tuple[int, ...], direction: DmaDirection,
                         future: Future) -> OperatorRepresentation:
        op_repr = super().transfer_op_repr(external_buffer, local_buffer, shape, stride_ext, stride_loc, direction,
                                           future)

        transfer_rank = len(shape)

        mchan_flags = 0
        mchan_flags += (1 << 0) if direction == "ExternalToLocal" else 0  # direction
        mchan_flags += (1 << 1)  # increment addresses
        mchan_flags += (1 << 2) if transfer_rank == 2 else 0  # 2d transfer
        mchan_flags += (1 << 3)  # event enable

        mchan_transfer_size = math.prod(shape)
        mchan_transfer_size_bits = math.ceil(math.log2(mchan_transfer_size))
        assert mchan_transfer_size_bits <= 17, (
            "The transfer size is not representable with 17 bits. "
            f"Received transfer size {mchan_transfer_size} that requires {mchan_transfer_size_bits}")

        op_repr["cmd"] = (mchan_flags << 17) + mchan_transfer_size

        if transfer_rank == 2:
            op_repr["size_1d"] = shape[1]
            op_repr["stride_2d"] = stride_ext[0]

        return op_repr
