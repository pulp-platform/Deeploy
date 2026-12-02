# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math

from Deeploy.DeeployTypes import NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer
from Deeploy.TilingExtension.AsyncDma import AsyncDma, DirectionWaitingStrategy, DmaDirection, Future


class MchanTransferFuture(Future):
    _init_template = NodeTemplate("int ${name} = -1;")

    _deinit_template = NodeTemplate("")

    _alloc_template = NodeTemplate("${name} = mchan_transfer_get_id();")

    _wait_template = NodeTemplate("""
        if (${name} >= 0) {
            mchan_transfer_wait(${name});
            mchan_transfer_free(${name});
        }
        """)


class GAP9MchanDma(AsyncDma):

    _transfer_templates = {
        1:
            NodeTemplate(
                "{ mchan_transfer_t __mchan_tmp = { .cmd = ${cmd}, .size = ${size}, .loc = ${loc}, .ext = ${ext} }; mchan_transfer_push_1d(__mchan_tmp); }"
            ),
        2:
            NodeTemplate(
                "{ mchan_transfer_t __mchan_tmp = { .cmd = ${cmd}, .size = ${size}, .loc = ${loc}, .ext = ${ext}, .ext_size_1d = ${size_1d}, .ext_stride_1d = ${stride_2d} }; mchan_transfer_push_2d(__mchan_tmp); }"
            ),
    }
    _waiting_strategy = DirectionWaitingStrategy(MchanTransferFuture, "transfer")

    def __init__(self, transfer_templates: dict[int, NodeTemplate] = _transfer_templates) -> None:
        super().__init__(transfer_templates)

    def check_transfer(self, ctxt: NetworkContext, external_buffer: VariableBuffer, local_buffer: VariableBuffer,
                       shape: tuple[int, ...], stride_ext: tuple[int, ...], stride_loc: tuple[int, ...],
                       direction: DmaDirection) -> None:
        super().check_transfer(ctxt, external_buffer, local_buffer, shape, stride_ext, stride_loc, direction)

        transfer_rank = len(shape)
        # MCHAN v7 requires contiguous transfers for innermost dimension in external memory
        assert stride_ext[
            -1] == 1, "GAP9 MCHAN supports only contiguous transfers of the innermost dimension for external memory"

        # Local memory (TCDM) must also be contiguous
        if transfer_rank == 1:
            assert stride_loc[0] == 1, "GAP9 MCHAN supports only contiguous transfers for local memory"
        else:
            assert stride_loc[0] == shape[1] and stride_loc[
                1] == 1, "GAP9 MCHAN supports only contiguous transfers for local memory"

    def transfer_op_repr(self, external_buffer: VariableBuffer, local_buffer: VariableBuffer, shape: tuple[int, ...],
                         stride_ext: tuple[int, ...], stride_loc: tuple[int, ...], direction: DmaDirection,
                         future: Future) -> OperatorRepresentation:
        op_repr = super().transfer_op_repr(external_buffer, local_buffer, shape, stride_ext, stride_loc, direction,
                                           future)

        transfer_rank = len(shape)

        # Build MCHAN command using flags from mchan.h
        # We construct the cmd value in Python and let the C code use the macros
        mchan_flags = 0
        mchan_flags += (1 << 0) if direction == "ExternalToLocal" else 0  # direction
        mchan_flags += (1 << 1)  # increment addresses
        mchan_flags += (1 << 2) if transfer_rank == 2 else 0  # 2d transfer
        mchan_flags += (1 << 3)  # event enable

        mchan_transfer_size = math.prod(shape)
        mchan_transfer_size_bits = math.ceil(math.log2(mchan_transfer_size)) if mchan_transfer_size > 0 else 0
        assert mchan_transfer_size_bits <= 17, (
            "The transfer size is not representable with 17 bits. "
            f"Received transfer size {mchan_transfer_size} that requires {mchan_transfer_size_bits} bits")

        # cmd = (flags << 17) + size, matching PULPOpen MchanDma pattern
        op_repr["cmd"] = (mchan_flags << 17) + mchan_transfer_size
        op_repr["size"] = mchan_transfer_size

        if transfer_rank == 2:
            op_repr["size_1d"] = shape[1]
            op_repr["stride_2d"] = stride_ext[0]

        return op_repr
