# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Device-phase pass that emits the AIE core block with tiling loops.

This pass constructs the structural MLIR around the compute kernel:

1. Opens an ``@aie_d.core`` block linked to the kernel object file.
2. Opens an infinite outer ``scf.for`` loop (streaming).
3. Opens an inner ``scf.for`` tiling loop (``numTiles`` iterations).
4. Acquires input/output ObjectFifo elements.
5. Builds a modified ``operatorRepresentation`` where tensor keys
   (e.g. ``data_in_1``) are replaced with the acquired MLIR memref
   values and ``size`` is replaced with the tile size — mirroring
   how ``TilingVariableReplacement`` rewrites buffer names for C
   backends.
6. Calls ``template.emit(modifiedOpRepr)`` — the template only emits
   its ``func_d.call`` using values from ``operatorRepresentation``.
7. Releases all FIFO elements and closes loops.

The pass is operator-agnostic: it only needs the tensor key lists and
reads everything else from the :class:`MLIRExecutionBlock` populated by
prior passes (e.g. :class:`MLIRObjectFifoPass`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from aie.dialects import aie as aie_d
from aie.dialects import scf as scf_d

from Deeploy.MLIRAIETypes import MLIRCodeTransformationPass, MLIRExecutionBlock

if TYPE_CHECKING:
    from Deeploy.DeeployTypes import NetworkContext


class MLIRComputeCorePass(MLIRCodeTransformationPass):
    """Emit ``@aie_d.core`` with tiling loops and FIFO acquire/release.

    The template stored on ``mlirBlock.template`` is called inside the
    inner loop with a *modified* ``operatorRepresentation`` whose tensor
    entries point to acquired MLIR memref values instead of buffer name
    strings.

    Parameters
    ----------
    inputTensorKeys : list of str
        Keys in ``operatorRepresentation`` that name input tensors.
    outputTensorKeys : list of str
        Keys that name output tensors.
    """

    def __init__(self, input_tensor_keys: list[str], output_tensor_keys: list[str]) -> None:
        self.input_tensor_keys = input_tensor_keys
        self.output_tensor_keys = output_tensor_keys

    def apply(self, ctxt: NetworkContext, mlir_block: MLIRExecutionBlock,
              name: str) -> tuple[NetworkContext, MLIRExecutionBlock]:
        compute_tile = mlir_block.compute_tile
        tile_size = mlir_block.tile_size
        num_tiles = mlir_block.num_tiles
        op_repr = mlir_block.op_repr
        template = mlir_block.template

        # Use the first tensor's type as representative tile memref type
        first_key = self.input_tensor_keys[0]
        tile_ty = mlir_block.fifo_types[first_key]

        @aie_d.core(compute_tile)
        def _core():
            subview_ty = aie_d.ObjectFifoSubviewType.get(tile_ty)
            for _ in scf_d.for_(0, 0x7FFFFFFFFFFFFFFF, 1):
                for _ in scf_d.for_(0, num_tiles, 1):
                    # Acquire all input FIFO elements
                    acquired_elements = {}
                    for key in self.input_tensor_keys:
                        fifo_name = mlir_block.fifo_map[key]
                        acq = aie_d.objectfifo_acquire(subview_ty, aie_d.ObjectFifoPort.Consume, fifo_name, 1)
                        acquired_elements[key] = aie_d.objectfifo_subview_access(tile_ty, acq, 0)

                    # Acquire all output FIFO elements
                    for key in self.output_tensor_keys:
                        fifo_name = mlir_block.fifo_map[key]
                        acq = aie_d.objectfifo_acquire(subview_ty, aie_d.ObjectFifoPort.Produce, fifo_name, 1)
                        acquired_elements[key] = aie_d.objectfifo_subview_access(tile_ty, acq, 0)

                    # Build modified opRepr: replace tensor names with MLIR
                    # values, replace size with tile size.  This mirrors the
                    # C backend's TilingVariableReplacement pass.
                    modified_op_repr = {**op_repr, 'size': tile_size, **acquired_elements}

                    # Call the template — it only emits func_d.call()
                    template.emit(modified_op_repr)

                    # Release all inputs
                    for key in self.input_tensor_keys:
                        aie_d.objectfifo_release(aie_d.ObjectFifoPort.Consume, mlir_block.fifo_map[key], 1)
                    # Release all outputs
                    for key in self.output_tensor_keys:
                        aie_d.objectfifo_release(aie_d.ObjectFifoPort.Produce, mlir_block.fifo_map[key], 1)

                    scf_d.yield_([])
                scf_d.yield_([])

        return ctxt, mlir_block
