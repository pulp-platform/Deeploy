# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Device-phase pass that creates ObjectFifos and declares external kernels.

Given an :class:`MLIRExecutionBlock` with ``compute_tile``, ``shim_tile``,
``op_repr``, and (optionally) ``pattern_memory_constraint``,
this pass:

1. Derives ``tile_size`` and ``num_tiles`` (from tiling solver or fallback).
2. Creates one ``aie_d.object_fifo`` per input tensor (shim → compute)
   and one per output tensor (compute → shim), all with depth 2
   (double-buffering).
3. Declares the external kernel via ``aie_d.external_func``.
4. Stores FIFO names, types, and kernel metadata on the block for
   downstream passes and the compute template.

The pass is operator-agnostic — it only needs the tensor names and a
tile-size derivation function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aie.ir as ir
import numpy as np
from aie.dialects import aie as aie_d

from deeploy.mlir_aie_types import MLIRCodeTransformationPass, MLIRExecutionBlock

if TYPE_CHECKING:
    from deeploy.deeploy_types import NetworkContext

MAX_TILE_SIZE = 1024


def _derive_tile_size(num_elements: int, pattern_memory_constraint) -> int:
    """Extract tile size from the tiling solution, or fall back to MAX_TILE_SIZE."""
    tile_size = min(num_elements, MAX_TILE_SIZE)

    if pattern_memory_constraint is not None:
        try:
            node_constraint = pattern_memory_constraint.node_constraints[0]
            output_constraints = node_constraint.output_tensor_memory_constraints
            if output_constraints:
                first_output_name = list(output_constraints.keys())[0]
                tensor_constraint = output_constraints[first_output_name]
                if "L1" in tensor_constraint.memory_constraints:
                    l1_constraint = tensor_constraint.memory_constraints["L1"]
                    if l1_constraint.shape is not None:
                        tile_size = int(np.prod(l1_constraint.shape))
        except (AttributeError, IndexError, KeyError):
            pass

    # Ensure tile_size evenly divides num_elements
    if num_elements % tile_size != 0:
        tile_size = max(d for d in range(1, tile_size + 1) if num_elements % d == 0)

    return tile_size


class MLIRObjectFifoPass(MLIRCodeTransformationPass):
    """Create ObjectFifos and declare the external kernel.

    Parameters
    ----------
    input_tensor_keys : list of str
        Keys in ``op_repr`` that name input tensors
        (e.g. ``['data_in_1', 'data_in_2']``).
    output_tensor_keys : list of str
        Keys that name output tensors (e.g. ``['data_out']``).
    kernel_func_name : str
        Symbol name of the external AIE kernel function.
    kernel_obj_file : str
        Object file to link with the AIE core (e.g. ``"add.o"``).
    kernel_arg_types : callable, optional
        A callable ``(tile_memref_type) -> list[ir.Type]`` that returns
        the kernel's argument types.  Defaults to
        ``[tile_ty, tile_ty, tile_ty, i32]`` (suitable for binary
        elementwise ops).
    fifo_depth : int
        ObjectFifo depth (default 2 for double-buffering).
    """

    def __init__(self,
                 input_tensor_keys: list,
                 output_tensor_keys: list,
                 kernel_func_name: str,
                 kernel_obj_file: str,
                 kernel_arg_types = None,
                 fifo_depth: int = 2) -> None:
        self.input_tensor_keys = input_tensor_keys
        self.output_tensor_keys = output_tensor_keys
        self.kernel_func_name = kernel_func_name
        self.kernel_obj_file = kernel_obj_file
        self._kernel_arg_types = kernel_arg_types
        self.fifo_depth = fifo_depth

    def apply(self, ctxt: NetworkContext, mlir_block: MLIRExecutionBlock,
              name: str) -> tuple[NetworkContext, MLIRExecutionBlock]:
        op_repr = mlir_block.op_repr
        num_elements = int(op_repr['size'])
        tile_size = _derive_tile_size(num_elements, mlir_block.pattern_memory_constraint)
        num_tiles = num_elements // tile_size

        mlir_block.tile_size = tile_size
        mlir_block.num_tiles = num_tiles
        mlir_block.num_elements = num_elements
        mlir_block.kernel_func_name = self.kernel_func_name
        mlir_block.kernel_obj_file = self.kernel_obj_file

        tile_ty = ir.MemRefType.get((tile_size,), ir.BF16Type.get())
        compute_tile = mlir_block.compute_tile
        shim_tile = mlir_block.shim_tile

        # Create input ObjectFifos (shim → compute)
        for idx, key in enumerate(self.input_tensor_keys):
            fifo_name = f"in{idx + 1}_0"
            aie_d.object_fifo(fifo_name, shim_tile, [compute_tile], self.fifo_depth, tile_ty)
            mlir_block.fifo_map[key] = fifo_name
            mlir_block.fifo_types[key] = tile_ty

        # Create output ObjectFifos (compute → shim)
        for idx, key in enumerate(self.output_tensor_keys):
            fifo_name = f"out_{idx}"
            aie_d.object_fifo(fifo_name, compute_tile, [shim_tile], self.fifo_depth, tile_ty)
            mlir_block.fifo_map[key] = fifo_name
            mlir_block.fifo_types[key] = tile_ty

        # Declare external kernel
        i32 = ir.IntegerType.get_signless(32)
        if self._kernel_arg_types is not None:
            arg_types = self._kernel_arg_types(tile_ty)
        else:
            # Default: binary elementwise  (in1, in2, out, size)
            arg_types = [tile_ty, tile_ty, tile_ty, i32]
        aie_d.external_func(self.kernel_func_name, arg_types, link_with = self.kernel_obj_file)

        return ctxt, mlir_block
