# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Runtime-sequence pass that configures shim DMA for L3 ↔ L1 transfers.

Given an :class:`MLIRExecutionBlock` whose device-phase passes have already
populated ``fifoMap``, ``numElements``, and ``runtimeSequenceArgs``, this
pass emits ``aiex_d.dma_configure_task_for`` / ``dma_start_task`` /
``dma_await_task`` / ``dma_free_task`` operations directly into the current
``@aiex_d.runtime_sequence`` insertion point.

The pass is operator-agnostic — it iterates over the FIFO map and
runtime-sequence arguments to configure DMA for every input and output
tensor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aie.ir as ir
from aie.dialects import aie as aie_d
from aie.dialects import aiex as aiex_d

from Deeploy.MLIRAIETypes import MLIRCodeTransformationPass, MLIRExecutionBlock

if TYPE_CHECKING:
    from Deeploy.DeeployTypes import NetworkContext


class MLIRRuntimeSequencePass(MLIRCodeTransformationPass):
    """Emit DMA configuration inside a ``runtime_sequence`` block.

    Parameters
    ----------
    inputTensorKeys : list of str
        Keys in ``operatorRepresentation`` that name input tensors.
    outputTensorKeys : list of str
        Keys that name output tensors.
    """

    def __init__(self, input_tensor_keys: list, output_tensor_keys: list) -> None:
        self.input_tensor_keys = input_tensor_keys
        self.output_tensor_keys = output_tensor_keys

    def apply(self, ctxt: NetworkContext, mlir_block: MLIRExecutionBlock,
              name: str) -> tuple[NetworkContext, MLIRExecutionBlock]:
        num_elements = mlir_block.num_elements
        seq_args = mlir_block.runtime_sequence_args

        dims = [
            aie_d.bd_dim_layout(size = 1, stride = 0),
            aie_d.bd_dim_layout(size = 1, stride = 0),
            aie_d.bd_dim_layout(size = 1, stride = 0),
            aie_d.bd_dim_layout(size = num_elements, stride = 1),
        ]

        # Build ordered list of (fifoName, seqArg, isOutput)
        transfers = []
        all_keys = self.input_tensor_keys + self.output_tensor_keys
        for idx, key in enumerate(all_keys):
            fifo_name = mlir_block.fifo_map[key]
            is_output = key in self.output_tensor_keys
            transfers.append((fifo_name, seq_args[idx], is_output))

        input_tasks = []
        output_tasks = []

        for fifo_name, seq_arg, is_output in transfers:
            if is_output:
                task = aiex_d.dma_configure_task_for(fifo_name, issue_token = True)
            else:
                task = aiex_d.dma_configure_task_for(fifo_name)
            block = task.body.blocks.append()
            with ir.InsertionPoint(block):
                aie_d.dma_bd(seq_arg, offset = 0, len = num_elements, dimensions = dims, burst_length = 0)
                aie_d.end()
            aiex_d.dma_start_task(task)

            if is_output:
                output_tasks.append(task)
            else:
                input_tasks.append(task)

        # Await output tasks, then free input tasks
        for task in output_tasks:
            aiex_d.dma_await_task(task)
        for task in input_tasks + output_tasks:
            aiex_d.dma_free_task(task)

        return ctxt, mlir_block
