# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""XDNA2 deployer — generates mlir-aie MLIR using ``aie.dialects``.

Unlike other Deeploy deployers that generate C code via Mako templates,
this deployer constructs an ``mlir.ir.Module`` with AIE dialect operations
and returns the verified MLIR text.

MLIR generation is split into two phases orchestrated by
:class:`MLIRCodeTransformation`:

1. **Device phase** — inside ``@aie_d.device(npu2)``: for each operator,
   run ``device_passes`` (ObjectFifo creation, external-kernel
   declaration) then call ``template.emit()`` (compute core only).
2. **Runtime-sequence phase** — inside ``@aiex_d.runtime_sequence``:
   for each operator, run ``runtime_sequence_passes`` (DMA configuration).
"""

from __future__ import annotations

from collections.abc import Callable

import aie.ir as ir
import onnx_graphsurgeon as gs
from aie.dialects import aie as aie_d
from aie.dialects import aiex as aiex_d
from aie.extras.context import mlir_mod_ctx

from Deeploy.AbstractDataTypes import Pointer
from Deeploy.CommonExtensions.NetworkDeployers.SignPropDeployer import SignPropDeployer
from Deeploy.DeeployTypes import DeploymentPlatform, TopologyOptimizer
from Deeploy.Logging import DEFAULT_LOGGER as log
from Deeploy.MLIRAIETypes import MLIRCodeTransformation, MLIRExecutionBlock, MLIRNodeTemplate


class XDNA2Deployer(SignPropDeployer):
    """Deployer for the XDNA2 (AIE2p) platform.

    Generates an mlir-aie MLIR module via two-phase code transformation:

    * **Device phase**: ``MLIRObjectFifoPass`` creates ObjectFifos and
      declares external kernels; the bound ``MLIRNodeTemplate`` emits
      the compute core.
    * **Runtime-sequence phase**: ``MLIRRuntimeSequencePass`` configures
      shim DMA for L3 ↔ L1 transfers.

    The module is verified via MLIR's built-in verifier before being
    returned as a string.
    """

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable = lambda x: x,
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = False,
                 deeploy_state_dir: str = "DeeployStateDir",
                 input_offsets: dict[str, int] | None = None):
        super().__init__(
            graph,
            deployment_platform,
            input_types,
            lowering_optimizer,
            scheduler,
            name,
            default_channels_first = default_channels_first,
            deeploy_state_dir = deeploy_state_dir,
            input_offsets = input_offsets if input_offsets is not None else {},
        )

    # ------------------------------------------------------------------
    # MLIR generation
    # ------------------------------------------------------------------

    def generate_mlir(self) -> str:
        """Generate an mlir-aie MLIR module for the prepared graph.

        Iterates over bound layers in two phases:

        1. **Device phase** — for each node, creates an
           :class:`MLIRExecutionBlock`, runs device-phase code-
           transformation passes (ObjectFifo creation, kernel
           declaration), then calls ``template.emit()`` (compute core).
        2. **Runtime-sequence phase** — opens an
           ``@aiex_d.runtime_sequence`` block, sets
           ``runtime_sequence_args`` on each block, then runs
           runtime-sequence passes (DMA configuration).

        Returns
        -------
        str
            Verified MLIR module string.
        """
        assert self.prepared, "XDNA2Deployer.generateMLIR() called before prepare()"

        # Collect per-node info from the bound layers
        nodes = []
        for node_name, layer in self.layer_binding.items():
            mapper = layer.mapper
            binder = mapper.binder
            template = binder.template
            op_repr = mapper.parser.op_repr
            code_transformer = binder.code_transformer

            # Tiling constraint from the midend solver (may be None)
            execution_block = binder.execution_block
            tiling_constraint = getattr(execution_block, 'pattern_memory_constraint', None)

            if not isinstance(template, MLIRNodeTemplate):
                raise RuntimeError(f"Node '{node_name}' has no MLIRNodeTemplate — "
                                   f"only BF16 Add is supported in this release.")
            if not isinstance(code_transformer, MLIRCodeTransformation):
                raise RuntimeError(f"Node '{node_name}' uses a non-MLIR CodeTransformation — "
                                   f"expected MLIRCodeTransformation, got {type(code_transformer).__name__}.")

            nodes.append({
                'nodeName': node_name,
                'template': template,
                'opRepr': op_repr,
                'codeTransformer': code_transformer,
                'tilingConstraint': tiling_constraint,
            })

        if not nodes:
            raise RuntimeError("No bound layers found — cannot generate MLIR.")

        # Build the MLIR module
        mlir_blocks = []

        with mlir_mod_ctx() as ctx:

            @aie_d.device(aie_d.AIEDevice.npu2)
            def _device():
                compute_tile = aie_d.tile(0, 2)  # TODO: generalize to full array
                shim_tile = aie_d.tile(0, 0)

                # === Device phase ===
                for node in nodes:
                    # Create MLIRExecutionBlock with deployer-level state
                    eb = MLIRExecutionBlock(compute_tile = compute_tile, shim_tile = shim_tile)
                    eb.op_repr = node['opRepr']
                    eb.pattern_memory_constraint = node['tilingConstraint']
                    eb.template = node['template']

                    log.info(f"[XDNA2] Device phase for '{node['nodeName']}'" +
                             (" (tiled)" if node['tilingConstraint'] else ""))

                    # Run device-phase passes:
                    #  1. MLIRObjectFifoPass — creates FIFOs, declares kernel
                    #  2. MLIRComputeCorePass — opens core + loops, calls
                    #     template.emit() with acquired FIFO elements in opRepr
                    self.ctxt, eb = node['codeTransformer'].apply_device_passes(self.ctxt, eb, node['nodeName'])

                    mlir_blocks.append((node, eb))

                # === Runtime-sequence phase ===
                # Derive tensor type from the first node's numElements
                _, first_eb = mlir_blocks[0]
                num_elements = first_eb.num_elements
                tensor_ty = ir.MemRefType.get((num_elements,), ir.BF16Type.get())

                @aiex_d.runtime_sequence(tensor_ty, tensor_ty, tensor_ty)
                def _seq(*args):
                    for node, eb in mlir_blocks:
                        eb.runtime_sequence_args = list(args)
                        log.info(f"[XDNA2] Runtime-sequence phase for '{node['nodeName']}'")
                        self.ctxt, eb = node['codeTransformer'].apply_runtime_sequence_passes(
                            self.ctxt, eb, node['nodeName'])

            module = ctx.module
            assert module.operation.verify(), \
                "[XDNA2] Generated MLIR module failed verification"

        mlir_str = str(module)
        log.info(f"[XDNA2] MLIR module generated ({len(mlir_str)} bytes)")
        return mlir_str
