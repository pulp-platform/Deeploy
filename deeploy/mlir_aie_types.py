# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Base classes for MLIR-emitting node templates and code transformations.

This module provides:

* :class:`MLIRNodeTemplate` — a :class:`NodeTemplate` subclass whose
  ``emit()`` method populates an ``mlir.ir.Module`` instead of rendering C.
* :class:`MLIRExecutionBlock` — MLIR-specific execution state replacing the
  C-oriented :class:`ExecutionBlock` (code-snippet deque) with MLIR builder
  state (tile references, ObjectFifo handles, tiling parameters).
* :class:`MLIRCodeTransformationPass` — base class for MLIR code
  transformation passes that operate on an :class:`MLIRExecutionBlock`.
* :class:`MLIRCodeTransformation` — two-phase pass container
  (``device_passes`` + ``runtime_sequence_passes``) that the deployer
  orchestrates inside ``@aie_d.device`` and ``@aiex_d.runtime_sequence``
  regions respectively.

All classes are intentionally dialect-agnostic so that future MLIR-based
backends (NVGPU, Linalg, …) can reuse them.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from deeploy.deeploy_types import NodeTemplate

if TYPE_CHECKING:
    from deeploy.deeploy_types import NetworkContext, OperatorRepresentation

# ======================================================================
# MLIRExecutionBlock
# ======================================================================


class MLIRExecutionBlock:
    """MLIR-specific execution state for a single operator.

    Replaces the C-oriented :class:`ExecutionBlock` (which holds a deque of
    :class:`CodeSnippet` objects) with fields that carry MLIR builder state
    through the code-transformation pipeline.

    Passes populate fields progressively:

    1. The deployer sets ``compute_tile``, ``shim_tile``,
       ``op_repr``, and ``pattern_memory_constraint``.
    2. A device-phase pass (e.g. ``MLIRObjectFifoPass``) fills
       ``fifo_map``, ``fifo_types``, ``tile_size``, ``num_tiles``,
       ``kernel_func_name``, and ``kernel_obj_file``.
    3. The deployer sets ``runtime_sequence_args`` before the runtime-
       sequence phase.
    4. A runtime-sequence pass (e.g. ``MLIRRuntimeSequencePass``) reads
       all of the above to emit DMA configuration.
    """

    def __init__(self, compute_tile: Any = None, shim_tile: Any = None) -> None:
        # MLIR tile references (set by deployer)
        self.compute_tile: Any = compute_tile
        self.shim_tile: Any = shim_tile

        # Operator metadata (set by deployer from parser)
        self.op_repr: OperatorRepresentation = {}

        # Tiling constraint from midend solver (may be None)
        self.pattern_memory_constraint: Any = None

        # Populated by device-phase passes (e.g. MLIRObjectFifoPass)
        self.fifo_map: dict[str, str] = {}  # tensor name → FIFO name
        self.fifo_types: dict[str, Any] = {}  # tensor name → MemRefType
        self.tile_size: int = 0
        self.num_tiles: int = 0
        self.num_elements: int = 0
        self.kernel_func_name: str | None = None
        self.kernel_obj_file: str | None = None

        # The MLIRNodeTemplate for this node (set by deployer, called by
        # MLIRComputeCorePass to emit the kernel call inside the core block)
        self.template: Any | None = None

        # Set by deployer before runtime-sequence phase
        self.runtime_sequence_args: list[Any] = []

        # Input / output tensor name lists (set by deployer from parser)
        self.input_names: list[str] = []
        self.output_names: list[str] = []


# ======================================================================
# MLIRCodeTransformationPass / MLIRCodeTransformation
# ======================================================================


class MLIRCodeTransformationPass:
    """Base class for passes that transform an :class:`MLIRExecutionBlock`.

    Subclasses override :meth:`apply` to read / mutate the block's fields
    and optionally emit MLIR operations into the current insertion point.
    """

    def apply(self, ctxt: NetworkContext, mlir_block: MLIRExecutionBlock,
              name: str) -> tuple[NetworkContext, MLIRExecutionBlock]:
        return ctxt, mlir_block


class MLIRCodeTransformation:
    """Two-phase pass container for MLIR code transformations.

    *device_passes* run inside an ``@aie_d.device(...)`` region (ObjectFifo
    creation, external-kernel declarations, …).

    *runtime_sequence_passes* run inside an ``@aiex_d.runtime_sequence``
    block (DMA configuration, token await, …).

    The deployer calls :meth:`apply_device_passes` and
    :meth:`apply_runtime_sequence_passes` at the appropriate points.
    """

    def __init__(self,
                 device_passes: list[MLIRCodeTransformationPass] | None = None,
                 runtime_sequence_passes: list[MLIRCodeTransformationPass] | None = None) -> None:
        self.device_passes: list[MLIRCodeTransformationPass] = device_passes or []
        self.runtime_sequence_passes: list[MLIRCodeTransformationPass] = runtime_sequence_passes or []

    def apply_device_passes(self, ctxt: NetworkContext, mlir_block: MLIRExecutionBlock,
                            name: str) -> tuple[NetworkContext, MLIRExecutionBlock]:
        for _pass in self.device_passes:
            ctxt, mlir_block = _pass.apply(ctxt, mlir_block, name)
        return ctxt, mlir_block

    def apply_runtime_sequence_passes(self, ctxt: NetworkContext, mlir_block: MLIRExecutionBlock,
                                      name: str) -> tuple[NetworkContext, MLIRExecutionBlock]:
        for _pass in self.runtime_sequence_passes:
            ctxt, mlir_block = _pass.apply(ctxt, mlir_block, name)
        return ctxt, mlir_block


# ======================================================================
# MLIRNodeTemplate
# ======================================================================


class MLIRNodeTemplate(NodeTemplate):
    """NodeTemplate subclass that emits MLIR instead of C code.

    Subclasses must override :meth:`emit` to add dialect operations to an
    ``mlir.ir.Module`` (or region / insertion point provided via *kwargs*).

    ``generate()`` is overridden as a convenience that constructs a
    standalone module, calls :meth:`emit`, and returns the MLIR text.
    The base-class ``align_to_context`` / ``hoist_transient_buffers`` hooks are
    retained and work unchanged.
    """

    def __init__(self):
        # Empty Mako template — no C code is generated.
        super().__init__("")

    # ------------------------------------------------------------------
    # Subclass API
    # ------------------------------------------------------------------

    @abstractmethod
    def emit(self, op_repr: OperatorRepresentation, **kwargs) -> None:
        """Populate an MLIR module with the operations for this node.

        The caller (typically the deployer) sets up an ``mlir.ir.Module``
        with the appropriate device wrapper and passes dialect-specific
        context through *kwargs* (e.g. insertion point, tile references,
        ObjectFifo handles).

        Parameters
        ----------
        op_repr : OperatorRepresentation
            The parser's node representation (buffer names, sizes, types …).
        **kwargs
            Dialect-specific context provided by the deployer.
        """
        ...

    # ------------------------------------------------------------------
    # NodeTemplate overrides
    # ------------------------------------------------------------------

    def generate(self, op_repr = {}, **kwargs) -> str:
        """Generate an MLIR string for this node.

        This default implementation is a thin wrapper: it delegates to
        :meth:`emit`.  Deployers that need to build a single module from
        multiple nodes should call :meth:`emit` directly with the shared
        module context and then stringify the complete module themselves.

        Returns
        -------
        str
            MLIR text (printable module or fragment).
        """
        self.emit(op_repr, **kwargs)
        return ""
