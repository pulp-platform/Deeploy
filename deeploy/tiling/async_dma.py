# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import math
from abc import ABC, abstractmethod
from typing import Literal

from deeploy.ir.context import CodeSnippet, NetworkContext, NodeTemplate, OperatorRepresentation, VariableBuffer, \
    _ReferenceBuffer
from deeploy.tiling.tiling_codegen import pad_shape, pad_stride

DmaDirection = Literal["ExternalToLocal", "LocalToExternal"]


class DmaFuture:

    _init_template: NodeTemplate
    _alloc_template: NodeTemplate
    _deinit_template: NodeTemplate
    _wait_template: NodeTemplate

    def __init__(self, name: str):
        self.name = name

    def _op_repr(self) -> OperatorRepresentation:
        return {"name": self.name}

    def init(self) -> CodeSnippet:
        return CodeSnippet(self._init_template, self._op_repr())

    def alloc(self) -> CodeSnippet:
        return CodeSnippet(self._alloc_template, self._op_repr())

    def deinit(self) -> CodeSnippet:
        return CodeSnippet(self._deinit_template, self._op_repr())

    def wait(self) -> CodeSnippet:
        return CodeSnippet(self._wait_template, self._op_repr())


class AsyncDmaWaitingStrategy(ABC):

    def __init__(self, future_cls: type[DmaFuture]) -> None:
        self.future_cls = future_cls

    @abstractmethod
    def get_future(self, tensor_name: str, direction: DmaDirection) -> DmaFuture:
        pass


class PerTensorWaitingStrategy(AsyncDmaWaitingStrategy):

    def __init__(self, future_cls: type[DmaFuture]) -> None:
        super().__init__(future_cls)
        # map (tensorName, direction) -> Future instance so the same Future
        # object is returned for repeated requests for the same tensor/direction
        self._futures: dict[tuple[str, DmaDirection], DmaFuture] = {}

    def get_future(self, tensor_name: str, direction: DmaDirection) -> DmaFuture:
        key = (tensor_name, direction)
        if key not in self._futures:
            # include direction in the future name to avoid accidental name
            # collisions between directions for the same tensor
            future_name = f"{tensor_name}_{direction}"
            self._futures[key] = self.future_cls(future_name)
        return self._futures[key]


class DirectionWaitingStrategy(AsyncDmaWaitingStrategy):

    def __init__(self, future_cls: type[DmaFuture], async_group_name: str) -> None:
        super().__init__(future_cls)
        self.async_group_name = async_group_name
        self.async_group_futures = {
            "ExternalToLocal": future_cls(async_group_name + "_input"),
            "LocalToExternal": future_cls(async_group_name + "_output")
        }

    def get_future(self, tensor_name: str, direction: DmaDirection) -> DmaFuture:
        _ = tensor_name
        return self.async_group_futures[direction]


class BarrierWaitingStrategy(AsyncDmaWaitingStrategy):

    def __init__(self, future_cls: type[DmaFuture], barrier_name: str) -> None:
        super().__init__(future_cls)
        self.barrier = future_cls(barrier_name)

    def get_future(self, tensor_name: str, direction: DmaDirection) -> DmaFuture:
        _ = tensor_name, direction
        return self.barrier


class AsyncDma(ABC):

    _waiting_strategy: AsyncDmaWaitingStrategy

    def __init__(self, transfer_templates: dict[int, NodeTemplate]) -> None:
        self._transfer_templates = transfer_templates

    def get_future(self, tensor_name: str, direction: DmaDirection) -> DmaFuture:
        return self._waiting_strategy.get_future(tensor_name, direction)

    def supported_transfer_ranks(self) -> set[int]:
        return set(self._transfer_templates.keys())

    def check_transfer(self, ctxt: NetworkContext, external_buffer: VariableBuffer, local_buffer: VariableBuffer,
                       shape: tuple[int, ...], stride_ext: tuple[int, ...], stride_loc: tuple[int, ...],
                       direction: DmaDirection) -> None:
        transfer_rank = len(shape)
        assert transfer_rank == len(stride_loc) and transfer_rank == len(
            stride_ext), f"The shape and stride rank should match"
        assert transfer_rank in self.supported_transfer_ranks(
        ), f"Unsupported transfer rank {transfer_rank}. Supported ranks are {self.supported_transfer_ranks()}"

    @abstractmethod
    def transfer_op_repr(self, external_buffer: VariableBuffer, local_buffer: VariableBuffer, shape: tuple[int, ...],
                         stride_ext: tuple[int, ...], stride_loc: tuple[int, ...], direction: DmaDirection,
                         future: DmaFuture) -> OperatorRepresentation:
        return {"loc": local_buffer.name, "ext": external_buffer.name, "future": future.name}

    def transfer(self, ctxt: NetworkContext, external_buffer: VariableBuffer, local_buffer: VariableBuffer,
                 shape: tuple[int, ...], stride_ext: tuple[int, ...], stride_loc: tuple[int, ...],
                 direction: DmaDirection, future: DmaFuture) -> list[CodeSnippet]:
        self.check_transfer(ctxt, external_buffer, local_buffer, shape, stride_ext, stride_loc, direction)
        op_repr = self.transfer_op_repr(external_buffer, local_buffer, shape, stride_ext, stride_loc, direction, future)
        template = self._transfer_templates[len(shape)]
        return [CodeSnippet(template, op_repr)]


class EmptyFuture(DmaFuture):

    _init_template = NodeTemplate("")
    _alloc_template = NodeTemplate("")
    _deinit_template = NodeTemplate("")
    _wait_template = NodeTemplate("")


class BlockingDmaFromAsyncDmaAdapter(AsyncDma):

    _waiting_strategy = PerTensorWaitingStrategy(EmptyFuture)

    def __init__(self, dma: AsyncDma) -> None:
        self.dma = dma

    @property
    def _transfer_templates(self) -> dict[int, NodeTemplate]:
        return self.dma._transfer_templates

    def get_future(self, tensor_name: str, direction: DmaDirection) -> DmaFuture:
        return self.dma.get_future(tensor_name, direction)

    def transfer_op_repr(self, external_buffer: VariableBuffer, local_buffer: VariableBuffer, shape: tuple[int, ...],
                         stride_ext: tuple[int, ...], stride_loc: tuple[int, ...], direction: DmaDirection,
                         future: DmaFuture) -> OperatorRepresentation:
        return self.dma.transfer_op_repr(external_buffer, local_buffer, shape, stride_ext, stride_loc, direction,
                                         future)

    def transfer(self, ctxt: NetworkContext, external_buffer: VariableBuffer, local_buffer: VariableBuffer,
                 shape: tuple[int, ...], stride_ext: tuple[int, ...], stride_loc: tuple[int, ...],
                 direction: DmaDirection, future: DmaFuture) -> list[CodeSnippet]:
        call_stack = []
        dma_code = self.dma.transfer(ctxt, external_buffer, local_buffer, shape, stride_ext, stride_loc, direction,
                                     future)
        call_stack.append(future.alloc())
        call_stack.extend(dma_code)
        call_stack.append(future.wait())
        return call_stack


class AnydimAsyncDmaTransferAdapter:

    class NestedForLoopOpenTemplate(NodeTemplate):

        def __init__(self, depth: int):
            template_str = ""
            for level in range(depth):
                iter = f"i_{level}"
                template_str += f"for (uint32_t {iter} = 0; {iter} < ${{end_{level}}}; {iter}++) {{"
            super().__init__(template_str)

    class NestedForLoopCloseTemplate(NodeTemplate):

        def __init__(self, depth: int):
            template_str = ""
            for _ in range(depth):
                template_str += "}"
            super().__init__(template_str)

    class OffsetCalculationTemplate(NodeTemplate):

        def __init__(self, name: str, depth: int):
            template_str = f"const uint32_t {name} = "
            for i in range(depth):
                template_str += f"i_{i} * ${{stride_{i}}}"
                if i < depth - 1:
                    template_str += " + "
            template_str += ";"
            super().__init__(template_str)

    offset_ptr_template = NodeTemplate("void * const ${resultPtr} = (void *)((char *)${basePtr} + ${offset});")

    def __init__(self, dma: AsyncDma) -> None:
        self.dma = dma

    def get_future(self, tensor_name: str, direction: DmaDirection) -> DmaFuture:
        return self.dma.get_future(tensor_name, direction)

    def nearest_supported_transfer_rank(self, transfer_rank: int) -> int:
        sorted_ranks = sorted(self.dma.supported_transfer_ranks())

        # Find nearest smaller
        for rank in reversed(sorted_ranks):
            if rank <= transfer_rank:
                return rank

        # All supported ranks are bigger so return the smallest one
        return sorted_ranks[0]

    def transfer(self,
                 ctxt: NetworkContext,
                 external_buffer: VariableBuffer,
                 local_buffer: VariableBuffer,
                 shape: tuple[int, ...],
                 stride_ext: tuple[int, ...],
                 stride_loc: tuple[int, ...],
                 direction: DmaDirection,
                 future: DmaFuture,
                 stride_ext_pad: int = 0) -> list[CodeSnippet]:
        transfer_rank = len(shape)
        kernel_rank = self.nearest_supported_transfer_rank(transfer_rank)

        if kernel_rank < transfer_rank:
            nested_loop_depth = transfer_rank - kernel_rank

            nested_loop_op_repr = {f"end_{level}": shape[level] for level in range(nested_loop_depth)}
            loc_offset_calculation_op_repr = {f"stride_{level}": stride_loc[level] for level in range(nested_loop_depth)}
            ext_offset_calculation_op_repr = {f"stride_{level}": stride_ext[level] for level in range(nested_loop_depth)}

            call_stack = []
            call_stack.append(CodeSnippet(self.NestedForLoopOpenTemplate(nested_loop_depth), nested_loop_op_repr))
            call_stack.append(
                CodeSnippet(self.OffsetCalculationTemplate("ext_offset", nested_loop_depth),
                            ext_offset_calculation_op_repr))
            call_stack.append(
                CodeSnippet(self.OffsetCalculationTemplate("loc_offset", nested_loop_depth),
                            loc_offset_calculation_op_repr))

            local_buffer_offseted = _ReferenceBuffer("local_buffer_offsetted", local_buffer)
            local_buffer_offseted._memoryLevel = local_buffer._memoryLevel
            call_stack.append(
                CodeSnippet(self.offset_ptr_template, {
                    "resultPtr": "local_buffer_offsetted",
                    "basePtr": local_buffer.name,
                    "offset": "loc_offset"
                }))

            external_buffer_offseted = _ReferenceBuffer("external_buffer_offsetted", external_buffer)
            external_buffer_offseted._memoryLevel = external_buffer._memoryLevel
            call_stack.append(
                CodeSnippet(self.offset_ptr_template, {
                    "resultPtr": external_buffer_offseted.name,
                    "basePtr": external_buffer.name,
                    "offset": "ext_offset"
                }))

            dma_code = self.dma.transfer(ctxt, external_buffer_offseted, local_buffer_offseted, shape[-kernel_rank:],
                                         stride_ext[-kernel_rank:], stride_loc[-kernel_rank:], direction, future)

            call_stack.extend(dma_code)
            call_stack.append(CodeSnippet(self.NestedForLoopCloseTemplate(nested_loop_depth), {}))
            return call_stack
        elif kernel_rank == transfer_rank:
            return self.dma.transfer(ctxt, external_buffer, local_buffer, shape, stride_ext, stride_loc, direction,
                                     future)
        else:
            return self.dma.transfer(ctxt, external_buffer, local_buffer, pad_shape(shape, kernel_rank),
                                     pad_stride(stride_ext, kernel_rank, stride_ext_pad),
                                     pad_stride(stride_loc, kernel_rank, math.prod(shape)), direction, future)
