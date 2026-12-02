# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Literal

from Deeploy.CommonExtensions.OptimizationPasses.TopologyOptimizationPasses.LoweringOptimizationPasses import \
    _invert_permutation, _permute, _permute_hyper_rectangle
from Deeploy.DeeployTypes import NetworkContext, OperatorRepresentation
from Deeploy.Targets.PULPOpen.DataTypes import PULPStructDataTypes
from Deeploy.TilingExtension.TilingCodegen import HyperRectangle, minimize_rectangle


def _transposed_dma_strides(ctxt: NetworkContext, rect: HyperRectangle, direction: Literal["ToL1", "FromL1"],
                            perm: list[int], l1_name: str, l2_name: str) -> tuple[HyperRectangle, list[int], list[int]]:
    _inv_perm = _invert_permutation(perm)
    in_rect = _permute_hyper_rectangle(rect, _inv_perm)

    max_transfer_dims = tuple(in_rect.dims[idx] if idx == perm_idx else 1 for idx, perm_idx in enumerate(perm))
    max_transfer_rect = HyperRectangle(in_rect.offset, max_transfer_dims)

    reference_buffer = copy.copy(ctxt.lookup(l2_name))
    reference_buffer.shape = _permute(reference_buffer.shape, _inv_perm)
    min_rect, reference_shape = minimize_rectangle(max_transfer_rect, reference_buffer.shape)

    dropped_idx = [
        idx for idx in range(len(perm))
        if (reference_buffer.shape[idx] == 1 or reference_buffer.shape[idx] == max_transfer_rect.dims[idx])
    ]

    _new_perm = []
    for p in perm:
        if p not in dropped_idx:
            _new_perm.append(p)

    new_perm = []
    for p in _new_perm:
        sub = sum([p > idx for idx in dropped_idx])
        new_perm.append(p - sub)

    strides = [1]
    for dim in reversed(reference_shape[1:]):
        strides.insert(0, strides[0] * dim)

    perm_strides = [strides[idx] for idx in new_perm]
    fixed_perm_strides = []
    max_stride = 0
    remainder_strides = []
    for stride in reversed(perm_strides):
        if stride < max_stride:
            remainder_strides.append(stride)
            continue
        max_stride = max(stride, max_stride)
        fixed_perm_strides.insert(0, stride)

    return min_rect, fixed_perm_strides, remainder_strides


def all_num_transfers(ctxt: NetworkContext, op_repr: OperatorRepresentation,
                      load_schedule: list[dict[str, HyperRectangle]], direction: Literal["ToL1",
                                                                                         "FromL1"]) -> list[list[int]]:

    all_num_transfer: list[list[int]] = []

    for step_idx, load_step in enumerate(load_schedule):
        for idx, (key, rectangle) in enumerate(load_step.items()):
            perm_name = f"in{idx}_perm"
            external_ptr = ctxt.lookup(ctxt.lookup(op_repr[key])._reference_name)
            internal_ptr = ctxt.lookup(op_repr[key])

            tensor_name = key
            node_name = op_repr['nodeName']

            if perm_name in op_repr and direction == "ToL1":
                perm = op_repr[perm_name]
                _, _, num_transfers = generate_transposed_dma_struct(ctxt, rectangle, direction, perm,
                                                                     internal_ptr.name, external_ptr.name)

                all_num_transfer.append(num_transfers)

    return all_num_transfer


def generate_transposed_dma_struct(ctxt: NetworkContext, rectangle: HyperRectangle,
                                   direction: Literal["ToL1", "FromL1"], perm: list[int], l1_name: str,
                                   l2_name: str) -> tuple[PULPStructDataTypes.DMA_copy, list[int], list[int]]:

    #rect, referenceRect = minimizeRectangleDims(maxTransferRect, referenceBuffer)
    reference_buffer = ctxt.lookup(l2_name)

    _inv_perm = _invert_permutation(perm)

    contiguous_dims = [perm_idx == range_idx for perm_idx, range_idx in zip(perm, range(len(perm)))]
    work_list = []

    for idx, dim in enumerate(contiguous_dims):
        if dim:
            work_list.append(rectangle.dims[idx])
        else:
            work_list.append(1)

    max_transfer_rect = copy.copy(rectangle)
    max_transfer_rect.dims = tuple(work_list)

    dropped_idx = [
        idx for idx in range(len(perm))
        if (reference_buffer.shape[idx] == 1 or reference_buffer.shape[idx] == max_transfer_rect.dims[idx])
    ]

    perm_offset = [rectangle.offset[idx] for idx, dims in enumerate(rectangle.dims) if (idx not in dropped_idx)]
    perm_dims = [dims for idx, dims in enumerate(rectangle.dims) if (idx not in dropped_idx)]

    rect = HyperRectangle(offset = perm_offset, dims = perm_dims)
    min_rect, fixed_perm_strides, remainder_strides = _transposed_dma_strides(ctxt, rectangle, direction, perm, l1_name,
                                                                              l2_name)

    assert len(fixed_perm_strides) <= 2, "PULP: Only 2D transfers are supported!"

    if direction == "ToL1":
        _dir = 1
    else:
        _dir = 0

    length_1d_copy = min_rect.dims[-1] * (reference_buffer._type.referenced_type.type_width // 8)

    if len(fixed_perm_strides) >= 1:
        number_of_1d_copies = rect.dims[-1]
        stride_1d = fixed_perm_strides[-1] * (reference_buffer._type.referenced_type.type_width // 8)

    else:
        number_of_1d_copies = 1
        stride_1d = 0

    if len(fixed_perm_strides) >= 2:
        number_of_2d_copies = rect.dims[-2]
        stride_2d = fixed_perm_strides[-2] * (reference_buffer._type.referenced_type.type_width // 8)
    else:
        number_of_2d_copies = 1
        stride_2d = 0

    struct = PULPStructDataTypes.DMA_copy(
        {
            "ext": reference_buffer.name,
            "loc": l1_name,
            "hwc_to_chw": 0,
            "stride_2d": stride_2d,
            "number_of_2d_copies": number_of_2d_copies,
            "stride_1d": stride_1d,
            "number_of_1d_copies": number_of_1d_copies,
            "length_1d_copy": length_1d_copy,
            "dir": _dir,
            "tid": 0
        }, ctxt)

    return struct, remainder_strides, rect.dims[:-len(fixed_perm_strides)]
