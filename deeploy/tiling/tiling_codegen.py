# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass

import numpy as np

from deeploy.data_types.abstract import Pointer
from deeploy.ir.context import OperatorRepresentation, VariableBuffer
from deeploy.tiling.memory_constraints import MemoryConstraint


@dataclass
class MemoryTransfer():
    """
    Represents a memory transfer operation between two memory levels.

    This dataclass encapsulates the source and destination memory constraints
    for a memory transfer operation in the tiling system, defining where data
    is transferred from and to in the memory hierarchy.

    Attributes
    ----------
    source : MemoryConstraint
        The source memory constraint defining the memory level data is
        transferred from.
    destination : MemoryConstraint
        The destination memory constraint defining the memory level data is
        transferred to.

    Notes
    -----
    This class is used in conjunction with memory hierarchies to define
    data movement patterns during tiled neural network execution.
    """
    source: MemoryConstraint
    destination: MemoryConstraint


@dataclass
class HyperRectangle():
    """
    Represents a multi-dimensional rectangular region in tensor space.

    A HyperRectangle defines a rectangular tile or region within a
    multi-dimensional tensor, specified by its position (offset) and
    dimensions (size) in each axis. This is fundamental for tiled
    processing of tensors where operations are performed on smaller
    rectangular chunks.

    Attributes
    ----------
    offset : Tuple[int, ...]
        Position of the hyperrectangle in feature map space. Each element
        represents the starting index along the corresponding dimension.
    dims : Tuple[int, ...]
        Size of the hyperrectangle along each dimension. Each element
        represents the extent of the rectangle in the corresponding dimension.

    Parameters
    ----------
    offset : Tuple[int, ...]
        Starting position of the rectangle in multi-dimensional space.
    dims : Tuple[int, ...]
        Dimensions/size of the rectangle in multi-dimensional space.

    Raises
    ------
    AssertionError
        If the offset and dims tuples have different lengths.

    Notes
    -----
    The offset and dims must have the same rank (number of dimensions).
    This ensures the hyperrectangle is well-defined in the tensor space.

    Examples
    --------
    >>> rect = HyperRectangle((0, 5), (10, 15))
    >>> # Creates a 2D rectangle starting at (0,5) with size 10x15
    """
    # position of the hyperrectangle in feature map space
    offset: tuple[int, ...]
    # size of the hyperrectangle
    dims: tuple[int, ...]

    def __init__(self, offset: tuple[int, ...], dims: tuple[int, ...]):
        """
        Initialize a HyperRectangle with given offset and dimensions.

        Parameters
        ----------
        offset : Tuple[int, ...]
            Starting position of the rectangle in multi-dimensional space.
        dims : Tuple[int, ...]
            Dimensions/size of the rectangle in multi-dimensional space.

        Raises
        ------
        AssertionError
            If offset and dims have mismatching dimensions.
        """
        assert len(offset) == len(
            dims), f"HyperRectangle offset and dims for mismatching dimensions {offset} and {dims}"

        self.offset = tuple(offset) if not isinstance(offset, tuple) else offset
        self.dims = tuple(dims) if not isinstance(dims, tuple) else dims


def permute_hyper_rectangle(rect: HyperRectangle, permutation: list[int]) -> HyperRectangle:
    assert len(rect.dims) == len(permutation), "Permutation list and HyperRectangle must have equal dimensionality!"
    return HyperRectangle(tuple(rect.offset[i] for i in permutation), tuple(rect.dims[i] for i in permutation))


@dataclass
class AbsoluteHyperRectangle:
    """
    Represents a HyperRectangle with an absolute offset in memory space.

    This class combines a HyperRectangle with an absolute memory offset,
    providing both the logical tensor coordinates and the physical memory
    location. This is useful for tracking tiles that have been positioned
    in specific memory locations during tiling operations.

    Attributes
    ----------
    rectangle : HyperRectangle
        The hyperrectangle defining the logical tensor region.
    absolute_offset : Tuple[int, ...]
        The absolute offset in memory space where this rectangle is located.

    Parameters
    ----------
    rectangle : HyperRectangle
        The hyperrectangle to associate with the absolute offset.
    absolute_offset : Tuple[int, ...]
        The absolute position in memory space.

    Raises
    ------
    AssertionError
        If the absolute_offset and rectangle.offset have mismatching dimensions.

    Notes
    -----
    The absolute_offset must have the same dimensionality as the rectangle's
    offset to ensure consistent coordinate mapping between logical and physical
    memory spaces.
    """
    rectangle: HyperRectangle
    absolute_offset: tuple[int, ...]

    def __init__(self, rectangle: HyperRectangle, absolute_offset: tuple[int, ...]):
        """
        Initialize an AbsoluteHyperRectangle with rectangle and absolute offset.

        Parameters
        ----------
        rectangle : HyperRectangle
            The hyperrectangle defining the logical tensor region.
        absolute_offset : Tuple[int, ...]
            The absolute position in memory space.

        Raises
        ------
        AssertionError
            If absolute_offset and rectangle.offset have mismatching dimensions.
        """
        assert len(absolute_offset) == len(
            rectangle.offset
        ), f"AsoluteHyperRectangle's absoluteOffset and rectangle's offset for mismatching dimensions {absolute_offset} and {rectangle.offset}"

        self.rectangle = rectangle
        self.absolute_offset = absolute_offset


@dataclass
class TilingSchedule():
    """
    Represents a complete schedule for tiled execution of neural network operations.

    A TilingSchedule defines how data should be loaded, processed, and stored
    during tiled execution. It specifies the memory offsets for input and output
    tensors, as well as the hyperrectangles that define which regions of data
    are processed in each tiling step.

    Attributes
    ----------
    input_base_offsets : Dict[str, List[int]]
        Dictionary mapping tensor names to lists of base memory offsets for
        input tiles. Each list should have length equal to the number of tiles.
    output_base_offsets : Dict[str, List[int]]
        Dictionary mapping tensor names to lists of base memory offsets for
        output tiles. Each list should have length equal to the number of tiles.
    input_load_schedule : List[Dict[str, HyperRectangle]]
        List of dictionaries, one per tile, mapping tensor names to the
        hyperrectangles that should be loaded as input for that tile.
    output_load_schedule : List[Dict[str, HyperRectangle]]
        List of dictionaries, one per tile, mapping tensor names to the
        hyperrectangles that should be stored as output for that tile.

    Parameters
    ----------
    input_base_offsets : Dict[str, List[int]]
        Input tensor base offsets for each tile.
    output_base_offsets : Dict[str, List[int]]
        Output tensor base offsets for each tile.
    input_load_schedule : List[Dict[str, HyperRectangle]]
        Input loading schedule for each tile.
    output_load_schedule : List[Dict[str, HyperRectangle]]
        Output storing schedule for each tile.

    Notes
    -----
    The lengths of input_load_schedule and output_load_schedule should typically
    be equal, representing the same number of tiles. Each schedule step
    corresponds to processing one tile of the operation.
    """
    # the places to store input tiles
    # Should have length numTiles
    input_base_offsets: dict[str, list[int]]

    # the places to store output tiles
    # Should have length numTiles
    output_base_offsets: dict[str, list[int]]

    # the hypercubes to load in each step
    # Should have length numTiles
    input_load_schedule: list[dict[str, HyperRectangle]]

    # the hypercubes to store in each step
    # Should have length numTiles
    output_load_schedule: list[dict[str, HyperRectangle]]

    def __init__(self, input_base_offsets: dict[str, list[int]], output_base_offsets: dict[str, list[int]],
                 input_load_schedule: list[dict[str, HyperRectangle]],
                 output_load_schedule: list[dict[str, HyperRectangle]]):
        """
        Initialize a TilingSchedule with specified offsets and load schedules.

        Parameters
        ----------
        input_base_offsets : Dict[str, List[int]]
            Input tensor base offsets for each tile.
        output_base_offsets : Dict[str, List[int]]
            Output tensor base offsets for each tile.
        input_load_schedule : List[Dict[str, HyperRectangle]]
            Input loading schedule for each tile.
        output_load_schedule : List[Dict[str, HyperRectangle]]
            Output storing schedule for each tile.

        Raises
        ------
        AssertionError
            If any key from input_base_offsets is missing from a schedule step
            in input_load_schedule, or if any key from output_base_offsets is
            missing from a schedule step in output_load_schedule.
        """

        # assert len(inputLoadSchedule) == len(outputLoadSchedule), "Didn't get equal amount of input and output tiles!"

        for schedule_step in input_load_schedule:
            for key in input_base_offsets:
                assert key in schedule_step.keys(), f"Key {key} is not in scheduleStep {schedule_step}"

        for schedule_step in output_load_schedule:
            for key in output_base_offsets:
                assert key in schedule_step.keys(), f"Key {key} is not in scheduleStep {schedule_step}"

        self.input_base_offsets = input_base_offsets
        self.output_base_offsets = output_base_offsets
        self.input_load_schedule = input_load_schedule
        self.output_load_schedule = output_load_schedule

    def __repr__(self) -> str:
        out_str = ""
        out_str += f"inputBaseOffsets: \n{str(self.input_base_offsets)} \n"
        out_str += f"outputBaseOffsets: \n{str(self.output_base_offsets)} \n"

        in_sched = ("\n").join([str(step) for step in self.input_load_schedule])
        out_sched = ("\n").join([str(step) for step in self.output_load_schedule])

        out_str += f"inputLoadSchedule: \n{in_sched} \n"
        out_str += f"outputLoadSchedule: \n{out_sched} \n"

        return out_str

    def __add__(self, other: TilingSchedule) -> TilingSchedule:
        """
        Concatenate two TilingSchedule objects.

        Combines this tiling schedule with another by concatenating their
        load schedules while maintaining the same base offsets. This is
        useful for creating composite tiling schedules from multiple stages.

        Parameters
        ----------
        other : TilingSchedule
            The other TilingSchedule to concatenate with this one.

        Returns
        -------
        TilingSchedule
            A new TilingSchedule containing the concatenated load schedules
            from both input schedules.

        Raises
        ------
        AssertionError
            If the other object is not a TilingSchedule, or if the tensor
            keys don't match between the two schedules.
        """

        assert isinstance(other, TilingSchedule), f"Other {other} is not a TilingSchedule"

        for key in self.input_base_offsets.keys():
            assert key in other.input_base_offsets.keys(), f"Other {other} has no key {key}"
        for key in self.output_base_offsets.keys():
            assert key in other.output_base_offsets.keys(), f"Other {other} has no key {key}"

        for key in other.input_base_offsets.keys():
            assert key in self.input_base_offsets.keys(), f"Other {other} has no key {key}"
        for key in other.output_base_offsets.keys():
            assert key in self.output_base_offsets.keys(), f"Other {other} has no key {key}"

        new = TilingSchedule(self.input_base_offsets.copy(), self.output_base_offsets.copy(),
                             self.input_load_schedule.copy(), self.output_load_schedule.copy())

        new.input_load_schedule += other.input_load_schedule
        new.output_load_schedule += other.output_load_schedule

        return new


@dataclass
class VariableReplacementScheme():
    """
    Defines how variables should be replaced with tile-specific values.

    This class manages the replacement of scalar variables with arrays of
    tile-specific values during tiled execution. It tracks both the per-tile
    replacement values and the corresponding data types for each variable.

    Attributes
    ----------
    per_tile_replacements : Dict[str, List]
        Dictionary mapping variable names to lists of replacement values,
        one value per tile. Each list should have length equal to the
        number of tiles.
    replacement_types : Dict[str, Type[Pointer]]
        Dictionary mapping variable names to their corresponding pointer
        types for the replacement arrays.

    Parameters
    ----------
    per_tile_replacements : Dict[str, List]
        Per-tile replacement values for each variable.
    replacement_types : Dict[str, Type[Pointer]]
        Type information for each replacement variable.

    Raises
    ------
    AssertionError
        If the keys in per_tile_replacements and replacement_types don't match
        exactly, or if they have different numbers of entries.

    Notes
    -----
    This scheme is used to replace compile-time constants with runtime
    arrays during tiled execution, enabling different values for each tile.
    """
    per_tile_replacements: dict[str, list]
    replacement_types: dict[str, type[Pointer]]

    def __init__(self, per_tile_replacements: dict[str, list], replacement_types: dict[str, type[Pointer]]):
        """
        Initialize a VariableReplacementScheme with replacements and types.

        Parameters
        ----------
        per_tile_replacements : Dict[str, List]
            Per-tile replacement values for each variable.
        replacement_types : Dict[str, Type[Pointer]]
            Type information for each replacement variable.

        Raises
        ------
        AssertionError
            If the keys don't match exactly or have different counts.
        """
        assert len(per_tile_replacements.keys()) == len(
            replacement_types.keys()), "Exactly all replacements must have one type"

        for key in per_tile_replacements.keys():
            assert key in replacement_types.keys(), "Keys must match!"

        self.per_tile_replacements = per_tile_replacements
        self.replacement_types = replacement_types

    def __add__(self, other: VariableReplacementScheme) -> VariableReplacementScheme:
        """
        Concatenate two VariableReplacementScheme objects.

        Combines this replacement scheme with another by concatenating their
        per-tile replacement lists. This is useful for merging replacement
        schemes from multiple tiling stages.

        Parameters
        ----------
        other : VariableReplacementScheme
            The other VariableReplacementScheme to concatenate with this one.

        Returns
        -------
        VariableReplacementScheme
            A new VariableReplacementScheme with concatenated replacement lists.

        Raises
        ------
        AssertionError
            If the other object is not a VariableReplacementScheme, or if
            the variable keys don't match between the two schemes.
        """

        assert isinstance(other, VariableReplacementScheme), f"Other {other} is not a VariableReplacementScheme"

        for key in self.per_tile_replacements.keys():
            assert key in other.per_tile_replacements.keys(), f"key {key} not in other {other}!"
        for key in self.replacement_types.keys():
            assert key in other.replacement_types.keys(), f"key {key} not in other {other}!"

        for key in other.per_tile_replacements.keys():
            assert key in self.per_tile_replacements.keys(), f"key {key} not in other {other}!"
        for key in other.replacement_types.keys():
            assert key in self.replacement_types.keys(), f"key {key} not in other {other}!"

        new = VariableReplacementScheme(self.per_tile_replacements.copy(), self.replacement_types.copy())
        for key in self.per_tile_replacements.keys():
            new.per_tile_replacements[key] += other.per_tile_replacements[key]

        return new


def minimize_variable_replacement(scheme: VariableReplacementScheme,
                                  op_repr: OperatorRepresentation) -> tuple[VariableReplacementScheme, dict]:
    """
    Optimize a variable replacement scheme by eliminating constant replacements.

    Analyzes the replacement scheme and removes variables that have the same
    value across all tiles, directly setting them in the operator representation
    instead. This optimization reduces memory usage and improves performance.

    Parameters
    ----------
    scheme : VariableReplacementScheme
        The original variable replacement scheme to optimize.
    op_repr : OperatorRepresentation
        The operator representation that will be updated with constant values.

    Returns
    -------
    Tuple[VariableReplacementScheme, Dict]
        A tuple containing:
        - The minimized VariableReplacementScheme with only non-constant variables
        - A dictionary of updates to apply to the operator representation

    Notes
    -----
    Variables with identical values across all tiles are considered constants
    and are removed from the replacement scheme. Their single value is set
    directly in the operator representation.
    """
    new_per_tile_rep = {}
    new_rep_types = {}

    for key, value in scheme.per_tile_replacements.items():
        if len(set(value)) > 1:
            new_per_tile_rep[key] = scheme.per_tile_replacements[key]
            new_rep_types[key] = scheme.replacement_types[key]
        else:
            op_repr[key] = value[0]

    return VariableReplacementScheme(new_per_tile_rep, new_rep_types), op_repr


def minimize_rectangle(rect: HyperRectangle, reference_shape: Sequence[int]) -> tuple[HyperRectangle, tuple[int, ...]]:
    """
    Minimize a hyperrectangle by collapsing dimensions where possible.

    Reduces the dimensionality of a hyperrectangle by merging consecutive
    dimensions where the rectangle spans the entire reference shape. This
    optimization is useful for memory transfers and reduces complexity.

    Parameters
    ----------
    rect : HyperRectangle
        The hyperrectangle to minimize.
    reference_shape : Sequence[int]
        The shape of the reference tensor that the rectangle is within.

    Returns
    -------
    Tuple[HyperRectangle, Tuple[int, ...]]
        A tuple containing:
        - The minimized HyperRectangle with collapsed dimensions
        - The corresponding minimized reference shape

    Raises
    ------
    AssertionError
        If the rectangle offset is non-zero when dimensions match the
        reference shape (indicating the rectangle spans the full dimension).

    Notes
    -----
    Dimensions are collapsed from right to left. When a rectangle dimension
    equals the reference dimension and has zero offset, it can be merged
    with adjacent dimensions to reduce the overall rank.

    Example
    -------
    >>> rect = HyperRectangle((0, 0), (2, 2))
    >>> minimize_rectangle(rect, (4, 4))
        (HyperRectangle(offset=(0, 0), dims=(2, 2)), (2, 4))
    >>> rect = HyperRectangle((0, 0), (2, 2))
    >>> minimize_rectangle(rect, (4, 2))
        (HyperRectangle(offset=(0,), dims=(4,)), (8,))
    """
    min_rect_shape: list[int] = []
    min_rect_offset: list[int] = []
    min_reference_shape: list[int] = []

    # SCHEREMO: Collapse dimensions right to left
    current_collapsed_dim = 1
    for rect_dim, rect_offset, reference_dim in zip(reversed(rect.dims), reversed(rect.offset),
                                                    reversed(reference_shape)):
        if rect_dim == reference_dim:
            assert rect_offset == 0, f"Rectangle offset should be zero when the dimensions are the same. Received rectangle {rect} and reference shape {reference_shape}"
            current_collapsed_dim *= rect_dim
        else:
            min_rect_shape.insert(0, current_collapsed_dim * rect_dim)
            min_reference_shape.insert(0, current_collapsed_dim * reference_dim)
            min_rect_offset.insert(0, current_collapsed_dim * rect_offset)
            current_collapsed_dim = 1

    if current_collapsed_dim > 1 or len(min_rect_shape) == 0:
        min_rect_shape.insert(0, current_collapsed_dim)
        min_reference_shape.insert(0, current_collapsed_dim)
        min_rect_offset.insert(0, current_collapsed_dim * rect.offset[0])

    return HyperRectangle(tuple(min_rect_offset), tuple(min_rect_shape)), tuple(min_reference_shape)


def pad_shape(shape: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """
    Pad a shape tuple to a target rank by prepending ones.

    Extends a shape tuple to a higher dimensionality by adding leading
    dimensions of size 1. This is useful for broadcasting operations
    and ensuring consistent tensor ranks.

    Parameters
    ----------
    shape : Tuple[int, ...]
        The original shape tuple to pad.
    rank : int
        The target rank (number of dimensions) for the padded shape.

    Returns
    -------
    Tuple[int, ...]
        The padded shape tuple with leading dimensions of size 1.

    Raises
    ------
    AssertionError
        If the target rank is smaller than the current shape's rank.

    Examples
    --------
    >>> pad_shape((3, 4), 4)
    (1, 1, 3, 4)
    >>> pad_shape((5,), 3)
    (1, 1, 5)
    """
    assert rank >= len(
        shape), f"Cannot pad to rank smaller then shape's. Received rank: {rank}, shape rank: {len(shape)}"
    ret = tuple([1] * (rank - len(shape))) + shape
    assert len(ret) == rank
    return ret


def pad_offset(offset: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """
    Pad an offset tuple to a target rank by prepending zeros.

    Extends an offset tuple to a higher dimensionality by adding leading
    offset values of 0. This ensures offset tuples match the rank of
    their corresponding shapes.

    Parameters
    ----------
    offset : Tuple[int, ...]
        The original offset tuple to pad.
    rank : int
        The target rank (number of dimensions) for the padded offset.

    Returns
    -------
    Tuple[int, ...]
        The padded offset tuple with leading zeros.

    Raises
    ------
    AssertionError
        If the target rank is smaller than the current offset's rank.

    Examples
    --------
    >>> pad_offset((2, 3), 4)
    (0, 0, 2, 3)
    >>> pad_offset((5,), 3)
    (0, 0, 5)
    """
    assert rank >= len(
        offset), f"Cannot pad to rank smaller then offset's. Received rank: {rank}, offset rank: {len(offset)}"
    ret = tuple([0] * (rank - len(offset))) + offset
    assert len(ret) == rank
    return ret


def pad_stride(stride: tuple[int, ...], rank: int, padding_stride: int) -> tuple[int, ...]:
    """
    Pad a stride tuple to a target rank by prepending a specified stride value.

    Extends a stride tuple to a higher dimensionality by adding leading
    stride values. This is useful for maintaining consistent stride
    calculations across different tensor ranks.

    Parameters
    ----------
    stride : Tuple[int, ...]
        The original stride tuple to pad.
    rank : int
        The target rank (number of dimensions) for the padded stride.
    padding_stride : int
        The stride value to use for padding (prepended dimensions).

    Returns
    -------
    Tuple[int, ...]
        The padded stride tuple with leading padding stride values.

    Raises
    ------
    AssertionError
        If the target rank is smaller than the current stride's rank.

    Examples
    --------
    >>> pad_stride((4, 1), 4, 16)
    (16, 16, 4, 1)
    >>> pad_stride((1,), 3, 8)
    (8, 8, 1)
    """
    assert rank >= len(
        stride), f"Cannot pad to rank smaller then stride's. Received rank: {rank}, stride rank: {len(stride)}"
    ret = tuple([padding_stride] * (rank - len(stride))) + stride
    assert len(ret) == rank
    return ret


def strides_from_shape(shape: Sequence[int]) -> tuple[int, ...]:
    """
    Calculate memory strides from a tensor shape.

    Computes the stride values for each dimension of a tensor based on its
    shape. Strides represent the number of elements to skip in memory when
    moving one position along each dimension.

    Parameters
    ----------
    shape : Sequence[int]
        The shape of the tensor as a sequence of dimension sizes.

    Returns
    -------
    Tuple[int, ...]
        The stride values for each dimension, where the last dimension
        has stride 1 and earlier dimensions have progressively larger strides.

    Notes
    -----
    Strides are computed assuming row-major (C-style) memory layout.
    The stride for dimension i is the product of all dimensions after i.

    Examples
    --------
    >>> strides_from_shape([2, 3, 4])
    (12, 4, 1)
    >>> strides_from_shape([5, 6])
    (6, 1)
    """
    strides = [1] * len(shape)
    for idx, dim in enumerate(reversed(shape[1:])):
        strides[idx + 1] = strides[idx] * dim
    return tuple(reversed(strides))


def calculate_flat_offset(offsets: Sequence[int], strides: Sequence[int]) -> int:
    """
    Calculate the flat memory offset from multi-dimensional coordinates.

    Converts multi-dimensional tensor coordinates (offsets) to a single
    flat memory offset using the provided stride information. This is
    essential for translating tensor indices to memory addresses.

    Parameters
    ----------
    offsets : Sequence[int]
        The multi-dimensional coordinates/offsets in each dimension.
    strides : Sequence[int]
        The stride values for each dimension.

    Returns
    -------
    int
        The flat memory offset corresponding to the multi-dimensional position.

    Raises
    ------
    AssertionError
        If offsets and strides have different numbers of dimensions.

    Notes
    -----
    The flat offset is computed as the sum of (offset[i] * stride[i])
    for all dimensions i.

    Examples
    --------
    >>> calculate_flat_offset([1, 2, 3], [12, 4, 1])
    23
    >>> calculate_flat_offset([0, 1], [6, 1])
    1
    """
    assert len(offsets) == len(strides), \
        f"Offsets and strides have to have the same number of dimensions. Length offsets: {len(offsets)}, strides: {len(strides)}"
    return sum(offset * stride for offset, stride in zip(offsets, strides))


def calculate_flat_offset_in_bytes(tile: HyperRectangle, reference_buffer: VariableBuffer) -> int:
    """
    Calculate the flat memory offset in bytes for a hyperrectangle tile.

    Computes the byte offset in memory for the starting position of a
    hyperrectangle tile within a reference buffer. This accounts for
    both the multi-dimensional positioning and the data type size.

    Parameters
    ----------
    tile : HyperRectangle
        The hyperrectangle tile whose offset should be calculated.
    reference_buffer : VariableBuffer
        The reference buffer containing the tile, used for shape and type info.

    Returns
    -------
    int
        The flat memory offset in bytes from the buffer start to the tile start.

    Notes
    -----
    The calculation combines multi-dimensional offset computation with
    data type width to produce a byte-level memory offset.
    """
    return int(
        calculate_flat_offset(tile.offset, strides_from_shape(reference_buffer.shape)) *
        (reference_buffer._type.referenced_type.type_width // 8))


def compute_tile_hyper_rectangles(memory_transfer: MemoryTransfer) -> list[HyperRectangle]:
    """
    Compute hyperrectangle tiles for a memory transfer operation.

    Generates a list of hyperrectangle tiles that partition the source tensor
    into smaller chunks that fit within the destination memory constraints.
    This is fundamental for tiled execution where large tensors are processed
    in smaller, memory-efficient pieces.

    Parameters
    ----------
    memory_transfer : MemoryTransfer
        The memory transfer operation defining source and destination constraints.

    Returns
    -------
    List[HyperRectangle]
        A list of hyperrectangle tiles that cover the entire source tensor,
        each fitting within the destination memory constraints.

    Raises
    ------
    AssertionError
        If source or destination shapes are undefined, if they have different
        numbers of dimensions, or if any destination dimension is larger than
        the corresponding source dimension.

    Notes
    -----
    The tiling algorithm generates non-overlapping tiles that completely
    cover the source tensor. Each tile is sized to fit within the destination
    memory constraints, with edge tiles potentially being smaller to fit
    exactly within the source tensor boundaries.

    The tiles are generated in row-major order, iterating through dimensions
    from outermost to innermost.
    """
    assert memory_transfer.source.shape is not None, "Source transfer shape cannot be undefined!"
    assert memory_transfer.destination.shape is not None, "Destination transfer shape cannot be undefined!"

    assert len(memory_transfer.source.shape) == len(memory_transfer.destination.shape), \
    f"Source and target of memory transfer {memory_transfer} don't have the same number of dimensions!"

    large_shape = memory_transfer.source.shape
    small_shape = memory_transfer.destination.shape

    for dim_idx, (dim_size_small, dim_size_large) in enumerate(zip(small_shape, large_shape)):
        assert dim_size_small <= dim_size_large, f"smallShape[{dim_idx}] should not be bigger then largeShape[{dim_idx}]. ({dim_size_small} > {dim_size_large})"

    def next_tile_index(tile_index_end: list[int]) -> Generator[list[int]]:
        """
        Generate tile indices in row-major order.

        Parameters
        ----------
        tile_index_end : List[int]
            The end index for each dimension (exclusive).

        Yields
        ------
        List[int]
            Successive tile indices covering the entire index space.
        """
        tile_count = np.prod(tile_index_end)
        tile_index = [0] * len(tile_index_end)
        for _ in range(tile_count):
            yield tile_index
            for dim_idx, (idx, end) in enumerate(zip(tile_index, tile_index_end)):
                if idx + 1 < end:
                    tile_index[dim_idx] = idx + 1
                    break
                else:
                    tile_index[dim_idx] = 0

    tile_hyper_rectangles = []

    tile_index_end = [
        int(np.ceil(dim_size_large / dim_size_small))
        for dim_size_large, dim_size_small in zip(large_shape, small_shape)
    ]
    for tile_index in next_tile_index(tile_index_end):
        tile_offset = tuple(dim_idx * dim_size_small for dim_idx, dim_size_small in zip(tile_index, small_shape))
        for dim_idx, (dim_offset, dim_size_large) in enumerate(zip(tile_offset, large_shape)):
            assert dim_offset >= 0, f"tileOffset[{dim_idx}] shoud not be smaller then zero ({dim_offset} < 0)"
            assert dim_offset < dim_size_large, f"tileOffset[{dim_idx}] should not be bigger or equal then largeShape[{dim_idx}] ({dim_offset} >= {dim_size_large})"

        tile_size = tuple(
            min(dim_size_small, dim_size_large - dim_offset)
            for dim_size_small, dim_size_large, dim_offset in zip(small_shape, large_shape, tile_offset))
        for dim_idx, (dim_size, dim_size_small) in enumerate(zip(tile_size, small_shape)):
            assert dim_size > 0, f"tileOffset[{dim_idx}] shoud not be smaller or equal then zero ({dim_size} <= 0)"
            assert dim_size <= dim_size_small, f"tileSize[{dim_idx}] should not be bigger then smallShape[{dim_idx}] ({dim_size} > {dim_size_small})"

        tile_hyper_rectangles.append(HyperRectangle(tile_offset, tile_size))

    return tile_hyper_rectangles
