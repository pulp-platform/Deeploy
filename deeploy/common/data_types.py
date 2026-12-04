# SPDX-FileCopyrightText: 2022 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable

import numpy.typing as npt

from deeploy.abstract_data_types import FloatImmediate, IntegerImmediate


class int8_t(IntegerImmediate):
    """8-bit signed integer type."""
    type_name = "int8_t"
    type_width = 8
    signed = True


class int16_t(IntegerImmediate):
    """16-bit signed integer type."""
    type_name = "int16_t"
    type_width = 16
    signed = True


class int32_t(IntegerImmediate):
    """32-bit signed integer type."""
    type_name = "int32_t"
    type_width = 32
    signed = True


class int64_t(IntegerImmediate):
    """64-bit signed integer type."""
    type_name = "int64_t"
    type_width = 64
    signed = True


class uint8_t(IntegerImmediate):
    """8-bit unsigned integer type."""
    type_name = "uint8_t"
    type_width = 8
    signed = False


class uint16_t(IntegerImmediate):
    """16-bit unsigned integer type."""
    type_name = "uint16_t"
    type_width = 16
    signed = False


class uint32_t(IntegerImmediate):
    """32-bit unsigned integer type."""
    type_name = "uint32_t"
    type_width = 32
    signed = False


class uint64_t(IntegerImmediate):
    """64-bit unsigned integer type."""
    type_name = "uint64_t"
    type_width = 64
    signed = False


class bfloat16_t(FloatImmediate):
    """16-bit bfloat float type with 7-bit mantissa and 8-bit exponent."""
    type_name = "bfloat16_t"
    type_width = 16
    type_mantissa = 7
    type_exponent = 8


class float16_t(FloatImmediate):
    """16-bit float type with 10-bit mantissa and 5-bit exponent."""
    type_name = "float16_t"
    type_width = 16
    type_mantissa = 10
    type_exponent = 5


class float32_t(FloatImmediate):
    """32-bit float type with 23-bit mantissa and 8-bit exponent."""
    type_name = "float32_t"
    type_width = 32
    type_mantissa = 23
    type_exponent = 8


class float64_t(FloatImmediate):
    """64-bit float type with 51-bit mantissa and 11-bit exponent."""
    type_name = "float64_t"
    type_width = 64
    type_mantissa = 52
    type_exponent = 11


signed_integer_data_types: tuple[type[IntegerImmediate], ...] = (int8_t, int16_t, int32_t, int64_t)
unsigned_integer_data_types: tuple[type[IntegerImmediate], ...] = (uint8_t, uint16_t, uint32_t, uint64_t)
integer_data_types: tuple[type[IntegerImmediate], ...] = tuple(
    sorted((
        *signed_integer_data_types,
        *unsigned_integer_data_types,
    ), key = lambda _type: _type.type_width))
float_data_types: tuple[type[FloatImmediate], ...] = (bfloat16_t, float16_t, float32_t, float64_t)


def minimal_integer_type(value: int | Iterable[int] | npt.NDArray) -> type[IntegerImmediate]:
    """Returns the minimal integer type that can represent all values in the given list.

    Parameters
    ----------
    value : Union[int, Iterable[int], npt.NDArray]
        The list of integer values to analyze.

    Returns
    -------
    Type[IntegerImmediate]
        The minimal integer type that can represent all values.
    """
    # Sort data types by typeWidth and signedness (unsigned types go first)
    sorted_types = sorted(
        integer_data_types,
        key = lambda t: (t.type_width, t.type_min < 0),
    )

    for _type in sorted_types:
        if _type.check_value(value):
            return _type

    raise RuntimeError(f"Couldn't find appropriate integer type for value: {value}")


def minimal_float_type(value: float | Iterable[float] | npt.NDArray) -> type[FloatImmediate]:
    """Returns the minimal float type that can represent all values in the given list.

    Parameters
    ----------
    value : Union[float, Iterable[float], npt.NDArray]
        The list of float values to analyze.

    Returns
    -------
    Type[FloatImmediate]
        The minimal float type that can represent all values.
    """
    # Sort data types by typeWidth
    sorted_types = sorted(
        float_data_types,
        key = lambda t: t.type_width,
    )

    for _type in sorted_types:
        if _type.check_value(value):
            return _type

    raise RuntimeError(f"Couldn't find appropriate float type for value: {value}")
