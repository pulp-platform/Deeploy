# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import numpy.typing as npt

from Deeploy.AbstractDataTypes import BaseType, IntegerImmediate, Pointer, pointer_class
from Deeploy.CommonExtensions.DataTypes import float32_t, float_data_types, int8_t, int16_t, int32_t, \
    integer_data_types, minimal_float_type, minimal_integer_type, uint8_t, uint16_t, uint32_t

_ALL_DTYPES: dict[str, type] = {t.type_name: t for t in (*integer_data_types, *float_data_types)}


def parse_data_type(name: str) -> type:
    """Parses a data type from its name.

    Parameters
    ----------
    name : str
        The name of the data type.

    Returns
    -------
    class
        The corresponding data type class.

    Raises
    ------
    ValueError
        If the provided data type name is unknown.
    """
    if name not in _ALL_DTYPES:
        allowed = ", ".join(sorted(_ALL_DTYPES))
        raise ValueError(f"Unknown data type: {name}. Allowed: {allowed}")
    return _ALL_DTYPES[name]


def is_integer(x: npt.NDArray) -> bool:
    return np.abs((x.astype(int) - x)).max() <= 0.001


def infer_minimal_type(values: np.ndarray,
                       default: type[BaseType] = int8_t,
                       original_dtype: np.dtype = None) -> type[BaseType]:
    # WIESEP: We cannot do type inference for empty arrays.
    if np.prod(values.shape) == 0:
        print(f"Warning: Empty input array for type inference for {values}!")
        return default

    # For all-zero arrays, use original dtype to distinguish int vs float
    if np.all(values == 0) and original_dtype is not None:
        if np.issubdtype(original_dtype, np.floating):
            return minimal_float_type(values)
        return minimal_integer_type(values)

    if is_integer(values):
        return minimal_integer_type(values)
    else:
        return minimal_float_type(values)


def sign_prop_type_and_offset(_type: type[IntegerImmediate]) -> tuple[type[IntegerImmediate], int]:
    if _type.signed:
        return _type, 0

    unsigned2signed = {
        unsigned.type_name: signed for unsigned, signed in zip([t for t in integer_data_types if t.type_min == 0
                                                               ], [t for t in integer_data_types if t.type_min < 0])
    }

    signed_type = unsigned2signed[_type.type_name]
    return signed_type, 2**(signed_type.type_width - 1)


def infer_type_and_offset(values: np.ndarray,
                          sign_prop: bool = False,
                          original_dtype: np.dtype = None) -> tuple[type[Pointer], int]:
    """Infers the data type of the provided input array.

    Parameters
    ----------
    values : np.ndarray
        The input array for which to infer the data type.

    sign_prop : bool
        Whether to consider signedness when inferring the data type.

    original_dtype : np.dtype, optional
        Original numpy dtype before float64 cast, used to resolve all-zero ambiguity.

    Returns
    -------
    Tuple[Type[BaseType], int]
        The inferred type and offset
    """

    _type = infer_minimal_type(values, original_dtype = original_dtype)

    if sign_prop and issubclass(_type, IntegerImmediate):
        _type, offset = sign_prop_type_and_offset(_type)
    else:
        offset = 0

    return pointer_class(_type), offset


def base_type_from_name(name: str) -> type[BaseType]:
    if name == "int8_t":
        return int8_t
    elif name == "uint8_t":
        return uint8_t
    elif name == "int16_t":
        return int16_t
    elif name == "uint16_t":
        return uint16_t
    elif name == "int32_t":
        return int32_t
    elif name == "uint32_t":
        return uint32_t
    elif name == "float32_t":
        return float32_t
    else:
        raise RuntimeError(f"Unrecognized name {name}")


def dtype_from_deeploy_type(_ty: type[BaseType]) -> npt.DTypeLike:
    if _ty == int8_t:
        return np.int8
    elif _ty == uint8_t:
        return np.uint8
    elif _ty == int16_t:
        return np.int16
    elif _ty == uint16_t:
        return np.uint16
    elif _ty == int32_t:
        return np.int32
    elif _ty == uint32_t:
        return np.uint32
    elif _ty == float32_t:
        return np.float32
    else:
        raise RuntimeError(f"Unimplemented conversion for type {_ty.type_name}")
