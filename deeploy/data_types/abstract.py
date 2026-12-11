# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import math
from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, Optional, TypeVar, Union

import numpy as np

_NetworkContext = TypeVar("_NetworkContext")

_PointerType = TypeVar("Pointer", bound = "Pointer")
_ImmediateType = TypeVar("Immediate", bound = "Immediate")
_StructType = TypeVar("Struct", bound = "Struct")

_DeeployType = TypeVar("_DeeployType", _PointerType, _ImmediateType, _StructType)
_PythonType = TypeVar("_PythonType", str, int, float, dict[str, "_PythonType"], Iterable["_PythonType"])

from deeploy.logging import DEFAULT_LOGGER as log


class _ClassPropertyDescriptor(object):

    def __init__(self, fget, fset = None):
        self.fget = fget
        self.fset = fset

    def __get__(self, obj, other = None):
        if other is None:
            other = type(obj)
        return self.fget.__get__(obj, other)()

    def __set__(self, obj, value):
        if not self.fset:
            raise AttributeError("can't set attribute")
        type_ = type(obj)
        return self.fset.__get__(obj, type_)(value)

    def setter(self, func):
        if not isinstance(func, (classmethod, staticmethod)):
            func = classmethod(func)
        self.fset = func
        return self


def _classproperty(func):
    if not isinstance(func, (classmethod, staticmethod)):
        func = classmethod(func)

    return _ClassPropertyDescriptor(func)


class _SlotPickleMixin(object):

    def __getstate__(self):
        return dict((slot, getattr(self, slot)) for slot in self.__slots__ if hasattr(self, slot))

    def __setstate__(self, state):
        for slot, value in state.items():
            setattr(self, slot, value)


@dataclass
class BaseType(Generic[_PythonType, _DeeployType], _SlotPickleMixin):
    """Deeploy abstraction to represent data types that can be expressed in the C language
    """

    __slots__ = [
        "value"  #: _PythonType: Variable that stores the underlying represented Python-typed value
    ]
    type_name: str  #: str: The C typename of this type
    type_width: int  #: int: the number of BITS to be assigned to the type

    @classmethod
    @abstractmethod
    def check_value(cls, value: _PythonType, ctxt: _NetworkContext | None = None) -> bool:
        """Checks whether a given Python-type value (usually FP64) can be represented with a Deeploy type

        Parameters
        ----------
        value : _PythonType
            Python-typed value to check
        ctxt : Optional[_NetworkContext]
            Current NetworkContext

        Returns
        -------
        bool
            Returns true if value can represented by cls

        """
        return False

    @classmethod
    @abstractmethod
    def check_promotion(cls, value: _PythonType | _DeeployType, ctxt: _NetworkContext | None = None) -> bool:
        """Checks whether a given Python-typed or Deeploy-typed value can be represented with the Deeploy type

        Parameters
        ----------
        value : Union[_PythonType, _DeeployType]
            Python-typed or Deeploy-typed value to be checked for
            promotion to cls
        ctxt : Optional[_NetworkContext]
            Current NetworkContext

        Returns
        -------
        bool
            Returns true if the value can be promoted to cls

        """
        return False


class VoidType(BaseType):
    """Helper type to represent the C void type for pointers

    """
    __slots__ = []
    type_name = "void"
    type_width = 32


class Immediate(BaseType[_PythonType, _ImmediateType]):
    """Represents any immediate value, e.g. 6, 7.48,... Can not be used to represent values that are deferenced at runtime.
    """

    def __init__(self, value: int | float | Immediate, ctxt: _NetworkContext | None = None):
        assert self.check_promotion(value), f"Cannot assign {value} to a {self.type_name}"
        self.value = value

    @classmethod
    def partial_order_upcast(cls, other_cls: type[Immediate]) -> bool:
        """This method checks whether a data type (cls) can be used to represent any value that can be represented by another data type (other_cls). For more information on partial order sets and type conversion, check:https://en.wikipedia.org/wiki/Partially_ordered_set https://en.wikipedia.org/wiki/Type_conversion

        Parameters
        ----------
        other_cls : Type[Immediate]
            The class you want to upcast an immediate of this cls to

        Returns
        -------
        bool
            Returns true if this cls can be statically promoted to
            other_cls

        """
        return False

    @classmethod
    def check_promotion(cls, value: _PythonType | _ImmediateType, ctxt: _NetworkContext | None = None):
        # SCHEREMO: np.ndarray is Iterable
        if isinstance(value, Immediate):
            return cls.check_promotion(value.value, ctxt)

        return cls.check_value(value, ctxt)

    def __eq__(self, other) -> bool:
        if not (isinstance(self, type(other)) and hasattr(other, "value")):
            return False
        return self.value == other.value

    def __repr__(self) -> str:
        return f"{str(self.value)}"


class IntegerImmediate(Immediate[Union[int, Iterable[int]], _ImmediateType]):

    signed: bool  #: bool: Represents whether the underlying integer is signed or unsigned
    type_max: int  #: int: Represents the largest possible representable value, i.e. `2^{typeWidth}-1` for unsigned values and `2^{typeWidth-1}-1` for signed values.
    type_min: int  #: int: Represenst the smallest possible representable value, i.e. `0` for unsigned values and `-2^{typeWidth-1}` for signed values.

    @_classproperty
    def type_max(cls) -> int:
        if cls.signed:
            return 2**(cls.type_width - 1) - 1
        else:
            return 2**(cls.type_width) - 1

    @_classproperty
    def type_min(cls) -> int:
        if cls.signed:
            return -2**(cls.type_width - 1)
        else:
            return 0

    @_classproperty
    def n_levels(cls) -> int:
        return cls.type_max - cls.type_min + 1

    @classmethod
    def partial_order_upcast(cls, other_cls: type[Immediate]) -> bool:
        if issubclass(other_cls, IntegerImmediate):
            return cls.type_max >= other_cls.type_max and cls.type_min <= other_cls.type_min
        else:
            return False

    @classmethod
    def check_value(cls, value: int | Iterable[int] | np.ndarray, ctxt: _NetworkContext | None = None):

        if isinstance(value, int):
            _max, _min = (value, value)
        elif isinstance(value, np.ndarray):
            _max = value.max()
            _min = value.min()
        elif isinstance(value, Iterable):
            _max = max(value)
            _min = min(value)

        if _max > cls.type_max:
            return False
        if _min < cls.type_min:
            return False
        return True

    @classmethod
    def fits_num_levels(cls, n_levels: int) -> bool:
        return n_levels <= cls.n_levels


class FloatImmediate(Immediate[Union[float, Iterable[float]], _ImmediateType]):
    type_mantissa: int  #: int: Represents the number of bits reserved for the mantissa part
    type_exponent: int  #: int: Represents the number of bits reserved for the exponent part

    type_exponent_max: int  #: int: Represents the maximum representable exponent value.
    type_exponent_offset: int  #: int: Represents the offset added to the exponent.
    type_min: float

    @_classproperty
    def type_exponent_max(cls) -> int:
        # In floating point, all 1 in exponent is reserved for special numbers (i.e. NaN or Inf)
        return 2**(cls.type_exponent) - 2

    @_classproperty
    def type_exponent_offset(cls) -> int:
        # The offset added to the exponent
        return 2**(cls.type_exponent - 1) - 1

    @_classproperty
    def type_min(cls) -> float:
        return -math.inf

    @classmethod
    def partial_order_upcast(cls, other_cls: type[Immediate]) -> bool:
        if issubclass(other_cls, FloatImmediate):
            return cls.type_mantissa >= other_cls.type_mantissa and cls.type_exponent >= other_cls.type_exponent
        else:
            return False

    @classmethod
    def check_value(cls, value: float | Iterable[float] | np.ndarray, ctxt: _NetworkContext | None = None):
        """
        This method tries to manually cast standard python's standard immediate float precision values
        (64 bits) to an arbitrary FP representation and check if the new representation is close enough
        to the original value.
        """
        _val_list = []

        if isinstance(value, float):
            _val_list.append(value)
        elif isinstance(value, np.ndarray):
            _val_list = value.flatten().tolist()
        elif isinstance(value, Iterable):
            for i in value:
                _val_list.append(i)
        else:
            raise Exception("Immediate type not recognized.")

        # The exponent bias for FP64 is 2**(11-1)-1 as the exponent has 11 bits.
        double_min_exp = -1023

        for val in _val_list:

            # Extract mantissa, exponent, and sign.
            # Also bring mantissa and exponent to IEEE754 compliant form for non-denormals.
            mantissa, exponent = math.frexp(val)
            sign = True if mantissa < 0 else False
            mantissa = -mantissa * 2 if sign else mantissa * 2
            exponent -= 1

            # Check if the number is finite, nonzero and not denormal, otherwise skip the check.
            if not (math.isfinite(val) and val != 0 and exponent > double_min_exp):
                continue

            # Check if exponent is representable.
            if (cls.type_exponent_offset + exponent) > cls.type_exponent_max or (cls.type_exponent_offset +
                                                                                 exponent) < 0:
                return False

            # Check if mantissa is representable. Implicit assumption is that cls.typeMantissa < 52 (like in FP64)
            truncated_mantissa = 1 + math.floor((2**cls.type_mantissa) * (mantissa - 1)) / (2**cls.type_mantissa)
            if math.fabs(truncated_mantissa - mantissa) > 0.0:
                return False

        return True


class Pointer(BaseType[Optional[str], _PointerType]):
    """Represents a C Pointer type to an underlying BaseType data type
    """

    __slots__: list[str] = ["reference_name", "_mangled_reference_name"]
    referenced_type: type[
        _DeeployType]  #: Type[_DeeployType]: type definition of the underlying type that this type points to

    @_classproperty
    def type_name(cls):
        return cls.referenced_type.type_name + "*"

    @classmethod
    def check_value(cls, value: str | None, ctxt: _NetworkContext | None = None) -> bool:
        if ctxt is None:
            return False

        if value is None or value == "NULL":
            log.warning("Setting pointer value to NULL - Referenced data is invalid!")
            return True

        reference = ctxt.lookup(value)

        if hasattr(reference, "_type") and reference._type is not None:
            # Void pointer & DeeployType check
            _type = reference._type
            if not issubclass(cls.referenced_type, VoidType) and _type.referenced_type != cls.referenced_type:
                return False
            return True

        if not hasattr(reference, value):
            return True
        return cls.referenced_type.check_promotion(reference.value, ctxt)

    @classmethod
    def check_promotion(cls, _value: str | None | Pointer, ctxt: _NetworkContext | None = None) -> bool:
        if isinstance(_value, Pointer):
            value = _value.reference_name
        else:
            value = _value
        return cls.check_value(value, ctxt)

    @classmethod
    def fits_num_levels(cls, n_levels: int) -> bool:
        return cls.referenced_type.fits_num_levels(n_levels)

    def __init__(self, _value: str | None | Pointer, ctxt: _NetworkContext | None = None):
        """Initializes a pointer to a registered object in the NetworkContext

        Parameters
        ----------
        _value : Union[Optional[str], Pointer]
            Name of the memory buffer in the NetworkContext to be
            represented or Pointer object
        ctxt : Optional[_NetworkContext]
            Current NetworkContext

        Raises
        ------
        ValueError
            Raises a ValueError if the memory buffer does not exist or
            cannot be pointed to with this Pointer class

        """

        if _value is not None and not self.check_promotion(_value, ctxt):
            raise ValueError(f"value {_value} is not of type {self.referenced_type}!")

        if _value is None:
            self.reference_name = "NULL"  #: str: Either NULL iff this pointer corresponds to a NULL pointer in C, or the name of the memory buffer this pointer points to.
            self._mangled_reference_name = "NULL"
        elif isinstance(_value, Pointer):
            self.reference_name = _value.reference_name
            self._mangled_reference_name = _value._mangled_reference_name
        else:
            self.reference_name = _value
            self._mangled_reference_name = ctxt._mangle(_value)

    def __eq__(self, other):
        if not isinstance(other, Pointer):
            return False

        return self.reference_name == other.reference_name

    def __repr__(self):
        return f"{self._mangled_reference_name}"


class Struct(BaseType[Union[str, dict[str, _DeeployType]], _StructType]):
    """Deeploy data type abstraction for C-like packed structs
    """

    struct_type_dict: dict[str, type[BaseType]] = {
    }  #: Dict[str, Type[BaseType]]: The definition of the struct mapping its field names to their associated Deeploy-types

    @_classproperty
    def type_width(cls) -> int:
        return sum(q.type_width for q in cls.struct_type_dict.values())

    @classmethod
    def _cast_dict(cls,
                   input_value: str | Struct | dict[str, BaseType],
                   ctxt: _NetworkContext | None = None) -> dict[str, BaseType]:

        if isinstance(input_value, str):
            input_dict = ctxt.lookup(input_value).struct_dict.value
        elif isinstance(input_value, Struct):
            input_dict = input_value.value
        else:
            input_dict = input_value

        casted_dict: dict[str, BaseType] = {}

        for key, value in copy.deepcopy(input_dict).items():
            casted_dict[key] = cls.struct_type_dict[key](input_dict[key], ctxt)

        return casted_dict

    @classmethod
    def check_value(cls, value: str | dict[str, BaseType], ctxt: _NetworkContext | None = None):

        if isinstance(value, str):
            value = ctxt.lookup(value).struct_dict.value

        if not hasattr(value, "keys"):
            return False

        if set(value.keys()) != set(cls.struct_type_dict.keys()):
            return False

        for key, _value in value.items():
            if not cls.struct_type_dict[key].check_promotion(_value, ctxt):
                return False

        return True

    @classmethod
    def check_promotion(cls, _other: str | dict[str, BaseType] | Struct, ctxt: _NetworkContext | None = None):

        if isinstance(_other, Struct):
            other = _other.value
        else:
            other = _other

        return cls.check_value(other, ctxt)

    def __init__(self, struct_dict: str | Struct | dict[str, BaseType], ctxt: _NetworkContext | None = None):
        """Initialize a new struct object

        Parameters
        ----------
        struct_dict : Union[str, Struct, Dict[str, BaseType]]
            Either an initialized Deeploy-type struct, a string name
            refering to an intialized struct registered in the
            NetworkContext, or a full definition of the struct
            to-be-initialized
        ctxt : Optional[_NetworkContext]
            Current NetworkContext

        Raises
        ------
        Exception
            Raises an Exception if struct_dict cannot be assigned to a
            struct of layout struct_type_dict

        """

        if not self.check_promotion(struct_dict, ctxt):
            raise Exception(f"Can't assign {struct_dict} to {type(self)}!")

        self.value = self._cast_dict(
            struct_dict, ctxt
        )  #: structTypeDict: the value of the struct; corresponds to an element with type layout defined in cls.structTypeDict

    def __eq__(self, other):

        if not (hasattr(other, 'type_width') and hasattr(other, 'type_name') and hasattr(other, "value")):
            return False

        if any([not key in other.value.keys() for key in self.value.keys()]):
            return False

        return all([self.value[key] == other.value[key] for key in self.value.keys()])

    def __repr__(self):
        _repr = "{"
        pairs = []
        for key, value in self.value.items():
            pairs.append(f".{key} = {str(value)}")
        _repr += (", ").join(pairs)
        _repr += "}"
        return _repr

    def _type_def_repr(self):
        _repr = "{"
        pairs = []
        for key, value in self.value.items():
            pairs.append(f"{value.type_name} {key}")
        _repr += ("; ").join(pairs)
        _repr += ";}"
        return _repr


def struct_class(type_name: str, _struct_type_dict: dict[str, type[BaseType]]) -> type[Struct]:  # type: ignore
    """Helper function to dynamically generate a Struct class from a struct_type_dict definition. Used in Closure Generation to capture a closure's arguments.

    Parameters
    ----------
    type_name : str
        Name of the Struct class that is being created
    _struct_type_dict : Dict[str, Type[BaseType]]
        Layout of the Struct class that is being created

    Returns
    -------
    Type[Struct]:
        Returns the class definition of a Struct class corresponding
        to the function arguments

    """

    ret_cls = globals().get(type_name)
    if ret_cls is None or ret_cls.struct_type_dict != _struct_type_dict:
        ret_cls = type(type_name, (Struct,), {
            "type_name": type_name,
            "struct_type_dict": _struct_type_dict,
        })
        globals()[type_name] = ret_cls

    return ret_cls


def pointer_class(deeploy_type: _DeeployType) -> type[Pointer[BaseType]]:  # type: ignore
    """Generates a Pointer class definition at runtime that wraps around the given referenceType

    Parameters
    ----------
    deeploy_type : _DeeployType
        Type of the underlying referenced_type

    Returns
    -------
    Type[Pointer[BaseType]]:
        Returns a unique Pointer class corresponding to a Pointer to
        DeeployType

    """

    type_name = deeploy_type.type_name + "Ptr"
    ret_cls = globals().get(type_name)
    if ret_cls is None or ret_cls.referenced_type is not deeploy_type:
        ret_cls = type(type_name, (Pointer,), {"type_width": 32, "referenced_type": deeploy_type})
        globals()[type_name] = ret_cls

    return ret_cls
