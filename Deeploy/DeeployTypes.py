# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import math
import os
import pickle
import re
import time
from abc import abstractmethod
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from typing import Any, Literal, Optional, TypeVar, Union

import mako
import numpy as np
import onnx
import onnx_graphsurgeon as gs
from mako.template import Template
from onnx.external_data_helper import convert_model_to_external_data
from ortools.constraint_solver.pywrapcp import IntVar

from Deeploy.Logging import DEFAULT_LOGGER as log
from Deeploy.Logging import FAILURE_MARK, SUCCESS_MARK

from .AbstractDataTypes import BaseType, FloatImmediate, IntegerImmediate, Pointer, Struct, VoidType, pointer_class

Shape = TypeVar("Shape", bound = Any)
SubGraph = list[gs.Node]
Schedule = Union[list[SubGraph], SubGraph]

OperatorRepresentation = dict[
    str, str |
    Any]  # Represents the expressions used to describe an operator's parametrization. This is populated by the parser, typechecker, and nodebinding.


@dataclass
class CodeSnippet:
    """A dataclass to hold a NodeTemplate and its associated OperatorRepresentation; used to generate code"""
    template: NodeTemplate
    op_repr: OperatorRepresentation


@dataclass
class CodeGenVerbosity:
    """
    Encapsulates verbosity options for downstream configuration
    """

    tiling_profiling: bool | None = False  # Specifies if we should profile the tiling code
    untiled_profiling: bool | None = None  #  Specifies if we should profile the untilied code
    microbenchmark_profiling: bool | None = False  # Wrap each layer with PULP perf-counter microbenchmark


_no_verbosity = CodeGenVerbosity(None)

_middleware_pre_lowering_filename = 'middleware_pre_lowering'
_middleware_post_lowering_filename = 'middleware_post_lowering'
_backend_post_parsing_filename = 'backend_post_parsing'
_backend_post_binding_filename = 'backend_post_binding'

_ctxt_extension = '.pkl'
_graph_extension = '.onnx'
_data_extension = '.data'


# SCHEREMO: mako.Templates are not copiable, since they can use shared context.
# In Deeploy we only use them by direct call (no shared context), so we can override deepcopy and workaround the issue
class _Template(Template):
    """
    This class wraps the Mako.Template class in a way that enables deep-copying
    """

    def __deepcopy__(self, memo):
        _copy = type(self)("", strict_undefined = self.strict_undefined)
        _copy._source = self._source
        _copy._code = self._code
        _copy.module = self.module
        _copy.callable_ = self.callable_
        memo[id(self)] = _copy
        return _copy


class NodeTemplate():
    """This class wraps a `Mako.Template` with additional functionality for hoisting transient buffers and adding expressions to the parsers' node representation"""

    def __init__(self, template_str: str):
        """Initialize a NodeTemplate object

        Parameters
        ----------
        templateStr : str
            Mako template string. If tiling is supposed to be
            supported, this template string may only contain direct
            expressions that get added by either the operator's parser
            or the `alignToContext` method.

        """
        self.template = _Template(template_str, strict_undefined = True)
        self.sub_templates: dict[str, tuple[NodeTemplate, Callable[[NetworkContext, OperatorRepresentation],
                                                                   tuple[NetworkContext,
                                                                         OperatorRepresentation]]]] = {}
        self.sub_template_generators = {}

    def internal_size(self) -> int:
        """Return the byte size of internal memory buffers used by this template

        Returns
        -------
        int
            byte size of all transient internal buffers

        """
        return 0

    # Override this. Used to hoist optional structs, constants and so on to the GLOBAL context for specialized kernels
    def align_to_context(self, ctxt: NetworkContext,
                         op_repr: OperatorRepresentation) -> tuple[NetworkContext, OperatorRepresentation, list[str]]:
        """Helper method to extract Mako template expressions used in the backend's code generation step. Also hoists transient buffers.

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext. Modifying is allowed within this method.
        operatorRepresentation : OperatorRepresentation
            Current node representation. Modifying is allowed within this method.

        Returns
        -------
        Tuple[NetworkContext, OperatorRepresentation, List[str]]
            Tuple of the updated NetworkContext, operatorRepresentation and a list of
            the names of hoisted transient buffers


        """
        return ctxt, op_repr, []

    # Override this
    def compute_transient_buffers_size(self, ctxt: NetworkContext,
                                       op_repr: OperatorRepresentation) -> list[tuple[str, int | IntVar]]:
        """Computes the size of transient buffers hoisted by this template given expressions for each variable added by the operator's parser.

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        operatorRepresentation : OperatorRepresentation
            The parser's node representation

        Returns
        -------
        List[Tuple[str, Union[int, IntVar]]]
            Returns a list of tuples containing the hoisted buffer's
            name and either a symbolic expression or an integer
            representing its size.

        """
        return []

    # Override this
    def hoist_transient_buffers(
            self, ctxt: NetworkContext,
            op_repr: OperatorRepresentation) -> tuple[NetworkContext, OperatorRepresentation, list[str]]:
        """Registers the transient buffers required by this template. If tiling is applied, this method is called AFTER tiling.

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        operatorRepresentation : OperatorRepresentation
            The parser's node representation

        Returns
        -------
        Tuple[NetworkContext, OperatorRepresentation, List[str]]
            Tuple containing the updated `NetworkContext` object,
            updated node representation and a list of names of all
            hoisted `TransientBuffers`

        """
        return ctxt, op_repr, []

    # Don't override this
    def _align_to_context(self, ctxt: NetworkContext,
                          op_repr: OperatorRepresentation) -> tuple[NetworkContext, OperatorRepresentation, list[str]]:
        ctxt, op_repr, name_list = self.align_to_context(ctxt, op_repr)
        for key, (template, rep_generator) in self.sub_templates.items():
            ctxt, sub_node_rep, _name_list = template.align_to_context(*(rep_generator(ctxt, op_repr.copy())))
            self.sub_template_generators[key] = (template, copy.copy(sub_node_rep))
            name_list += _name_list
        return ctxt, op_repr, name_list

    # Don't override this
    def generate(self, op_repr = {}, **kwargs) -> str:
        """Generated the operator's C implementation

        Parameters
        ----------
        operatorRepresentation : The parser's node representation

        Returns
        -------
        str
            Returns the operator's C implementation

        Raises
        ------
        KeyError
            Raises an error whenever an expression in the
            `NodeTemplate`'s templateString is not matched against the
            available expressions in the `operatorRepresentation`

        """
        call_stack = ""

        try:
            for key, (template, sub_node_rep) in self.sub_template_generators.items():
                op_repr[f'RENDER_{key}'] = template.generate(**sub_node_rep, **kwargs)
            call_stack += self.template.render(**op_repr, **kwargs)
        except:
            log.error(op_repr)
            log.error(mako.exceptions.text_error_template().render())
            raise KeyError(f"Template {self} failed!")
        return call_stack


class VariableBuffer():
    """This class represents memory locations containing variable tensor data that is not transient, i.e. intermediate results or input- and output buffers.

    """

    init_template: NodeTemplate  #: NodeTemplate: Holds the buffer's initialization code
    alloc_template: NodeTemplate  #: NodeTemplate: Holds the buffer's allocation code
    dealloc_template: NodeTemplate  #: NodeTemplate: Holds the buffer's deallocation code

    def __init__(self, name: str = '', shape = [1], aliases: list[str] | None = None):
        self.name: str = name  #: str: Canonical name that this buffer is registered as in the NetworkContext
        self.shape: Sequence[
            int] = shape  #: Sequence[int]: Represents the dimensions of the underlying tensor as a sequence of dimension sizes

        self._users: list[gs.Node] = [
        ]  #: List[gs.Node]: DO NOT OVERRIDE - this variable stores all downstream users of this buffer
        self._type: type[
            Pointer]  #: Type[Pointer]: DO NOT OVERRIDE - this variable stores the type assigned by the type checking pass
        self._instance: Pointer  #: Pointer: DO NOT OVERRIDE - this variable stores an instantiated POinter assigned by the type checking pass
        self._live: bool = False  #: bool: DO NOT OVERRIDE - this variable is true if a previous Memory allocation pass has allocated the buffer, and false if this buffer has been deallocated or has not been allocated yet.
        self._deploy: bool = True  #: bool: MAY OVERRIDE - this variable is a global switch to deactivate the buffer for all purposes without deleting it outright.

        self._signed = None
        self.n_levels = None

        self.is_input: bool = False
        self.is_output: bool = False

        self.aliases: set[str] = set(aliases) if aliases is not None else set()
        # Directed "I am an alias of these storage ancestors" (tiling / dealiasBuffer).
        # Distinct from symmetric self.aliases used by has_live_aliases.
        self.alias_of: set[str] = set()

    def _buffer_representation(self) -> dict:
        return {"type": self._instance, "name": self.name, "size": int(np.prod(self.shape))}

    def init(self) -> str:
        """Return a string representation of the C code to declare this memory buffer

        Returns
        -------
        str
            C Code to declare this buffer

        """
        return self.init_template.generate(self._buffer_representation())

    def alloc(self) -> str:
        """Return a string representation of the C code required to allocated this memory buffer

        Returns
        -------
        str
            C Code to allocate this buffer


        """

        return self.alloc_template.generate(self._buffer_representation())

    def dealloc(self) -> str:
        """Return a string representation of the C code to deallocate/free this memory buffer at runtime

        Returns
        -------
        str
            C Code to free this buffer

        """
        return self.dealloc_template.generate(self._buffer_representation())

    def __str__(self) -> str:
        if hasattr(self, "_type"):
            return f'VariableBuffer: name: {self.name}, type: {self._type}'

        return f'VariableBuffer: name: {self.name}'

    def __repr__(self) -> str:
        return self.__str__()

    def __eq__(self, other):
        ret = all([self.name == other.name, self.shape == other.shape])
        return ret

    def __getstate__(self):
        d = dict(self.__dict__)
        if 'alloc_template' in d.keys():
            del d['alloc_template']
        if 'dealloc_template' in d.keys():
            del d['dealloc_template']
        if 'init_template' in d.keys():
            del d['init_template']
        return d

    @classmethod
    def from_node(cls, node: gs.Node):
        return (cls(name = node.name, shape = node.shape if not isinstance(node, gs.Constant) else node.values.shape))

    def has_live_aliases(self, ctxt: NetworkContext) -> bool:
        """Checks whether this VariableBuffer has any live aliases, i.e. buffers that are still live and are aliased by this buffer.
        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        Returns
        -------
        bool
            True if this VariableBuffer has any live aliases, False otherwise
        """
        # Do a breadth-first search across the aliasing double-linked list
        live = self._live
        queue = set(self.aliases)
        visited = {self.name}
        while len(queue) > 0:
            next = queue.pop()
            buff_next = ctxt.lookup(next)
            assert isinstance(buff_next, VariableBuffer)
            live |= buff_next._live
            visited.add(next)
            queue |= buff_next.aliases - visited
        return live

    @property
    def size_in_bytes(self) -> int:
        """Returns the size of this VariableBuffer in bytes

        Returns
        -------
        int
            Size of this VariableBuffer in bytes

        """
        return (math.prod(self.shape) * (self._type.referenced_type.type_width)) // 8


class TransientBuffer(VariableBuffer):
    """Class to represent memory space required by kernels that is not covered by input and output tensors, e.g. im2col buffers in convolutions


    """

    def __init__(self, name: str = '', size = 0):
        super().__init__(name, shape = (size,))

        # Do not override - Should be written in the parsing passes
        self._type: type[Pointer] = pointer_class(VoidType)
        self.size = size

    def __eq__(self, other):
        ret = all([self.name == other.name, self.size == other.size])
        return ret

    def _buffer_representation(self) -> dict:
        return {"type": self._type, "name": self.name, "size": int(self.size)}

    def __str__(self) -> str:
        return f'TransientBuffer: name: {self.name}, size: {self.size}'

    def __repr__(self) -> str:
        return f'TransientBuffer: name: {self.name}, size: {self.size}'

    @property
    def size_in_bytes(self) -> int:
        return int(self.size)


class ConstantBuffer(VariableBuffer):
    """Class to represent compile-time constant tensors (weights, biases, other parameters) within Deeploy.

    """

    def __init__(self, name: str = '', shape = [1], values = [0]):
        super().__init__(name, shape)
        values = np.asarray(values)
        # intArray = values.astype(int)
        # assert (np.abs(values - intArray)).max() < 0.001, "Constant value {name} is NOT an integer!"
        self.values = values  #: np.array: Stores the underlying weights in Python-type representation

        # Do not override - ConstantBuffers are assumed to be always live!
        self._live = True

    def __eq__(self, other):
        ret = all([super().__eq__(other), np.array_equal(self.values, other.values)])
        return ret

    def _value_string(self) -> str:
        values = list(self.values.reshape(-1))
        if self._type.type_name == 'float32_t*':
            str_values = []
            for value in values:
                # Always emit a valid C float literal, even for integer-valued data (e.g. "0" -> "0.0f").
                # 9 significant digits round-trip any float32 exactly.
                literal = f"{float(value):.9g}"
                if "e" not in literal and "." not in literal:
                    literal += ".0"
                str_values.append(literal + "f")
        elif self._type.type_name == 'int8_t*':
            str_values = [f'{int(value)}' for value in values]
        else:
            # Positional notation for floats in [1e-4, 1e16), as numpy 1 printed them (numpy 2 switches float32 to
            # scientific notation from 1e6 on)
            str_values = [
                np.format_float_positional(value, trim = '0')
                if isinstance(value, np.floating) and 1e-4 <= abs(value) < 1e16 else str(value) for value in values
            ]
        value_string = ', '.join(str_values)
        return value_string

    def __str__(self) -> str:
        return f'ConstantBuffer: name: {self.name}, type: {self._type}'

    def __repr__(self) -> str:
        return f'ConstantBuffer: name: {self.name}, type: {self._type}'

    def _buffer_representation(self) -> dict:
        return {"type": self._type, "name": self.name, "size": int(np.prod(self.shape)), "values": self._value_string()}


class StructBuffer(VariableBuffer):
    """Class to represent Struct object needed by the generated C Code

    """

    def __init__(self, name: str, struct_dict: dict):
        super().__init__(name, None)
        self.struct_dict = struct_dict

    def __eq__(self, other):
        ret = super().__eq__(other) and hasattr(other, "struct_dict") and self.struct_dict == other.struct_dict
        return ret

    def __str__(self) -> str:
        return f'StructBuffer: name: {self.name}, type: {self._type}'

    def __repr__(self) -> str:
        return f'StructBuffer: name: {self.name}, type: {self._type}'

    def _buffer_representation(self) -> dict:
        return {
            "type": self._type,
            "name": self.name,
            "size": int(self._type.type_width),
            "structDict": self.struct_dict
        }


class GlobalDefinition():
    """Helper class to hoist arbitrary C code into the global program scope; used to perform small amounts of global initialization, declare global synchronization objects, and similar.

    """

    def __init__(self, name: str, definition: str):
        self.name = name
        self.definition = definition

    def alloc(self) -> str:
        """Return this GlobalDefintion's C code
        """
        return self.definition

    def __eq__(self, other):
        ret = all([self.name == other.name, self.definition == other.definition])
        return ret


class _ReferenceBuffer(VariableBuffer):
    """Helper class to hoist references to pre-established pointers; this is used most frequently in tiling to express an offset with respect to input or output tensors
    """

    alloc_template = NodeTemplate("""\\
    % if offset is None:
    ${type.type_name} ${name} = (${type.type_name}) ${referenceName};\\
    % else:
    ${type.type_name} ${name} = (${type.type_name})((char*) ${referenceName} + ${offset});\\
    % endif
    """)
    dealloc_template = NodeTemplate("")
    init_template = NodeTemplate("")

    def __init__(self,
                 name: str,
                 reference: VariableBuffer,
                 shape: tuple[int, ...] = (1,),
                 offset: int | str | VariableBuffer | None = None):
        super().__init__(name, shape)
        self._reference_name = reference.name
        if isinstance(offset, VariableBuffer):
            self._offset = offset.name
        else:
            self._offset = offset

    def _buffer_representation(self) -> dict:
        repr = super()._buffer_representation()
        repr['referenceName'] = self._reference_name
        repr['offset'] = self._offset
        return repr

    def __str__(self) -> str:
        if hasattr(self, "_type"):
            return f'VariableBuffer: name: {self.name}, type: {self._type}, reference: {self._reference_name}+{self._offset}'

        return f'VariableBuffer: name: {self.name}, reference: {self._reference_name}+{self._offset}'

    def __repr__(self) -> str:
        return self.__str__()


class NetworkContext():
    """The global context of the compiler. This object holds all the typing inferred in the type-checking passes within
    the respective buffers. It holds all hoisted transient buffers, struct buffers, and global definitions.
    The context is the source of truth for all code generation in the backend.
    """

    def __init__(self,
                 variable_buffer: type[VariableBuffer],
                 constant_buffer: type[ConstantBuffer],
                 struct_buffer: type[StructBuffer],
                 transient_buffer: type[TransientBuffer],
                 global_objects: OrderedDict | None = None,
                 local_objects: OrderedDict | None = None,
                 name: str = 'DeeployNetwork'):
        self.global_objects = global_objects if global_objects is not None else OrderedDict()
        self.local_objects = local_objects if local_objects is not None else OrderedDict()
        self.variable_buffer_cls = variable_buffer
        self.constant_buffer_cls = constant_buffer
        self.struct_buffer_cls = struct_buffer
        self.transient_buffer_cls = transient_buffer
        self.name = name

        self._max_dynamic_size = {}  #: int: Maximum dynamic memory size occupied by live buffers at any point in time
        self._dynamic_size = {}  #: int: Current dynamic memory size occupied by live buffers

    def dealias_buffer(self, name: str) -> str:
        """Function to find the underlying aliased VariableBuffer

        Parameters
        ----------
        name: str
            Name of the VariableBuffer to dealias

        Returns
        -------
        str
            Name of the original VariableBuffer that was referenced

        Raises
        ------
        Exception
            Raises an Exception if aliases are circular, i.e. there
            is no underlying VariableBuffer
        """

        def _roots(buf_name: str, seen: set[str]) -> set[str]:
            buf = self.lookup(buf_name)
            assert isinstance(buf, VariableBuffer)
            if not buf.alias_of:
                return {buf.name}
            assert buf.name not in seen, "Circular aliasing detected!"
            next_seen = seen | {buf.name}
            roots: set[str] = set()
            for parent_name in buf.alias_of:
                roots |= _roots(parent_name, next_seen)
            return roots

        roots = _roots(name, set())
        assert len(roots) == 1, (f"Buffer {name} aliases conflicting storage roots {sorted(roots)}; "
                                 "all alias_of paths must resolve to one root")
        return next(iter(roots))

    def unravel_reference(self, ref: VariableBuffer) -> VariableBuffer:
        """Function to find the underlying referenced VariableBuffer

        Parameters
        ----------
        ref : VariableBuffer
            Buffer to unravel

        Returns
        -------
        str
            Name of the original VariableBuffer that was referenced

        Raises
        ------
        Exception
            Raises an Exception if references are circular, i.e. there
            is no underlying VariableBuffer
        """
        seen_refs = set()
        while isinstance(ref, _ReferenceBuffer):
            seen_refs.add(ref.name)
            ref = self.lookup(ref._reference_name)
            assert ref.name not in seen_refs, "Circular reference found"
        return ref

    def export_network_context(self, folder_path: str, file_name: str):
        """Exports the NetworkContext as a pickled dictionary

        Parameters
        ----------
        folderPath : str
            Path to the location where this pickled context should be
            saved
        fileName : str
            Name of the pickled context file

        Raises
        ------
        OSError
            Raises an OSError if the path is not valid

        """
        relative_path = os.path.join(folder_path, file_name + _ctxt_extension)
        absolute_path = os.path.abspath(relative_path)

        if not os.path.isabs(absolute_path):
            raise OSError(f"Error exporting the context to: {absolute_path}")

        with open(absolute_path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def import_network_context(folder_path, file_name):
        """Imports a pickled NetworkContext that was saved using exportNetworkContext

        Parameters
        ----------
        folderPath : str
            Path to the location where the pickled context is stored
        fileName : str
            Name of the pickled context file

        Raises
        ------
        OSError
            Raises in OSError if the pickled context file does not
            exist


        """
        relative_path = os.path.join(folder_path, file_name + _ctxt_extension)
        absolute_path = os.path.abspath(relative_path)

        if not os.path.isabs(absolute_path) or not os.path.exists(absolute_path):
            raise OSError(f"File or path does not exist: {absolute_path}")

        with open(absolute_path, 'rb') as f:
            return pickle.load(f)

    def __repr__(self):
        global_objects = []
        local_objects = []
        for item in self.global_objects.values():
            global_objects.append(str(item))
        for item in self.local_objects.values():
            local_objects.append(str(item))
        _repr = "globalObjects: {\n"
        _repr += ",\n ".join(global_objects)
        _repr += "} \n\n"
        _repr += "localObjects: {\n"
        _repr += ",\n ".join(local_objects)
        _repr += "}"
        return _repr

    def __eq__(self, other):
        if not isinstance(other, NetworkContext):
            raise TypeError(f'Cannot compare NetworkContext with {type(other)}!')

        if not other.global_objects.keys() == self.global_objects.keys():
            return False

        if not other.local_objects.keys() == self.local_objects.keys():
            return False

        for buffer_name in self.global_objects.keys():
            if not self.global_objects[buffer_name] == other.global_objects[buffer_name]:
                return False

        for buffer_name in self.local_objects.keys():
            if not self.local_objects[buffer_name] == other.local_objects[buffer_name]:
                return False

        return True

    def _mangle(self, name: str, repr: bool = True) -> str:
        rep_str = name
        rep_str = re.sub(r'\.', '_', rep_str)
        rep_str = re.sub(':', '_', rep_str)
        if repr:
            rep_str = re.sub(r'\.', '_', self.name) + '_' + rep_str
        return rep_str

    def add(self, obj: VariableBuffer, ctxt: Literal['local', 'global'] = 'local', _id: str = ""):
        """Adds a VariableBuffer object to the NetworkContext

        Parameters
        ----------
        obj : VariableBuffer
            The VariableBuffer object to be registered
        ctxt : str
            Level of the NetworkContext to register the VariableBuffer in, either local or global
        _id : str
            Override for the registration name of the
            VariableBuffer. Do not use unless you have a good reason!

        Raises
        ------
        ValueError
            Raises a ValueError if ctxt is not local or global
        KeyError
            Raises a KeyError if the VariableBuffer's name is already
            registered within the NetworkContext


        """
        if _id != "":
            obj.name = self._mangle(_id + "_" + obj.name, False)

        if ctxt == 'local':
            if obj.name not in self.local_objects.keys():
                self.local_objects[obj.name] = obj
            else:
                raise KeyError(f'Buffername {obj.name} was already in the local context!')
        elif ctxt == 'global':
            if obj.name not in self.global_objects.keys():
                self.global_objects[obj.name] = obj
            else:
                raise KeyError(f'Buffername {obj.name} was already in the global context!')
        else:
            raise ValueError("Expected either local or global context")

    def lookup(self, name: str, _id: str = "") -> VariableBuffer | GlobalDefinition:
        """Returns the VariableBuffer or GlobalDefinition registered under a given name

        Parameters
        ----------
        name : str
            Name of the VariableBuffer to look up
        _id : str
            Override for the registration name of the
            VariableBuffer. Do not use unless you have a good reason!

        Returns
        -------
        Union[VariableBuffer, GlobalDefinition]
            Registered buffer object

        Raises
        ------
        KeyError
            Raises a KeyError if the name does not match with any
            registered object

        """

        if _id != "":
            name = self._mangle(_id + "_" + name, False)

        if name in self.local_objects.keys():
            return self.local_objects[name]
        elif name in self.global_objects.keys():
            return self.global_objects[name]
        else:
            raise KeyError(f'Expected key {name} to be in either local or global context!')

    def is_global(self, name: str) -> bool:
        """Checks whether a name is associated with a global buffer

        Parameters
        ----------
        name : str
            Name of the VariableBuffer to check for

        Returns
        -------
        bool
            Returns true if the name matches with any global buffer

        """
        return name in self.global_objects

    def is_local(self, name: str) -> bool:
        """Checks whether a name is associated with a local buffer

        Parameters
        ----------
        name : str
            Name of the VariableBuffer to check for

        Returns
        -------
        bool
            Returns ture if the name matches with any local buffer

        """
        return name in self.local_objects

    def is_object(self, value: Any) -> bool:
        """Checks whether a value is an existing object name

        Parameters
        ----------
        value : Any
            Value to check

        Returns
        -------
        bool
            Returns ture if the value is an existing buffer name

        """
        return isinstance(value, str) and (self.is_local(value) or self.is_global(value))

    def is_buffer(self, value: Any) -> bool:
        """Checks whether a value is an existing buffer name

        Parameters
        ----------
        value : Any
            Value to check

        Returns
        -------
        bool
            Returns ture if the value is an existing buffer name

        """
        if not self.is_object(value):
            return False
        obj = self.lookup(value)
        return isinstance(obj, VariableBuffer)

    def hoist_transient_buffer(self, name: str, size: int) -> str:
        """Registers a new TransientBuffer in the local context

        Parameters
        ----------
        name : str
            Name of the TransientBuffer to register
        size : int
            BYTE size of the TransientBuffer to register

        Returns
        -------
        str
            On success, return the name of the registered buffer

        """
        transient_buffer = self.transient_buffer_cls(name, size)
        self.add(transient_buffer, 'local')

        return name

    def hoist_global_definition(self, name: str, definition: str) -> None:
        """Registers a new GlobalDefinition in the global context

        Parameters
        ----------
        name : str
            Name of the GlobalDefinition to register
        definition : str
            Program code of the GlobalDefinition

        """

        _definition = GlobalDefinition(name, definition)
        self.add(_definition, 'global')

    def hoist_struct(self, _struct: dict[str, BaseType] | Struct, name: str, _type: type[Struct]) -> str:
        """Register a Struct with the local context

        Parameters
        ----------
        _struct : Union[Dict[str, BaseType], Struct]
            Struct object or Struct object's definition
        name : str
            Name to register the struct under
        _type : Type[Struct]
            Type definition of the Struct class to register

        Returns
        -------
        str
            On success, return the name of the registered buffer

        """

        if isinstance(_struct, _type):
            struct = _struct
        else:
            struct = _type(_struct, self)

        struct_buffer = self.struct_buffer_cls(name, struct)
        struct_buffer._type = _type
        struct_buffer._instance = struct
        self.add(struct_buffer, 'local')

        return name

    def hoist_constant_and_reference(self, const_buf: ConstantBuffer, pointer_type: type[Pointer]) -> str:
        """Helper function to hoist a new ConstantBuffer and a _ReferenceBuffer to it. Mostly used in tiling to create boilerplate for tiled variables.

        Parameters
        ----------
        constBuf : ConstantBuffer
            ConstantBuffer to hoist
        pointerType : Type[Pointer]
            Pointer class to assign to the constant buffer

        Returns
        -------
        str
            name of the registered _ReferenceBuffer

        """
        const_buf._type = pointer_type
        self.add(const_buf, "global")
        const_buf._instance = const_buf._type(const_buf.name, self)
        ref = self.hoist_reference(const_buf.name + "_ref", const_buf)
        return ref.name

    def hoist_reference(self,
                        name: str,
                        reference: VariableBuffer,
                        shape: tuple[int, ...] = (1,),
                        offset: int | str | VariableBuffer = 0,
                        override_type: type[BaseType] | None = None) -> _ReferenceBuffer:
        """Helper function to register a _ReferenceBuffer to a preexisting VariableBuffer

        Parameters
        ----------
        name : str
            Name of the _ReferenceBuffer to register
        reference : VariableBuffer
            Referenced VariableBuffer
        shape: Tuple[int, ...]
            Shape of the reference
        offset: Union[int, str, VariableBuffer]
            Offset from the reference
        override_type: Optional[Type[BaseType]]
            Optional argument to override the reference type

        Returns
        -------
        _ReferenceBuffer
            Returns the newly registered _ReferenceBuffer
        """
        ref = _ReferenceBuffer(name, reference, shape, offset)
        if override_type is not None:
            ref._type = pointer_class(override_type)
        else:
            ref._type = reference._type
        self.add(ref, 'local')
        ref._instance = ref._type(name, ctxt = self)
        return ref

    def hoist_constant(self, constant: gs.Constant, name: str | None = None, _type: type[Pointer] | None = None) -> str:
        """Register a ConstantBuffer extracted directly from a graphsurgeon Constant.

        A constant tensor may be consumed by multiple nodes: ``constant.outputs``
        lists its consumers, not separate tensor values. ``NodeParser.parseInputs``
        registers the tensor once and records each consumer with ``addUser``.

        Parameters
        ----------
        constant : gs.Constant
            graphsurgeon constant tensor to register
        name : str
            Name of the ConstantBuffer to be registered
        _type : Optional[Type[Pointer]]
            Optional type assignment of the registered ConstantBuffer

        Returns
        -------
        str
            Returns the name of the newly registed ConstantBuffer

        """
        assert len(constant.outputs) <= 1, f"Constant {constant.name} has more than one output"

        name = name if name is not None else constant.name

        # LMACAN: The shape needs to be copied into a tuple for pickling to work. Don't ask me why..
        buffer = self.constant_buffer_cls(name, tuple(constant.shape), constant.values)
        self.add(buffer, 'global')

        if _type is not None:
            self.annotate_type(name, _type)

        return name

    def add_user(self, name: str, node: gs.Node):
        """Adds an operator's name to the _user list of a VariableBuffer in the context

        Parameters
        ----------
        name : str
            Name of the VariableBuffer that gets used by the node
        node : gs.Node
            graphsurgeon Node of the operator

        """

        _buffer = self.lookup(name)
        if node.name not in _buffer._users:
            _buffer._users.append(node.name)
        if self.is_local(_buffer.name):
            self.local_objects[_buffer.name] = _buffer
        else:
            self.global_objects[_buffer.name] = _buffer

    def annotate_type(self, name: str, _type: type[Pointer]):
        """Annotates a Deeploy-type pointer on the _type field of a VariableBuffer

        Parameters
        ----------
        name : str
            Name of the VariableBuffer to annotate
        _type : Type[Pointer]
            Type of the Deeploy-type pointer to annotate the
            VariableBuffer with

        """
        obj = self.lookup(name)
        obj._type = _type
        obj._instance = _type(name, ctxt = self)

    def copy(self) -> NetworkContext:
        """Return a shallow copy of this NetworkContext

        """
        return copy.copy(self)


class NodeParser():
    """Deeploy's core Parser class. Analyzes network nodes and evaluates whether they can be mapped by it.

    """

    def __init__(self):
        self.op_repr: OperatorRepresentation = {
        }  #: Dict[str, Any]: The internal representation of the operator this parser has analyzed that describes all relevant attributes of the node to be used by code generation

    @abstractmethod
    def parse_node(self, node: gs.Node) -> bool:
        """Parser-specific method to-be-implemented. Given a graphsurgeon node, this method returns whether its attributes are mappable by this parser.

        Parameters
        ----------
        node : gs.Node
            Graphsurgeon node to be evaluated

        Returns
        -------
        bool
            False if any attribute in the node cannot be mapped
            correctly.

        """
        return True

    @abstractmethod
    def parse_node_ctxt(self,
                        ctxt: NetworkContext,
                        node: gs.Node,
                        channels_first: bool = True) -> tuple[NetworkContext, bool]:
        """Parses the node's input and output tensors, and adds them to its operatorRepresentation. May also be used to assert certain input- and output-level characteristics like correct dimensions.

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Node to be analyzed
        channels_first : bool
            Flag to indicate whether tensor dimensions are expected to
            be in CxHxW layout (true) or HxWxC layout (false)

        Returns
        -------
        Tuple[NetworkContext, bool]
            Tuple of the updated NetworkContext and return boolean to
            indicate whether the node, including it's IO tensors can
            be mapped.

        """

        return ctxt, True

    @classmethod
    def parse_inputs(cls, ctxt: NetworkContext, node: gs.Node) -> NetworkContext:
        """DONT OVERRIDE - Takes care of hoisting IO tensors into the NetworkContext. Also verifies
        that all inputs have been registered and the output has not been registered.

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Node whose IO tensors should be hoisted

        Returns
        -------
        NetworkContext
            Updated NetworkContext with hoisted IO tensors

        """
        data_in_buffers = []
        for input_node in node.inputs:
            data_in = input_node.name

            # Hoist constant inputs
            if type(input_node) == gs.ir.tensor.Constant and not ctxt.is_global(data_in):
                ctxt.hoist_constant(input_node)
            else:
                local_buffer = ctxt.lookup(data_in)
                data_in_buffers.append(local_buffer.name)

            ctxt.add_user(data_in, node)

        return ctxt

    @classmethod
    def parse_outputs(cls, ctxt: NetworkContext, node: gs.Node) -> NetworkContext:
        """DONT OVERRIDE - registers the output tensor of the operator

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Operator whose outputs should be parsed

        Returns
        -------
        NetworkContext
            Updated NetworkContext

        """
        output_nodes = node.outputs
        output_names = [node.name for node in output_nodes]

        for node, name in zip(output_nodes, output_names):
            if not ctxt.is_global(name):
                nb = ctxt.variable_buffer_cls(name = name, shape = node.shape)
                ctxt.add(nb, 'local')
            else:
                nb = ctxt.lookup(name)

        return ctxt

    @staticmethod
    def _unpack_const(attr) -> int | float:
        """DON'T OVERRIDE - Helper function to get a Python scalar from an ONNX attribute.
        The attributes can be a Python or numpy scalar, a string, a numpy array or a Constant tensor.
        Arrays and tensors must hold exactly one value (numpy 2 no longer converts them implicitly).
        """
        if isinstance(attr, gs.Constant):
            attr = attr.values
        return np.asarray(attr).item()

    # Don't touch this
    def parse(self,
              ctxt: NetworkContext,
              node: gs.Node,
              default_channels_first: bool = True,
              io_parse: bool = True) -> tuple[NetworkContext, bool]:
        """DONT OVERRIDE - Uses other NodeParser functions to implement a full parsing passing of the node

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Node to be parsed
        default_channels_first : bool
            The default `channels_first` value if none is provided by the node's attributes
        ioParse : bool
            Flag to indicate whether to go through IO parsing or not

        Returns
        -------
        Tuple[NetworkContext, bool]
            Returns updated NetworkContext and flag to indicate
            success

        """
        self.op_repr = {}

        if "channels_first" in node.attrs:
            self.op_repr['channels_first'] = node.attrs['channels_first']
        else:
            self.op_repr['channels_first'] = default_channels_first

        ret = self.parse_node(node)

        if not ret:
            return ctxt, False

        if io_parse:
            ctxt = ctxt.copy()
            ctxt = self.parse_inputs(ctxt, node)
            ctxt = self.parse_outputs(ctxt, node)

        return ctxt, True


class NodeTypeChecker():
    """Implements type checking according to user-defined rules to assign Deeploy-types to the Python-typed input graph

    """

    def __init__(self, input_types: Sequence[type[Pointer]], output_types: Sequence[type[Pointer]]):
        """Generate a type checking rule

        Parameters
        ----------
        input_types : Sequence[Type[Pointer]]
            Ordered sequence of Deeploy-types that should be assigned
            to the operator's Python-typed input tensor
        output_types : Sequence[Type[Pointer]]
            Ordered sequence of Deeploy-types that should be assigned
            to the operator's Python-typed input tensor

        """

        self.input_types = input_types
        self.output_types = output_types

        self.type_dict: dict[str, type[Pointer]] = {
        }  #: Dict[str, Type[Pointer]]: Stores the type assignment of the input and output tensors, mapping them to the names defined by the NodeParser

    def check_output_type(self, inputs: list[VariableBuffer], op_repr: OperatorRepresentation) -> bool:
        """TypeCheck method to-be-implemented. Returns whether the type checking rule is met or not

        Parameters
        ----------
        inputs : List[VariableBuffer]
            Ordered list of operator inputs to be used for inferring
            the output type
        operatorRepresentation : OperatorRepresentation
            NodeParser's operatorRepresentation

        Returns
        -------
        bool
            True if output type can be assigned as defined in
            output_types

        """
        return True

    def type_infer_output(self, ctxt: NetworkContext, node: gs.Node, op_repr: OperatorRepresentation) -> NetworkContext:
        """DONT OVERRIDE - Annotates each VariableBuffer in the NetworkContext corresponding to an output of the operator with this rule's output types.

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Node whose outputs should be annotated
        operatorRepresentation : OperatorRepresentation
            NodeParser's operatorRepresentation

        Returns
        -------
        NetworkContext
            Updated NetworkContext

        """
        new_ctxt = ctxt.copy()

        inputs = [ctxt.lookup(input_node.name) for input_node in node.inputs]
        output_names = [node.name for node in node.outputs]

        output_types = self.output_types

        for name, output_type in zip(output_names, output_types):
            new_ctxt.annotate_type(name, output_type)

        return new_ctxt

    def type_check_node_inputs(self, ctxt: NetworkContext, node: gs.Node) -> bool:
        """DONT OVERRIDE - Type checks all input nodes to confirm they either already are assigned the correct type or their type can be statically upcast to the rule's input types

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Node whose inputs should be analyzes

        Returns
        -------
        bool
            Whether the input's types match the rule's requirements

        """
        ret_check = True

        for input_node, _type in zip(node.inputs, self.input_types):
            reference = ctxt.lookup(input_node.name)

            if not isinstance(reference, VariableBuffer):
                return False

            # Absent optional input: zero-sized placeholder, nothing to type check
            if hasattr(reference, "values") and reference.values.size == 0:
                continue

            if hasattr(reference, "values"):
                ret_check &= _type.referenced_type.check_promotion(reference.values)
            else:
                if ctxt.is_global(input_node.name):
                    ret_check &= _type.referenced_type.partial_order_upcast(reference._type.referenced_type)

                    if ret_check:
                        reference._type = _type
                        reference._instance = _type(input_node.name, ctxt)
                else:
                    ret_check &= reference._type.referenced_type == _type.referenced_type
        return ret_check

    def type_infer_global_ctxt(self, ctxt: NetworkContext, node: gs.Node) -> NetworkContext:
        for input_node, _type in zip(node.inputs, self.input_types):
            if isinstance(ctxt.lookup(input_node.name), ConstantBuffer):
                reference = ctxt.lookup(input_node.name)

                # Absent optional input: zero-sized placeholder, nothing to infer
                if reference.values.size == 0:
                    continue

                if not _type.referenced_type.check_promotion(reference.values):
                    raise Exception(f"Can't cast {reference} to {_type}!")

                ctxt.annotate_type(input_node.name, _type)

        return ctxt

    def annotate_dict(self, ctxt: NetworkContext, node: gs.Node, op_repr: OperatorRepresentation):
        """Store the inferred typing information into the rule's type dict

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Operator whose inputs and outputs should be considered
        operatorRepresentation : OperatorRepresentation
            The NodeParser's operatorRepresentation

        """
        env = [node.name for node in node.inputs + node.outputs]
        for key, value in op_repr.items():
            # check if the referenced buffer is in the environment
            if isinstance(value, str) and value in env:
                self.type_dict[key + '_type'] = ctxt.lookup(value)._type

    def type_check(self, ctxt: NetworkContext, node: gs.Node,
                   op_repr: OperatorRepresentation) -> tuple[NetworkContext, bool]:
        """DONT OVERRIDE - Uses other NodeTypeChecker methods to implement full type inference on a single node

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Node that should be used for type inference
        operatorRepresentation : OperatorRepresentation
            The NodeParser's operatorRepresentation

        Returns
        -------
        Tuple[NetworkContext, bool]
            Updated NetworkContext and whether type inference was
            successful with this rule.

        """
        new_ctxt = ctxt.copy()

        if not self.type_check_node_inputs(new_ctxt, node):
            return ctxt, False

        if not self.check_output_type(node.inputs, op_repr):
            return ctxt, False

        new_ctxt = self.type_infer_global_ctxt(new_ctxt, node)
        new_ctxt = self.type_infer_output(new_ctxt, node, op_repr)
        self.annotate_dict(new_ctxt, node, op_repr)
        return (new_ctxt, True)

    def signature(self) -> str:
        input_types_str = ", ".join([_type.referenced_type.type_name for _type in self.input_types])
        output_types_str = ", ".join([_type.referenced_type.type_name for _type in self.output_types])
        return f"({input_types_str}) -> {output_types_str}"


class ExecutionBlock():
    """Deeploy abstraction to represent a operator whose kernel has been determined. Mostly used to apply various code transformations, and, finally, generate C Code

    """

    def __init__(self, operator_code_snippet: CodeSnippet | None = None):
        """Initialize a new ExecutionBlock object from a CodeSnippet

        Parameters
        ----------
        codeSnippet : Optional[CodeSnippet]
            NodeTemplate + operatorRepresentation combination that makes up this
            ExecutionBlock
        """
        if operator_code_snippet is not None:
            self.code_snippets = deque([operator_code_snippet])
        else:
            self.code_snippets = deque(
                []
            )  #: Sequence[CodeSnippet]: ordered list of code snippets that need to be generated to implemented the associated operator

        self.pattern_memory_constraint: Optional = None  #: Optional[PatternMemoryConstraint]: Tiling information of the operator which is annotated in the midend

    def add_left(self, template: NodeTemplate, op_repr: OperatorRepresentation):
        """Adds a code snippet that is generated BEFORE any of the other code snippets in this ExecutionBlock

        Parameters
        ----------
        template : NodeTemplate
            NodeTemplate that represents the code snippet to be added
        operatorRepresentation : OperatorRepresentation
            Dictionary that holds all expressions to generate code
            from the template


        """
        self.code_snippets.appendleft(CodeSnippet(template, op_repr))

    def add_right(self, template: NodeTemplate, op_repr: OperatorRepresentation):
        """Adds a code snippet that is generated AFTER any of the other code snippets in this ExecutionBlock

        Parameters
        ----------
        template : NodeTemplate
            NodeTemplate that represents the code snippet to be added
        operatorRepresentation : OperatorRepresentation
            Dictionary that holds all expressions to generate code
            from the template

        """

        self.code_snippets.append(CodeSnippet(template, op_repr))

    def hoisting(self, ctxt: NetworkContext, **kwargs) -> tuple[NetworkContext, list[str]]:
        """Helper function to run the underlying NodeTemplate's hooks to add TransientBuffers into the NetworkContext and call their alignToContext methods

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext

        Returns
        -------
        Tuple[NetworkContext, List[str]]
            Updated NetworkContext and a list of newly registered
            buffer names

        """

        transient_buffers = []
        context_buffers = []

        for idx, code_snippet in enumerate(self.code_snippets.copy()):

            template, op_repr = code_snippet.template, code_snippet.op_repr

            new_ctxt, op_repr, _transient_buffers = template.hoist_transient_buffers(ctxt, {**op_repr, **kwargs})
            new_ctxt, op_repr, _context_buffers = template._align_to_context(new_ctxt, {**op_repr, **kwargs})

            self.code_snippets[idx].op_repr.update(op_repr)
            transient_buffers += _transient_buffers
            context_buffers += _context_buffers

        return new_ctxt, transient_buffers + context_buffers

    @staticmethod
    def _mangle_op_repr(ctxt: NetworkContext, op_repr: OperatorRepresentation) -> OperatorRepresentation:
        mangled_op_repr = {}

        for key, value in op_repr.items():
            if ctxt.is_buffer(value):
                mangled_op_repr[key] = ctxt._mangle(value)
            else:
                mangled_op_repr[key] = value

        return mangled_op_repr

    def generate(self, ctxt: NetworkContext, **kwargs) -> str:
        """Generates the code for all registered NodeTemplates and joins it to construct a single snippet

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext

        Returns
        -------
        str
            Code snippet that represent the entire ExecutionBlock

        """

        return ("\n").join([
            code_snippet.template.generate(ExecutionBlock._mangle_op_repr(ctxt, {
                **code_snippet.op_repr,
                **kwargs
            })) for code_snippet in self.code_snippets
        ])


class NodeBinding():
    """Deeploy's class to bind individual NodeTypeChecker objects to NodeTemplate and associate a CodeTransformation.

    """

    def __init__(self, type_checker: NodeTypeChecker, template: NodeTemplate, code_transformer: CodeTransformation):
        self._type_checker = type_checker  #: NodeTypeChecker: The NodeTypeChecker that verifies the kernel template's signature can be matched to the node
        self.template = template  #: NodeTemplate: The kernel template you want to bind
        self._execution_block: ExecutionBlock = ExecutionBlock(
        )  #: ExecutionBlock: The executionBlock that will be built from the NodeTemplate
        self._node_name: str
        self.buffers: list[VariableBuffer] = []
        self.code_transformer: CodeTransformation = code_transformer

    def __repr__(self):
        return f"{self.template.__class__.__name__}{self._type_checker.signature()}"

    @property
    def type_checker(self):
        """Read-only wrapper around the encapsulated type checker
        """
        return self._type_checker

    @property
    def execution_block(self):
        """Read-only wrapper around the encapsulated execution block
        """
        return self._execution_block

    @property
    def node_name(self):
        """Read-only wrapper around the encapsulated node's name
        """
        return self._node_name

    def early_binding(self, ctxt: NetworkContext, node: gs.Node, op_repr: OperatorRepresentation) -> NetworkContext:
        """Initializes the executionBlock with the NodeTemplate

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            The operator this NodeBinding is associated with
        operatorRepresentation : OperatorRepresentation
            The NodeParser's operatorRepresentation

        Returns
        -------
        NetworkContext
            Updated NetworkContext

        """
        self.execution_block.add_left(self.template, op_repr)
        self._node_name = op_repr['nodeName']
        return ctxt

    def type_check(self, ctxt: NetworkContext, node: gs.Node,
                   op_repr: OperatorRepresentation) -> tuple[NetworkContext, bool]:
        """Runs the binding-level typechecker on a node

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            The node to be typechecked
        operatorRepresentation : OperatorRepresentation
            The NodeParser's operatorRepresentation

        Returns
        -------
        Tuple[NetworkContext, bool]
            Updated and NetworkContext and true if the typing rule
            matches the node

        """

        new_ctxt, ret = self.type_checker.type_check(ctxt.copy(), node, op_repr)
        if ret:
            log.debug(f" {SUCCESS_MARK} Type check passed for {self}")
            return new_ctxt, True
        else:
            log.debug(f" {FAILURE_MARK} Type check failed for {self}")

        return ctxt, False

    def bind(self, ctxt: NetworkContext, node: gs.Node,
             op_repr: OperatorRepresentation) -> tuple[NetworkContext, list[str], bool]:
        """Initializes the executionBlock and hoist all necessary transient buffers of the underlying NodeTemplate

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            The node that should be bound
        operatorRepresentation : OperatorRepresentation
            The NodeParser's operatorRepresentation
        Returns
        -------
        Tuple[NetworkContext, List[str], bool]
            Updated NetworkContext, a list of names of transient
            buffers that were hoisted and true if binding succeeded

        """
        new_ctxt = self.early_binding(ctxt, node, op_repr)
        new_ctxt, buffers = self.execution_block.hoisting(new_ctxt, **self.type_checker.type_dict)

        for _buffer in buffers:
            new_ctxt.lookup(_buffer)._users.append(self._node_name)

        return new_ctxt, [], True

    def code_transform(self, ctxt: NetworkContext, verbose: CodeGenVerbosity = _no_verbosity):
        """Applies the CodeTransformer's passes on the executionBlock

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        verbose : CodeGenVerbosity
            Verbosity options to control code generation

        """
        ctxt, self._execution_block = self.code_transformer.transform(ctxt, self.execution_block, self.node_name,
                                                                      verbose)
        return ctxt

    def generate(self, ctxt: NetworkContext) -> list[str]:
        """Generates C Code from the encapsulated executionBlock

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext

        Returns
        -------
        List[str]
            A list of C Code snippets to be pasted into the final
            program

        """
        node_call = self.execution_block.generate(ctxt, **self.type_checker.type_dict)
        return [node_call]


class NodeMapper():
    """Deeploy class to link a NodeParser and several NodeBindings
    """

    def __init__(self, parser: NodeParser, bindings: list[NodeBinding]):
        self.parser = parser  #: NodeParser: The NodeParser object which is used to determine whether an operator may be bound to one of the associated bindings
        self.bindings = bindings  #: List[NodeBinding]: All possible bindings that correspond to the linked parser

        self.binder: NodeBinding  #: NodeBinding: The currently chosen NodeBinding
        self.bound = False  #: bool: Indicates whether a binder has been chosen or not

        self.discarded_bindings = set()  #: Set[NodeBinding]: Set of all bindings which have been tried unsuccessfully.

    def __repr__(self):
        bindings_str = "\n  ".join([repr(binding) for binding in self.bindings])
        return f"{self.parser.__class__.__name__} [\n  {bindings_str}\n]"

    # Don't override this. Parses the networks with the correct data type
    def _parse(self,
               ctxt: NetworkContext,
               node: gs.Node,
               default_channels_first: bool = True,
               io_parse: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = self.parser.parse(ctxt.copy(), node, default_channels_first, io_parse)
        if ret:
            log.debug(f" {SUCCESS_MARK} Parser {self.parser.__class__.__name__} succeeded")
            return new_ctxt, True
        else:
            log.debug(f" {FAILURE_MARK} Parser {self.parser.__class__.__name__} failed")

        return ctxt, False

    def _parse_ctxt(self,
                    ctxt: NetworkContext,
                    node: gs.Node,
                    default_channels_first: bool = True) -> tuple[NetworkContext, bool]:

        new_ctxt, ret = self.parser.parse_node_ctxt(ctxt.copy(), node, default_channels_first)
        if ret:
            log.debug(f" {SUCCESS_MARK} Context parsing succeeded with {self.parser.__class__.__name__}")
        else:
            log.debug(f" {FAILURE_MARK} Context parsing failed with {self.parser.__class__.__name__}")
        return (new_ctxt, ret)

    def bindings_exhausted(self) -> bool:
        """Returns whether all bindings have been tried

        Returns
        -------
        bool
            True is no more bindings are possible

        """
        return len(self.discarded_bindings) == len(self.bindings)

    def discard_current_binder(self):
        """Discards the binder object

        """
        self.discarded_bindings.add(self.binder)
        self.binder = None
        self.bound = False

    def reset_discarded_bindings(self):
        """Reset the discardedBindings set

        """
        self.discarded_bindings = set()

    def type_check(self, ctxt: NetworkContext, node: gs.Graph) -> tuple[NetworkContext, bool]:
        """Tries to elect a binder object whose typeChecker allows the node configuration

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Graph
            The node that is being evaluated

        Returns
        -------
        Tuple[NetworkContext, bool]
            Updated NetworkContext and bool to indicate success or
            failure

        """

        for idx, binder in enumerate(self.bindings):

            if binder in self.discarded_bindings:
                continue

            new_ctxt, ret = binder.type_check(ctxt.copy(), node, self.parser.op_repr)

            if not ret:
                self.discarded_bindings.add(binder)
                continue

            self.binder = binder
            return new_ctxt, True

        log.debug(f" ‼ All {len(self.bindings)} bindings exhausted for {self.parser.__class__.__name__}")
        return ctxt, False

    # Don't override this. This should annotate the output node with the correct data type
    # SCHEREMO: Currently simply binds the first viable binding
    def bind(self, ctxt: NetworkContext, node: gs.Node) -> tuple[NetworkContext, list[str], bool]:
        """Invokes the binder's bind method to setup the executionBlock and buffer hoisting

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            Node that should be bound

        Returns
        -------
        Tuple[NetworkContext, List[str], bool]
            Updated NetworkContext, list of hoisted TransientBuffers'
            names, boolean to indicate success or failure

        """

        new_ctxt, transient_buffers, ret = self.binder.bind(ctxt.copy(), node, self.parser.op_repr)
        if not ret:
            return ctxt, [], False

        self.bound = True

        return new_ctxt, transient_buffers, True

    def generate(self, ctxt: NetworkContext) -> list[str]:
        """Generates the C Code of the binder elected by this mapper

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext

        Returns
        -------
        List[str]
            Returns a list of code snippets that correspond to the
            operator's invocation

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if no binder has been elected or the
            binder has not been bound yet.

        """
        if not self.bound:
            raise RuntimeError("Bind layer before generating code!")
        return self.binder.generate(ctxt)


class ONNXLayer():
    """Deeploy abstraction to represent one operator in an ONNX graph
    """

    def __init__(self, maps: list[NodeMapper]):
        self.maps = maps  #: List[NodeMapper]: All potential mappings of an ONNX Layer

        self.mapper: NodeMapper  #: NodeMapper: The currently elected NodeMapper to represent this layer
        self.discarded_mappers: set[NodeMapper] = set(
        )  #: Set[NodeMapper]: Set of all NodeMappers which cannot be used to represent this layer
        self.node: gs.Node = None  #: gs.Node: The represented operator

    def __repr__(self):
        maps_str = "\n  ".join([repr(mapper) for mapper in self.maps])
        return f"{self.__class__.__name__}(maps=[\n  {maps_str}\n])"

    def compute_ops(self):
        """Returns the number of operations (1 MAC = 2 Ops) of this operator
        """
        assert self.mapper is not None, "To compute Ops, network must first be parsed!"

        return 0

    # Override this for broadcasting support
    # Returns a tuple of new, broadcasted inputShapes and outputShapes
    def compute_shapes(self, input_shapes: Shape, output_shapes: Shape, op_repr: OperatorRepresentation,
                       channels_first: bool) -> tuple[Shape, Shape]:
        """Takes input and output shapes from the graph-representation and broadcasts them to a predefined layout

        Parameters
        ----------
        inputShapes : Shape
            Graph-level input shape
        outputShapes : Shape
            Graph-level output shapes
        operatorRepresentation : OperatorRepresentation
            The node's operatorRepresentation
        channels_first : bool
            Whether this operator's data layout is in CxHxW (true) or
            HxWxC (false) layout

        Returns
        -------
        Tuple[Shape, Shape]
            Returns broadcasted shapes

        """
        return (input_shapes, output_shapes)

    def broadcast(self, ctxt: NetworkContext, default_channels_first: bool = True) -> (NetworkContext):
        """Broadcasts the operator's shapes and updates the NetworkContext

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        default_channels_first : bool
            Whether the default layout if channels-first or not

        Returns
        -------
        (NetworkContext)
            Updated NetworkContext

        Raises
        ------
        KeyError
            Raises a KeyError if any tensor required is not found in
            the NetworkContext
        RuntimeError
            Raises a RuntimeError if any tensor's shape could not be
            broadcast to the target shape

        """
        input_shapes = [ctxt.lookup(node.name).shape for node in self.node.inputs]
        output_shapes = [ctxt.lookup(node.name).shape for node in self.node.outputs]

        if not "channels_first" in self.mapper.parser.op_repr:
            channels_first = default_channels_first
        else:
            channels_first = self.mapper.parser.op_repr['channels_first']

        new_input_shapes, new_output_shapes = self.compute_shapes(input_shapes, output_shapes,
                                                                  self.mapper.parser.op_repr, channels_first)

        for node, new_shape in zip(self.node.inputs + self.node.outputs,
                                   new_input_shapes + new_output_shapes,
                                   strict = True):
            if ctxt.is_local(node.name):
                ctxt.local_objects[node.name].shape = new_shape
                # Update shape of tensors in onnx graph
                node.shape = new_shape

                # WIESEP: It is possible that the type was not yet set, so we assume some default type
                # At this state, we assume that all local buffers are float32 type inference is not yet done.
                if node.dtype is None:
                    node.dtype = np.float32

            elif ctxt.is_global(node.name):
                ctxt.global_objects[node.name].shape = new_shape
                if isinstance(ctxt.global_objects[node.name], ConstantBuffer):

                    # If the number of elements is equal, reshape
                    if np.prod(ctxt.global_objects[node.name].values.shape) == np.prod(new_shape):
                        ctxt.global_objects[node.name].values.reshape(new_shape)
                    # The number of elements SHOULD be lower, and we broadcast
                    else:
                        try:
                            ctxt.global_objects[node.name].values = np.broadcast_to(
                                ctxt.global_objects[node.name].values, new_shape)
                        except:
                            raise RuntimeError(
                                f"Could not broadcast {node.name} from {ctxt.global_objects[node.name].values.shape} to {new_shape}!"
                            )

            else:
                raise KeyError(f'Expected node {node.name} to be in context!')

        return ctxt

    # Don't override - binds the layer to a node
    def __call__(self, node: gs.Node):
        _copy = copy.deepcopy(self)
        _copy.node = node
        return _copy

    def discard_current_mapper(self):
        """Discard the current Mapper

        """
        self.discarded_mappers.add(self.mapper)
        self.mapper = None

    def reset_discarded_mappers(self):
        """Reset all discarded mappers

        """
        for mapper in self.maps:
            mapper.reset_discarded_bindings()
        self.discarded_mappers = set()

    def parse(self, ctxt: NetworkContext, default_channels_first: bool) -> tuple[NetworkContext, bool]:
        """Iterate through all possible mappers and elect the first one that work

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        default_channels_first : bool
            Whether the default layout if channels-first or not

        Returns
        -------
        Tuple[NetworkContext, bool]
            Updated NetworkContext and boolean to indicate success or
            failure


        """

        io_parse = True

        # iterate through all possible mappings and return the first that works
        for idx, mapper in enumerate(self.maps):

            if mapper in self.discarded_mappers:
                log.debug(f" ⏭️  Skipping mapper {idx}: {mapper.parser.__class__.__name__} (previously discarded)")
                continue

            new_ctxt = ctxt.copy()

            new_ctxt, ret = mapper._parse(new_ctxt, self.node, default_channels_first, io_parse)

            io_parse = not ret

            if not ret:
                self.discarded_mappers.add(mapper)
                continue

            self.mapper = mapper

            # Perform broadcasting
            self.broadcast(new_ctxt, default_channels_first)

            new_ctxt, ret = mapper._parse_ctxt(new_ctxt, self.node, default_channels_first)

            if not ret:
                log.debug(f" {FAILURE_MARK} Context parsing failed for {mapper.parser.__class__.__name__}")
                self.discarded_mappers.add(mapper)
                continue

            self.mapper.parser.op_repr['nodeOp'] = self.node.op
            self.mapper.parser.op_repr['nodeName'] = self.node.name

            return new_ctxt, True

        log.debug(f" All {len(self.maps)} mappers exhausted for '{self.node.name}'")
        return ctxt, False

    def _broadcast_to_np_type(self, ty: type[BaseType]):

        def _broadcast_integer(immediate_type: type[IntegerImmediate]):
            prefix = "int" if immediate_type.signed else "uint"
            return np.dtype(getattr(np, prefix + str(immediate_type.type_width)))

        def _broadcast_float(immediate_type: type[FloatImmediate]):
            return np.dtype(getattr(np, "float" + str(immediate_type.type_width)))

        immediate_type = ty.referenced_type if issubclass(ty, Pointer) and hasattr(ty, "referenced_type") else ty
        if issubclass(immediate_type, IntegerImmediate):
            return _broadcast_integer(immediate_type)
        if issubclass(immediate_type, FloatImmediate):
            return _broadcast_float(immediate_type)

        return None

    def type_check(self, ctxt: NetworkContext) -> tuple[NetworkContext, bool]:
        """Invokes the mapper's typeCheck method

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext

        Returns
        -------
        Tuple[NetworkContext, bool]
            Updated NetworkContext and boolean to indicate success or
            failure

        """
        if not hasattr(self, 'mapper') or self.mapper is None:
            log.debug(f" {FAILURE_MARK} ONNXLayer.typeCheck() - No mapper selected for '{self.node.name}'")
            return ctxt, False

        new_ctxt = ctxt.copy()
        new_ctxt, ret = self.mapper.type_check(new_ctxt, self.node)

        if ret:
            return new_ctxt, True

        return ctxt, ret

    def bind(self, ctxt: NetworkContext) -> tuple[NetworkContext, bool]:
        """Attempt to bind the mapper; discard mapper if binding does not work

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext

        Returns
        -------
        Tuple[NetworkContext, bool]
            Updated NetworkContext and boolean to indicate success or
            failure
        """

        new_ctxt = ctxt.copy()
        new_ctxt, _, ret = self.mapper.bind(new_ctxt, self.node)

        if ret:
            # Update onnx graph with name of the template class
            self.node.attrs['mapping'] = str(self.mapper.binder.template.__class__).split("'")[1]

            # Update shapes and types of tensors in onnx graph based on type inference after binding
            for node in (self.node.inputs + self.node.outputs):
                if ctxt.is_local(node.name):
                    node.shape = ctxt.local_objects[node.name].shape
                    np_type = self._broadcast_to_np_type(ctxt.local_objects[node.name]._type)
                    if np_type is not None:
                        node.dtype = np_type
                elif ctxt.is_global(node.name) and hasattr(ctxt.global_objects[node.name], '_type'):
                    np_type = self._broadcast_to_np_type(ctxt.global_objects[node.name]._type)
                    if isinstance(ctxt.global_objects[node.name], ConstantBuffer):
                        if isinstance(node, gs.Constant) and np_type is not None:
                            node.values = node.values.astype(np_type)
                            node.export_dtype = np_type
                    else:
                        node.shape = ctxt.global_objects[node.name].shape
                        if np_type is not None:
                            node.dtype = np_type

            # WIESEP: Compute number of ops only after binding.
            self.mapper.parser.op_repr['nodeOps'] = int(self.compute_ops())
            return new_ctxt, True

        self.discarded_mappers.add(self.mapper)
        return ctxt, False

    def code_transform(self, ctxt: NetworkContext, verbose: CodeGenVerbosity = _no_verbosity) -> NetworkContext:
        """Apply CodeTransformations to associated mapper's binder

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        verbose : CodeGenVerbosity
            CodeGenVerbosity object to control verbosity of generated
            code
        Returns
        -------
        Tuple[NetworkContext, bool]
            Updated NetworkContext

        """
        new_ctxt = self.mapper.binder.code_transform(ctxt, verbose)
        return new_ctxt

    def generate(self, ctxt: NetworkContext) -> tuple[NetworkContext, list[str]]:
        """Invoke mapper's generate method

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext

        Returns
        -------
        Tuple[NetworkContext, List[str]]
            Updated NetworkContext and flag to indicate success

        """

        call = self.mapper.generate(ctxt)

        generated_code = [call]
        return (ctxt, generated_code)


class TopologyOptimizationPass():
    """Abstract pass object which modifies an ONNX graph

    """

    def __init__(self):
        pass

    def apply(self, graph: gs.Graph) -> tuple[gs.Graph]:
        """Applies a transformation to a graph

        Parameters
        ----------
        graph : gs.Graph
            The neural network being deployed

        Returns
        -------
        Tuple[gs.Graph]
            A modified version of the neural network graph

        """
        return graph


class TopologyOptimizer():
    """Wrapper object to apply multiple TopologyOptimizationPasses sequentially

    """

    def __init__(self, passes: list[TopologyOptimizationPass], name: str = "TopologyOptimizer"):
        self.name = name
        self.passes = passes

    def optimize(self, graph: gs.Graph) -> tuple[gs.Graph]:
        """Applies passes sequentially

        Parameters
        ----------
        graph : gs.Graph
            Current neural network graph

        Returns
        -------
        Tuple[gs.Graph]
            Modified neural network graph

        """
        for _pass in self.passes:
            start_time = time.perf_counter()
            graph = _pass.apply(graph)
            graph.cleanup().toposort()
            end_time = time.perf_counter()
            log.debug(f" - Applied {_pass.__class__.__name__} ({(end_time - start_time)*1E3:.3f} ms)")
        return graph


class NetworkOptimizationPass(TopologyOptimizationPass):
    """Pass to update the NetworkContext and Neural Network Graph in one go
    """

    def apply(self, ctxt: NetworkContext, graph: gs.Graph) -> tuple[NetworkContext, gs.Graph]:
        """The method to update context and graph

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        graph : gs.Graph
            Current Neural Network graph

        Returns
        -------
        Tuple[NetworkContext, gs.Graph]:
            Updated context and graph

        """
        return ctxt, graph


class NetworkOptimizer(TopologyOptimizer):
    """Wrapper class to run multiple NetworkOptimizationPasses sequentially
    """

    def optimize(self, ctxt: NetworkContext, graph: gs.Graph) -> tuple[NetworkContext, gs.Graph]:  # type: ignore
        """Apply passes sequentially

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        graph : gs.Graph
            Current Neural Network graph

        Returns
        -------
        Tuple[NetworkContext, gs.Graph]: # type: ignor
            Update context and graph

        """
        for _pass in self.passes:
            ctxt, graph = _pass.apply(ctxt, graph)  # type: ignore
            graph.cleanup().toposort()
        return ctxt, graph


class CodeTransformationPass():
    """Pass Object to update code generation; may either modify an executionBlock's existing code snippets or add new code snippets to an executionBlock
    """

    def __init__(self):
        pass

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        """Apply the CodeTransformation to an ExecutionBlock

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        executionBlock : ExecutionBlock
            ExecutionBlock whose code you'd like to transform
        name : str
            Graph node name of the operator being targetted
        verbose : CodeGenVerbosity
            Control the verbosity of code generation

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            Updated NetworkContext and ExecutionBlock

        """
        return ctxt, execution_block


class CodeTransformation():
    """Wrapper object to run multiple CodeTransformations sequentially

    """

    def __init__(self, passes: list[CodeTransformationPass]):
        self.passes = passes

    def transform(self,
                  ctxt: NetworkContext,
                  execution_block: ExecutionBlock,
                  name: str,
                  verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        """Apply passes sequentially to a single ExecutionBlock

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        executionBlock : ExecutionBlock
            ExecutionBlock whose code you'd like to transform
        name : str
            Graph node name of the operator being targetted
        verbose : CodeGenVerbosity
            Control the verbosity of code generation

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            Updated NetworkContext and ExecutionBlock

        """
        for _pass in self.passes:
            ctxt, execution_block = _pass.apply(ctxt, execution_block, name, verbose)
        return ctxt, execution_block


class DeploymentEngine():
    """Deeploy abstraction to represent a compute engine without a complete host system, like an accelerator

    """

    def __init__(self,
                 name: str,
                 mapping: dict[str, ONNXLayer | Callable[[gs.Node], Any]],
                 init_code: str = "",
                 include_list: list[str] = [""]) -> None:
        """Instantiate a new engine

        Parameters
        ----------
        name : str
            Name of this compute engine; must be unique per deployemnt
        Mapping : Dict[str, Union[ONNXLayer, Callable[[gs.Node], Any]]]
            Mapping between operator names and ONNXLayer implementations
        initCode : str
            Static initialization code for this engine
        includeList : List[str]
            List of header files to be included with `#include` directives

        """
        self.name = name  #: str: Name of this compute engine; must be unique per deployemnt
        self.mapping = mapping  #: Mapping between operator names and ONNXLayer implementations
        self.init_code = init_code  # str: Static initialization code for this engine
        self.include_list = include_list  #: List[str]: List of header files to be included with `#include` directives

    def can_execute(self, node: gs.Node) -> bool:
        """Return whether this accelerator can execute an operator

        Parameters
        ----------
        node : gs.Node
            Operator to be checked

        Returns
        -------
        bool
            True if operator can be run on this Engine, False
            otherwise

        """
        return node.op in self.mapping

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}', mappings={list(self.mapping.keys())})"


class DeploymentPlatform():
    """Deeploy abstraction for a complete system, including at least a host core capable of memory allocation

    """

    def __init__(self, engines: list[DeploymentEngine], variable_buffer: type[VariableBuffer],
                 constant_buffer: type[ConstantBuffer], struct_buffer: type[StructBuffer],
                 transient_buffer: type[TransientBuffer]) -> None:
        """Initializes a new deployment platform

        Parameters
        ----------
        engines : List[DeploymentEngine]
            List of all available non-host engines
        variableBuffer : Type[VariableBuffer]
            VariableBuffer subclass with correctly set allocation and
            deallocation templates
        constantBuffer : Type[ConstantBuffer]
            ConstantBuffer subclass with correctly set allocation and
            deallocation templates
        structBuffer : Type[StructBuffer]
            StructBuffer subclass with correctly set allocation and
            deallocation templates
        transientBuffer : Type[TransientBuffer]
            TransientBuffer subclass with correctly set allocation and
            deallocation templates

        """
        assert len(engines) == len(set(engines)), "Duplicate engines are not allowed."
        self.engines = engines  #: List[DeploymentEngine]: A list of all available non-host engines
        self.variable_buffer_cls = variable_buffer
        self.constant_buffer_cls = constant_buffer
        self.struct_buffer_cls = struct_buffer
        self.transient_buffer_cls = transient_buffer

    def __repr__(self) -> str:
        ret_str = f"{self.__class__.__name__}("
        ret_str += f"engines={[e.name for e in self.engines]}, "
        ret_str += f"variableBuffer={self.variable_buffer_cls.__name__}, "
        ret_str += f"constantBuffer={self.constant_buffer_cls.__name__}, "
        ret_str += f"structBuffer={self.struct_buffer_cls.__name__}, "
        ret_str += f"transientBuffer={self.transient_buffer_cls.__name__}"
        ret_str += ")"
        return ret_str


class NetworkContainer():
    """Deeploy abstraction for containing the information needed to describe a complete neural network to be deployed

    """

    def __init__(self,
                 graph: gs.Graph,
                 platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 scheduler: Callable[[gs.Graph], Schedule] = lambda graph: list(graph.nodes),
                 name: str = 'DeeployNetwork',
                 deeploy_state_dir: str = "DeeployState"):
        """Initializes a new NetworkContainer and its NetworkContext

        Parameters
        ----------
        graph : gs.Graph
            Neural network graph to be deployed
        platform : DeploymentPlatform
            DeploymentPlatform being targetted
        inputTypes : Dict[str, Type[Pointer]]
            DataType for each global network input
        scheduler : Callable[[gs.Graph], Schedule]
            Callable that ingests the graph and returns a list of
            operators to execute
        name : str
            Prefix to use in deployment to uniquify tensor names
        deeployStateDir : str
            Path to a directory to dump intermediate outputs


        """
        self.graph = graph
        self.scheduler = scheduler
        self.layer_binding: 'OrderedDict[str, ONNXLayer]' = OrderedDict()
        self.parsed = False
        self.platform = platform
        for engine in self.platform.engines:
            engine.mapping['Constant'] = lambda x: \
                self.ctxt.hoist_constant(x.attrs['value'], x.outputs[0].name, None)

        self.input_types = input_types
        self.name = name

        self.ctxt = NetworkContext(variable_buffer = self.platform.variable_buffer_cls,
                                   constant_buffer = self.platform.constant_buffer_cls,
                                   struct_buffer = self.platform.struct_buffer_cls,
                                   transient_buffer = self.platform.transient_buffer_cls)

        self.deeploy_state_dir = deeploy_state_dir

        self.bound = False
        self.transformed = False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', platform={self.platform.__class__.__name__}, inputTypes={ [v.type_name for k, v in self.input_types.items()]}, scheduler={self.scheduler.__name__})"

    # Don't override this
    def _create_io_bindings(self, ctxt: NetworkContext, graph: gs.Graph):

        for node in graph.inputs:
            data_name = node.name
            data_size = node.shape
            data_type = self.input_types[node.name]
            nb = ctxt.variable_buffer_cls(data_name, data_size)
            nb.is_input = True
            # Global network I/O buffers are externally allocated and live for
            # the entire inference. Marking them live ensures has_live_aliases
            # protects them: a buffer that aliases a network input/output (e.g.
            # a no-op Reshape view) must never be deallocated, or the free would
            # lead to overwrite the still-needed I/O memory.
            nb._live = True

            ctxt.add(nb, 'global')
            ctxt.annotate_type(data_name, data_type)

        for node in graph.outputs:
            data_name = node.name
            data_size = node.shape
            # WIESEP: The shape and type will be parsed from the graph
            nb = ctxt.variable_buffer_cls(data_name, data_size)
            nb.is_output = True
            nb._live = True
            ctxt.add(nb, 'global')

        return ctxt

    def inputs(self) -> list[VariableBuffer]:
        """Return a list of all VariableBuffers that are also global inputs of the network

        Returns
        -------
        List[VariableBuffer]
            Global inputs

        """
        inputs = []

        for tensor in self.graph.inputs:
            if self.ctxt.is_global(tensor.name):
                buffer = self.ctxt.lookup(tensor.name)
                if isinstance(buffer, self.ctxt.variable_buffer_cls) and len(buffer._users) > 0:
                    inputs.append(buffer)

        return inputs

    def outputs(self) -> list[VariableBuffer]:
        """Return a list of all VariableBuffers that are also global outputs of the network

        Returns
        -------
        List[VariableBuffer]
            Global outputs

        """
        outputs = []

        for tensor in self.graph.outputs:
            if self.ctxt.is_global(tensor.name):
                buffer = self.ctxt.lookup(tensor.name)
                if isinstance(buffer, self.ctxt.variable_buffer_cls):
                    outputs.append(buffer)

        return outputs

    def code_transform(self, verbose: CodeGenVerbosity = _no_verbosity):
        """Apply code transformations on every layer's execution block

        Parameters
        ----------
        verbose : CodeGenVerbosity
            Control code generation verbosity

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if the entire network is not bound

        """
        if not self.bound:
            raise RuntimeError('You need to bind the network before transforming code!')

        if self.transformed:
            return

        for name, layer in self.layer_binding.items():
            self.ctxt = layer.code_transform(self.ctxt, verbose)
        self.transformed = True

    def _select_engine(self, node: gs.Node) -> DeploymentEngine:
        if "engine" in node.attrs:
            engine_name = node.attrs["engine"]
            for engine in self.platform.engines:
                if engine.name == engine_name:
                    if node.op not in engine.mapping:
                        raise RuntimeError(f"No mapping found for node {node.name} with op type {node.op} "
                                           f"in explicitly selected engine {engine_name}")
                    return engine
            raise RuntimeError(f"Node {node.name} has an unknown engine {engine_name} assigned")

        for engine in self.platform.engines:
            if node.op in engine.mapping:
                return engine
        raise RuntimeError(f"No mapping found for node {node.name} with op type {node.op}")

    def _bind_layers(self):
        # Create schedule, binding, then parse resulting program for correctness
        self.layer_binding: 'OrderedDict[str, ONNXLayer]' = OrderedDict()

        schedule = self.scheduler(self.graph)
        flat_schedule = []

        for sub_graph in schedule:
            if isinstance(sub_graph, gs.Node):
                flat_schedule.append(sub_graph)
            else:
                flat_schedule += sub_graph

        for node in flat_schedule:
            engine = self._select_engine(node)
            layer = engine.mapping[node.op](node)
            if isinstance(layer, ONNXLayer):
                log.debug(f"   {SUCCESS_MARK} Bind {node.name} to layer {layer.__class__.__name__}")
                self.layer_binding[layer.node.name] = layer

    def _parse_node(self, node: ONNXLayer, ctxt: NetworkContext,
                    default_channels_first: bool) -> tuple[NetworkContext, bool]:
        new_ctxt, parse_pass = node.parse(ctxt.copy(), default_channels_first)

        if not parse_pass:
            return ctxt, False

        return new_ctxt, True

    def _type_check_node(self, node: ONNXLayer, ctxt: NetworkContext) -> tuple[NetworkContext, bool]:
        new_ctxt, layer_bind_success = node.type_check(ctxt)

        if not layer_bind_success:
            return ctxt, False

        return new_ctxt, True

    # Don't override this
    def parse(self, default_channels_first: bool = True) -> bool:
        """Parses the full network by iteratively exploring mapping and binding options with backtracking

        Parameters
        ----------
        default_channels_first : bool
            Whether the default data layout is CxHxW or HxWxC

        Returns
        -------
        bool
            Returns a boolean to indicate whether parsing was
            successful

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if backtracking was exhausted
            without finding a mapping solution

        """

        self.ctxt = NetworkContext(variable_buffer = self.platform.variable_buffer_cls,
                                   constant_buffer = self.platform.constant_buffer_cls,
                                   struct_buffer = self.platform.struct_buffer_cls,
                                   transient_buffer = self.platform.transient_buffer_cls)

        log.debug(" - Create IO Bindings")
        self.ctxt = self._create_io_bindings(self.ctxt, self.graph)

        log.debug(" - Bind Nodes to Layers")
        self._bind_layers()

        ctxt = self.ctxt.copy()

        ctxt_stack = deque()
        scheduled_layer_list = list(self.layer_binding.values())
        idx: int = 0

        deepest_idx = 0

        log.debug(" - Parse and Type Check Network")
        start_time = time.perf_counter()

        iteration_main = 0
        iteration_sub = 0
        iteration_tot = 0
        while (idx < len(scheduled_layer_list)):
            current_layer = scheduled_layer_list[idx]

            # Log current exploration state
            if idx == 0:
                iteration_main += 1
                iteration_tot += 1
                iteration_sub = 0
                log.debug(31 * "-" + f" MAIN ITERATION {iteration_main:<2} " + 31 * "-")

            log.debug(f"[Layer {idx}] Trying '{current_layer.node.name}' (op: {current_layer.node.op})")

            st_ctxt = copy.deepcopy(ctxt)

            new_ctxt, parse_success = self._parse_node(current_layer, ctxt, default_channels_first)

            type_check_success = False
            if parse_success:
                new_ctxt, type_check_success = self._type_check_node(current_layer, new_ctxt)

            if parse_success and type_check_success:
                # SCHEREMO: Continue depth-first exploration
                ctxt_stack.append(st_ctxt)
                ctxt = new_ctxt
                idx = idx + 1
                if idx > deepest_idx:
                    deepest_idx = max(idx, deepest_idx)
                    deepest_ctxt = st_ctxt

            else:
                # SCHEREMO: If we can't find a mapping for the root, we must exit
                if idx == 0:
                    deepest_layer = scheduled_layer_list[deepest_idx]
                    deepest_node_name = deepest_layer.node.name
                    log.debug("-" * 80)
                    log.error("💥 PARSING FAILED - Backtracking exhausted at root!")
                    log.error("=" * 80)
                    log.error(f"🔍 Diagnosis:")
                    log.error(f"   - Deepest successful exploration: Layer {deepest_idx} '{deepest_node_name}'")
                    log.error(
                        f"   - Deepest layer available mappers: {[type(x.parser).__name__ for x in deepest_layer.maps]}"
                    )
                    log.error("=" * 80)
                    raise RuntimeError(
                        f'Did not find adequate mapping for graph! Explored until layer {deepest_layer.__class__.__name__} of node {deepest_node_name}'
                        f'Candidates: {[type(x.parser).__name__ for x in deepest_layer.maps]}. Exhausted backtracking.')

                previous_layer = scheduled_layer_list[idx - 1]
                ctxt = ctxt_stack.pop()

                # Keep options of current layer open - the upstream mapping will change, so we don't know which options are feasible here
                current_layer.reset_discarded_mappers()

                # Update the previous layer, by discarding the current mapper or binder
                if previous_layer.mapper.bindings_exhausted():
                    previous_layer.discard_current_mapper()
                else:
                    previous_layer.mapper.discard_current_binder()

                # SCHEREMO: Rollback one step
                idx = idx - 1
                if idx != 0:
                    iteration_sub += 1
                    iteration_tot += 1
                    log.debug(31 * "-" + f" SUB ITERATION {iteration_main}.{iteration_sub:<2} " + 31 * "-")

        end_time = time.perf_counter()
        log.info(
            f" {SUCCESS_MARK} Parsed network with {len(self.layer_binding)} layers after {iteration_tot} iterations in {(end_time-start_time)*1E3:.3f} ms"
        )
        self.ctxt = ctxt
        self.parsed = True
        return True

    def bind(self) -> bool:
        """Bind the entire network layer-by-layer

        Returns
        -------
        bool
            Return true if binding was successful

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if the network has not been parsed
            of there exists no valid binding

        """
        if not self.parsed:
            raise RuntimeError('You need to parse the network before binding!')

        # SCHEREMO: Implement backtracking here! Currently tries the cheapest branch only!
        new_ctxt = self.ctxt.copy()

        network_bind_success = True
        log.info("- Map Layers to Bindings")
        for name, layer in self.layer_binding.items():

            new_ctxt, layer_bind_success = layer.bind(new_ctxt)
            network_bind_success = network_bind_success and layer_bind_success

            if not network_bind_success:
                raise RuntimeError(f'Could not find a valid binding for the graph')

            log.debug(f" {SUCCESS_MARK} Mapped {layer.node.name} to {layer.mapper.binder}")

        self.bound = True
        self.ctxt = new_ctxt

        return True

    # Don't override this
    def generate_inference_code(self) -> str:
        """Generate the actual inference function for the entire network

        Returns
        -------
        str
            The full inference method

        Raises
        ------
        ValueError
            Raises a RuntimeError if network is not parsed and bound

        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before generating code!')

        call_stack = ''

        for key, node in self.layer_binding.items():
            self.ctxt, code = node.generate(self.ctxt)

            sections = reduce(lambda a, b: a + b, code, [])
            layer_code = reduce(lambda a, b: a + b, sections, "")
            call_stack += "{\n" + layer_code + "\n}\n"

        return call_stack

    # Don't override this
    def generate_global_definition_code(self) -> str:
        """Generate all global definition code for inference

        Returns
        -------
        str
            Global Definition code

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if network is not parsed and bound

        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before generating code!')

        call_stack = reduce(
            lambda a, b: a + b,
            [obj.definition for obj in self.ctxt.global_objects.values() if isinstance(obj, GlobalDefinition)], "")

        return call_stack

    # Don't override this
    def generate_inference_initialization_code(self) -> str:
        """Generate initialization code, including static memory allocation and other setup tasks

        Returns
        -------
        str
            Initialization code

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if network is not parsed and bound

        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before generating code!')

        call_stack = ''
        for node in self.ctxt.local_objects.values():
            # WIESEP: We don't want to initialize the struct buffers as this should be handled by the ArgumentStructGeneration
            if isinstance(node, StructBuffer):
                continue

            name = node.name
            node.name = self.ctxt._mangle(node.name)
            call_stack += node.init()
            node.name = name

        return call_stack

    # Don't override this
    def generate_io_buffer_initialization_code(self) -> str:
        """Generate initialization code for global network inputs and outputs

        Returns
        -------
        str
            Initialization code

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if network is not parsed and bound

        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before generating code!')

        call_stack = ''
        input_num = 0
        output_num = 0
        inputs = self.inputs()
        outputs = self.outputs()

        for node in self.ctxt.global_objects.values():
            if isinstance(node, VariableBuffer) and not isinstance(node, (StructBuffer, ConstantBuffer)):
                assert issubclass(node._type, Pointer), f"IO Buffer {node.name} is not a Pointer!"
                if node._deploy:
                    name = node.name
                    node.name = self.ctxt._mangle(node.name)
                    call_stack += "extern " + node.init()
                    # SCHEREMO: Borderline hacky, but on the okay side of things, I think
                    call_stack += "static const uint32_t " + node.name + "_len" + " = " + str(np.prod(node.shape)) + ";"
                    node.name = name

        call_stack += "static const uint32_t " + self.ctxt._mangle("num_inputs") + f" = {len(inputs)};"
        call_stack += "static const uint32_t " + self.ctxt._mangle("num_outputs") + f" = {len(outputs)};"

        call_stack += "extern void* " + self.ctxt._mangle("inputs") + f"[{len(inputs)}];"
        call_stack += "extern void* " + self.ctxt._mangle("outputs") + f"[{len(outputs)}];"

        call_stack += "static const uint32_t " + self.ctxt._mangle("inputs_bytes") + f"[{len(inputs)}] = " + "{"

        num_bytes = []
        for node in inputs:
            num_bytes.append(str(np.prod(node.shape) * node._type.referenced_type.type_width // 8))
        call_stack += ", ".join(num_bytes)

        call_stack += "};"

        call_stack += "static const uint32_t " + self.ctxt._mangle("outputs_bytes") + f"[{len(outputs)}] = " + "{"

        num_bytes = []
        for node in outputs:
            num_bytes.append(str(np.prod(node.shape) * node._type.referenced_type.type_width // 8))
        call_stack += ", ".join(num_bytes)

        call_stack += "};"

        return call_stack

    @property
    def worst_case_buffer_size(self):
        """Return the worst-case buffer size occupied by the network implementaiton
        """
        return self.ctxt._max_dynamic_size

    # Don't override this
    def generate_buffer_initialization_code(self) -> str:
        """Generates code for all forward-declaration of buffers used during inference

        Returns
        -------
        str
            Returns forward-declaration code

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if network is not parsed and bound

        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before generating code!')

        ctxt = self.ctxt.copy()

        inputs = self.inputs()
        outputs = self.outputs()

        call_stack = ''
        for node in ctxt.global_objects.values():
            if isinstance(node, VariableBuffer) and not isinstance(node, StructBuffer):
                if not hasattr(node, '_type'):
                    continue
                assert issubclass(node._type, Pointer), f"Global VariableBuffer {node.name} is not a Pointer!"
                if node._deploy:
                    name = node.name
                    node.name = ctxt._mangle(node.name)
                    call_stack += node.init()
                    node.name = name

        for node in ctxt.global_objects.values():
            if isinstance(node, StructBuffer):
                name = node.name
                node.name = ctxt._mangle(node.name)
                call_stack += node.init()
                node.name = name

        call_stack += "void* " + ctxt._mangle("inputs") + f"[{len(inputs)}];"
        call_stack += "void* " + ctxt._mangle("outputs") + f"[{len(outputs)}];"

        return call_stack

    def generate_buffer_allocation_code(self) -> str:
        """Generates code to allocate space for the global input and output buffer of the network

        Returns
        -------
        str
            Allocation code for global IO buffers

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if network is not parsed and bound


        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before generating code!')

        ctxt = self.ctxt.copy()

        inputs = self.inputs()
        outputs = self.outputs()
        call_stack = ''

        for node in ctxt.global_objects.values():
            if isinstance(node, VariableBuffer) and not isinstance(node, StructBuffer):
                if not hasattr(node, '_type'):
                    continue
                assert issubclass(node._type, Pointer), f"Global VariableBuffer {node.name} is not a Pointer!"
                if node._deploy:
                    name = node.name
                    node.name = ctxt._mangle(node.name)
                    call_stack += node.alloc()
                    node.name = name

        for node in ctxt.global_objects.values():
            if isinstance(node, StructBuffer):

                if node._deploy:
                    name = node.name
                    node.name = ctxt._mangle(node.name)
                    call_stack += node.alloc()
                    node.name = name

        for idx, i in enumerate(inputs):
            call_stack += ctxt._mangle("inputs") + f"[{idx}] = (void*) {ctxt._mangle(i.name)};"
        for idx, i in enumerate(outputs):
            call_stack += ctxt._mangle("outputs") + f"[{idx}] = (void*) {ctxt._mangle(i.name)};"

        return call_stack

    # Don't override this
    def generate_buffer_de_allocation_code(self) -> str:
        """Generates code to deallocate all global buffers

        Returns
        -------
        str
            Code to deallocate buffers

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if network is not parsed and bound



        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before generating code!')

        call_stack = ''
        for node in self.ctxt.global_objects.values():
            if node._deploy:
                node.name = self.ctxt._mangle(node.name)
                call_stack += node.dealloc()

        return call_stack

    def generate_include_string(self) -> str:
        """Generate code to include platform-dependent includes

        Returns
        -------
        str
            Include code

        """
        include_str = []
        for engine in self.platform.engines:
            for include in engine.include_list:
                include_str += ["#include \"" + include + "\""]
        return ("\n").join(include_str)

    def generate_engine_initialization_code(self) -> str:
        """Generate initialization code for all compute engines

        Returns
        -------
        str
            Initialization code for all engines

        """
        return ("\n").join([engine.init_code for engine in self.platform.engines])

    def number_of_ops(self, verbose: bool) -> int:
        """Returns the total number of operations per network inference

        Parameters
        ----------
        verbose : bool
            Control whether the number of operations are printed to
            STDOUT for each operator

        Returns
        -------
        int
            Number of operations (1 MAC = 2 Ops) per network inference

        Raises
        ------
        RuntimeError
            Raises a RuntimeError if network is not parsed and bound


        """
        if not self.parsed or not self.bound:
            raise RuntimeError('You need to parse and bind the network before getting number of operations!')
        total_sum = 0
        for i in self.layer_binding.values():
            node_ops = i.mapper.parser.op_repr['nodeOps']
            total_sum += node_ops
            if verbose:
                log.info(f"Layer '{i.node.name}'")
                log.info(f"  Number of Operations        : {node_ops}")
        return total_sum

        # Don't override this
    def _export_graph(self, folder_path, file_name):
        relative_data_path = os.path.join(folder_path, file_name + _data_extension)
        absolute_data_path = os.path.abspath(relative_data_path)
        relative_onnx_path = os.path.join(folder_path, file_name + _graph_extension)
        absolute_onnx_path = os.path.abspath(relative_onnx_path)

        if not os.path.isabs(absolute_onnx_path) or not os.path.isabs(absolute_data_path):
            raise OSError(f"Error exporting the context to: {absolute_onnx_path}")

        # VJUNG: ONNX-Graphsurgeon needs tensors to be in their export types
        const_tensors = [tensor for tensor in self.graph.tensors().values() if isinstance(tensor, gs.Constant)]
        for tensor in const_tensors:
            if tensor.dtype != tensor.export_dtype:
                tensor.values = tensor.values.astype(tensor.export_dtype)

        model = gs.export_onnx(self.graph)

        # Annotate additional information in doc_string of tensors
        for tensor in (list(model.graph.value_info) + list(model.graph.output) + list(model.graph.input) +
                       list(model.graph.initializer)):
            if tensor.name in self.ctxt.local_objects:
                l_object = self.ctxt.local_objects[tensor.name]
                tensor.doc_string += f"Biased: {l_object._signed}, "
                tensor.doc_string += f"nLevels: {l_object.n_levels}, "
                tensor.doc_string += f"Deeploy: {l_object._deploy}, "
                if not isinstance(l_object, ConstantBuffer) and hasattr(l_object, "_type"):
                    tensor.doc_string += f"Type: {l_object._type.type_name}, "
                    if hasattr(l_object._type, "referenced_type"):
                        tensor.doc_string += f"Reference Type: {l_object._type.referenced_type.type_name}"
            elif tensor.name in self.ctxt.global_objects:
                g_object = self.ctxt.global_objects[tensor.name]
                tensor.doc_string += f"Biased: {g_object._signed}, "
                tensor.doc_string += f"nLevels: {g_object.n_levels}, "
                tensor.doc_string += f"Deeploy: {g_object._deploy}, "
                if not isinstance(g_object, ConstantBuffer) and hasattr(g_object, "_type"):
                    tensor.doc_string += f"Type: {g_object._type.type_name}, "
                    if hasattr(g_object._type, "referenced_type"):
                        tensor.doc_string += f"Reference Type: {g_object._type.referenced_type.type_name}"

        convert_model_to_external_data(model, location = file_name + _data_extension)
        onnx.save(model, absolute_onnx_path)

    def export_deeploy_state(self, folder_path: str, file_name: str):
        """Export compressed network context and neural network graph

        Parameters
        ----------
        folderPath : str
            path to directory where to save context and graph
        fileName : str
            prefix to use when saving artifacts

        """

        os.makedirs(os.path.abspath(folder_path), exist_ok = True)
        self._export_graph(folder_path, file_name)
        self.ctxt.export_network_context(folder_path, file_name)

    @staticmethod
    def _import_onnx_graph(folder_path: str, file_name: str) -> gs.Graph:
        relative_path = os.path.join(folder_path, file_name + _graph_extension)
        absolute_path = os.path.abspath(relative_path)

        if not os.path.isabs(absolute_path) or not os.path.exists(absolute_path):
            raise OSError(f"File or path does not exist: {absolute_path}")

        onnx_graph = onnx.load_model(absolute_path)
        return gs.import_onnx(onnx_graph)

    def import_deeploy_state(self, folder_path: str, file_name: str):
        """Override this container's graph and context with loaded compressed artifacts

        Parameters
        ----------
        folderPath : str
            Path to the artifact directory
        fileName : str
            prefix of the saved artifacts

        """
        self.graph = NetworkDeployer._import_onnx_graph(folder_path, f"{file_name}")
        self.ctxt = NetworkContext.import_network_context(folder_path, f"{file_name}")


class NetworkDeployer(NetworkContainer):
    """Deeploy abstraction to contain an entire network and all necessary information to deploy it
    """

    def __init__(self,
                 graph: gs.Graph,
                 deployment_platform: DeploymentPlatform,
                 input_types: dict[str, type[Pointer]],
                 lowering_optimizer: TopologyOptimizer,
                 scheduler: Callable[[gs.Graph], Schedule] = lambda graph: list(graph.nodes),
                 name: str = 'DeeployNetwork',
                 default_channels_first: bool = True,
                 deeploy_state_dir: str = "DeeployState"):
        """Initialize a new NetworkDeployer

        Parameters
        ----------
        graph : gs.Graph
            The raw neural network graph to be deployed, e.g. an output
            from Quantlib
        deploymentPlatform : DeploymentPlatform
            The target deployment platform
        inputTypes : Dict[str, Type[Pointer]]
            A mapping of global network inputs to Deeploy datatypes
        loweringOptimizer : TopologyOptimizer
            A topology optimizer used to transform the network into a
            representation that can be mapped to NodeMappers
        scheduler : Callable[[gs.Graph], Schedule]
            Method to topologically sort the graph into the order of
            execution
        name : str
            Prefix to avoid name conflicts between Deeploy code and other
            code
        default_channels_first : bool
            Whether data layout is CxHxW, i.e. channels are first, or
            HxWxC, i.e. channels are last
        deeployStateDir : str
            Directory where intermediate states are saved


        """
        super().__init__(graph,
                         deployment_platform,
                         input_types,
                         scheduler,
                         name,
                         deeploy_state_dir = deeploy_state_dir)

        self.lowering_optimizer = lowering_optimizer
        self.default_channels_first = default_channels_first

        self.prepared = False

    def __repr__(self):
        return super().__repr__(
        ) + f" (loweringOptimizer: {self.lowering_optimizer.name}, default_channels_first: {self.default_channels_first})"

    # Don't override this
    def lower(self, graph: gs.Graph) -> gs.Graph:
        """Apply the lowering optimize

        Parameters
        ----------
        graph : gs.Graph
            Unmodified input neural network graph

        Returns
        -------
        gs.Graph
            Neural network graph that is deployable with the
            DeploymentPlatform's Mapping

        """
        return self.lowering_optimizer.optimize(graph)

    # Helper function for duplicate constants
    # Makes sure to copy the value because otherwise, constant folding fails with a warning
    def _duplicate_constant_node(self,
                                 node: gs.Node,
                                 name: str,
                                 inputs: list[gs.Tensor] | None = None,
                                 outputs: list[gs.Tensor] | None = None) -> gs.Node:
        assert node.op == "Constant", f"Expected a Constant node, received node of op {node.op}"
        assert "value" in node.attrs, f"Constant node doesn't have a \"value\" attribute"
        value = node.attrs["value"]
        if isinstance(value, gs.Constant):
            new_value = gs.Constant(f'{value.name}_OF_{name}', value.values.copy())
        elif isinstance(value, np.ndarray):
            new_value = value.copy()
        else:
            assert False, f"Node {node.name}: Unrecognized value type {type(value)}"
        return gs.Node(
            op = "Constant",
            name = name,
            attrs = {"value": new_value},
            inputs = inputs,
            outputs = outputs,
        )

    # Don't override this
    # Duplicate constants with multiple users
    def _duplicate_constants(self, graph: gs.Graph) -> None:
        # Duplicate constant tensors
        for tensor in filter(lambda t: isinstance(t, gs.Constant) and len(t.outputs) > 1, graph.tensors().values()):
            for node in tensor.outputs:
                new_const = tensor.copy()
                new_const.name += f"_DUPLICATE_FOR_{node.name}"
                assert isinstance(node, gs.Node), f"Expected node to be an instance of gs.Node. Received {type(node)}"
                node.inputs.insert(node.inputs.index(tensor), new_const)
            tensor.outputs.clear()

        # Duplicate constant nodes with multiple outputs
        nodes = list(graph.nodes)
        for node in filter(lambda n: n.op == "Constant" and len(n.outputs) > 1, nodes):
            output_tensors = list(node.outputs)
            for tensor in output_tensors:
                assert len(
                    tensor.inputs
                ) == 1, f"Expected output tensor to have only a single input. The tensor has {len(tensor.inputs)}"
                tensor.inputs.clear()
                new_const = self._duplicate_constant_node(
                    node,
                    f"{node.name}_DUPLICATE_FOR_{tensor.name}",
                    outputs = [tensor],
                )
                graph.nodes.append(new_const)
            node.outputs.clear()

        # Duplicate constant nodes which have an output tensor that connects to multiple outputs
        for node in filter(lambda n: n.op == "Constant" and len(n.outputs) == 1 and len(n.outputs[0].outputs) > 1,
                           nodes):
            tensor = node.outputs[0]
            for downstream_node in tensor.outputs:
                assert isinstance(
                    downstream_node, gs.Node
                ), f"Expected the downstream node to be an instance of gs.Node. Received {type(downstream_node)}"
                new_tensor = tensor.copy()
                new_tensor.name += f"_DUPLICATE_FOR_{downstream_node.name}"
                new_node = self._duplicate_constant_node(
                    node,
                    f"{node.name}_DUPLICATE_FOR_{downstream_node.name}",
                    outputs = [new_tensor],
                )
                graph.nodes.append(new_node)
                downstream_node.inputs.insert(downstream_node.inputs.index(tensor), new_tensor)
            tensor.outputs.clear()

        graph.cleanup().toposort()

    def _fold_constants(self, graph: gs.Graph):
        graph.fold_constants()
        graph.cleanup().toposort()

    def _sanitize_graph_names(self, graph: gs.Graph):

        def sanitize(name: str) -> str:
            # Remove illegal characters: anything not a letter, digit, or underscore.
            sanitized_name = re.sub(r'[^a-zA-Z0-9_]', '', name)
            return sanitized_name

        for node in graph.nodes:
            node.name = sanitize(node.name)
            for tensor in node.inputs + node.outputs:
                tensor.name = sanitize(tensor.name)

    # Don't override this
    def _remove_empty_inputs(self, graph: gs.Graph):
        _inps = self.graph.inputs.copy()
        for inp in _inps:
            if np.prod(inp.shape) == 0:
                self.graph.inputs.remove(inp)

    # Don't override this
    def _mangle_tensor_names(self):
        """Mangle tensor names

        This adds _tensor suffix to all tensors in hopes to make them distinct from other graph elements, e.g., nodes.
        Deeploy needs tensor names to be distinct for code snippet introspection.
        """
        for tensor in self.graph.tensors().values():
            tensor.name = f"{tensor.name}_tensor"

    # Don't override this
    def _mangle_node_names(self):
        """Mangle node names only if duplicates exist. Unique names are preserved."""
        # Count occurrences of each original name
        counts: dict[str, int] = {}
        for node in self.graph.nodes:
            counts[node.name] = counts.get(node.name, 0) + 1

        # For any name that appears more than once, append a counter suffix
        seen: dict[str, int] = {}
        for node in self.graph.nodes:
            orig = node.name
            if counts[orig] > 1:
                idx = seen.get(orig, 0)
                node.name = f"{orig}_{idx}"
                seen[orig] = idx + 1
            # else: unique name, leave it unchanged

    # Don't override this
    def _name_empty_tensors(self):
        """Assign a name to every unnamed tensor in the graph

        Deeploy keys every tensor by its name, so this pass replaces each
        unnamed input with a uniquely named, zero-sized Constant.
        """
        taken_names = set(self.graph.tensors().keys())

        for node in self.graph.nodes:
            for idx, tensor in enumerate(node.inputs):
                if not tensor.is_empty():
                    continue

                base_name = f"{node.name or node.op}_empty_input_{idx}"
                name, counter = base_name, 0
                while name in taken_names:
                    counter += 1
                    name = f"{base_name}_{counter}"
                taken_names.add(name)

                node.inputs[idx] = gs.Constant(name, np.zeros(0, dtype = np.float32))

    # Don't override this
    def _remove_identity_nodes(self):
        for node in filter(lambda x: x.op == "Identity", self.graph.nodes):
            self.graph.delete_node(node)

    def _assert_tensors_have_shape(self) -> None:
        missing_shapes = [name for name, tensor in self.graph.tensors().items() if tensor.shape is None]
        assert len(missing_shapes) == 0, \
            f"Shape inference is not supported.\nFound tensors with missing shape annotation: {missing_shapes}"

    def front_end(self):
        """API hook to prepare the graph to be deployed and build the initial NetworkContext

        """

        log.info(80 * "=")
        log.info("Deeploy FrontEnd")
        log.info(80 * "=")

        log.info("- Apply Preprocessing")

        log.debug(" - Remove Identity Nodes")
        self._remove_identity_nodes()

        log.debug(" - Name Empty Tensors")
        self._name_empty_tensors()

        log.debug(" - Mangle Tensor Names")
        self._mangle_tensor_names()

        log.debug(" - Mangle Node Names")
        self._mangle_node_names()

        # Rename graph inputs and outputs:
        for idx, input_node in enumerate(self.graph.inputs):
            input_node.name = "input_" + str(idx)
        for idx, output_node in enumerate(self.graph.outputs):
            output_node.name = "output_" + str(idx)

        log.debug(" - Sanitize Graph Names")
        self._sanitize_graph_names(self.graph)

        log.debug(" - Remove Empty Inputs")
        self._remove_empty_inputs(self.graph)

        log.debug(" - Duplicate Constants")
        self._duplicate_constants(self.graph)

        log.debug(" - Constant Folding")
        self._fold_constants(self.graph)

        log.info(f"> Export State to {_middleware_pre_lowering_filename}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, _middleware_pre_lowering_filename)

        log.info("- Perform Graph Lowering")
        self.graph = self.lower(self.graph)  # This lowers the graph to a deployable format

        log.info(f"> Export State {_middleware_post_lowering_filename}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, _middleware_post_lowering_filename)

        log.info(" - Assert all tensors have a shape annotation")
        self._assert_tensors_have_shape()

        log.info("- Perform Graph Parsing")
        try:
            self.parse(self.default_channels_first)  # This reparses the lowered graph
        except Exception as e:
            log.error(f"Error during parsing! Exporting deeploy state {_backend_post_binding_filename}[.onnx|.pkl]!")
            self.export_deeploy_state(self.deeploy_state_dir, _backend_post_binding_filename)
            raise e

    # Don't Override this
    def mid_end(self):
        """API hook to be used after finalizing kernel selection; hoist transient buffers, and perform low-level code optimizations (e.g. tiling and static memory allocation)
        """
        log.info(80 * "=")
        log.info("Deeploy MidEnd")
        log.info(80 * "=")
        try:
            self.bind()
        except Exception as e:
            log.error("Error during binding! Exporting deeploy state!")
            self.export_deeploy_state(self.deeploy_state_dir, _backend_post_binding_filename)
            raise e

        log.info(f"> Export State {_backend_post_parsing_filename}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, _backend_post_parsing_filename)

    # Don't override this unless you know what you are doin
    def back_end(self, verbose: CodeGenVerbosity = _no_verbosity):
        """API hook to generate code once kernel implementations are picked and tiling, memory allocation, and other low-level optimizations have been done.

        Parameters
        ----------
        verbose : CodeGenVerbosity
            Control verbosity of generated code

        """
        log.info(80 * "=")
        log.info("Deeploy BackEnd")
        log.info(80 * "=")

        log.info("- Performing code transformations and optimization...")
        self.code_transform(verbose)

        log.info(f"> Export State {_backend_post_binding_filename}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, _backend_post_binding_filename)

    # Don't override this
    def prepare(self, verbose: CodeGenVerbosity = _no_verbosity):
        """API hook to perform the entire deployment process to the point where generated code may be extracted

        Parameters
        ----------
        verbose : CodeGenVerbosity
            Control verbosity of generated code

        """
        self.front_end()

        self.mid_end()

        self.back_end(verbose = verbose)
        self.prepared = True

    def _print_input_output_summary(self):
        log.info("Input:")
        for buf in self.inputs():
            log.info(f" - '{buf.name}': Type: {buf._type.referenced_type.type_name}")

        log.info('Output:')
        for buf in self.outputs():
            log.info(f" - '{buf.name}': Type: {buf._type.referenced_type.type_name}")

    def _print_memory_summary(self):
        log.info("")
        log.info("Memory Usage Report:")
        log.info(f"  Level                 Total (bytes)   (Static + Dynamic)    ")
        log.info("  " + "-" * 60)

        _worst_case_buffer_size = self.worst_case_buffer_size
        if len(_worst_case_buffer_size) == 0:
            _worst_case_buffer_size = {"None": 0}

        for level, dynamic_size in _worst_case_buffer_size.items():
            static_size = 0
            for _buffer in self.ctxt.global_objects.values():
                # We do not count structs for now, since they are not properly modeled
                if isinstance(_buffer, ConstantBuffer) or (isinstance(_buffer, VariableBuffer) and _buffer._deploy):
                    # SCHEREMO: We only
                    if not hasattr(_buffer, '_type'):
                        continue
                    if (hasattr(_buffer, "_memoryLevel") and _buffer._memoryLevel == level) or level == "None":
                        static_size += int((np.prod(_buffer.shape) * _buffer._type.referenced_type.type_width // 8))
                    else:
                        log.warning(f"Buffer {_buffer.name} does not have a valid memory level")

            total = static_size + dynamic_size

            log.info(f"  {level:<22}     {total:8,d}   "
                     f"({static_size:6,d} + {dynamic_size:7,d})  ")

    def generate_function(self, verbose: CodeGenVerbosity = _no_verbosity) -> str:
        """Helper function to prepare deployment and return generated function code

        """

        if not self.prepared:
            self.prepare(verbose = verbose)

        log.info("=" * 80)
        log.info("Deeploy Code Generation")
        log.info("=" * 80)

        self._print_input_output_summary()

        num_ops = self.number_of_ops(verbose = True)
        log.info("-" * 80)

        log.info(f"Number of Ops.                : {num_ops}")

        self._print_memory_summary()

        return self.generate_inference_code()
