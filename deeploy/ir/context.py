# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import math
import os
import pickle
import re
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional, TypeVar, Union

import mako
import numpy as np
import onnx_graphsurgeon as gs
from mako.template import Template
from ortools.constraint_solver.pywrapcp import IntVar

from deeploy.data_types.abstract import BaseType, Pointer, Struct, VoidType, pointer_class
from deeploy.logging import DEFAULT_LOGGER as log

# For annotations only: deeploy.tiling.constraints.base imports this
# module, so a runtime import would be circular.
if TYPE_CHECKING:
    from deeploy.tiling.constraints.base import TileConstraint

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


NO_VERBOSITY = CodeGenVerbosity(None)

MIDDLEWARE_PRE_LOWERING_FILENAME = 'middleware_pre_lowering'
MIDDLEWARE_POST_LOWERING_FILENAME = 'middleware_post_lowering'
BACKEND_POST_PARSING_FILENAME = 'backend_post_parsing'
BACKEND_POST_BINDING_FILENAME = 'backend_post_binding'

_ctxt_extension = '.pkl'
_graph_extension = '.onnx'
_data_extension = '.data'


# SCHEREMO: mako.Templates are not copiable, since they can use shared context.
# In Deeploy we only use them by direct call (no shared context), so we can override deepcopy and workaround the issue
class CopyableTemplate(Template):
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
        template_str : str
            Mako template string. If tiling is supposed to be
            supported, this template string may only contain direct
            expressions that get added by either the operator's parser
            or the `align_to_context` method.

        """
        self.template = CopyableTemplate(template_str, strict_undefined = True)
        self.sub_templates: dict[str, tuple[NodeTemplate, Callable[[NetworkContext, OperatorRepresentation],
                                                                   tuple[NetworkContext,
                                                                         OperatorRepresentation]]]] = {}
        self.sub_template_generators = {}
        self.tile_constraint: TileConstraint | None = None  #: TileConstraint | None: Set on the templates of tiling-ready bindings; None otherwise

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
        op_repr : OperatorRepresentation
            Current node representation. Modifying is allowed within this method.

        Returns
        -------
        Tuple[NetworkContext, OperatorRepresentation, List[str]]
            Tuple of the updated NetworkContext, op_repr and a list of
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
        op_repr : OperatorRepresentation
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
        op_repr : OperatorRepresentation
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
        op_repr : The parser's node representation

        Returns
        -------
        str
            Returns the operator's C implementation

        Raises
        ------
        KeyError
            Raises an error whenever an expression in the
            `NodeTemplate`'s templateString is not matched against the
            available expressions in the `op_repr`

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
            Pointer] | None = None  #: type[Pointer] | None: DO NOT OVERRIDE - this variable stores the type assigned by the type checking pass; None until then
        self._instance: Pointer | None = None  #: Pointer | None: DO NOT OVERRIDE - this variable stores an instantiated Pointer assigned by the type checking pass; None until then
        self._live: bool = False  #: bool: DO NOT OVERRIDE - this variable is true if a previous Memory allocation pass has allocated the buffer, and false if this buffer has been deallocated or has not been allocated yet.
        self._deploy: bool = True  #: bool: MAY OVERRIDE - this variable is a global switch to deactivate the buffer for all purposes without deleting it outright.
        self._memory_level: str | None = None  #: str | None: Name of the memory level the buffer is in, set by the memory-level annotation passes; None if not annotated
        self.ext_name: str | None = None  #: str | None: For a buffer loaded at runtime from ``<ext_name>.hex``, the file's name; None otherwise

        self._signed: bool | None = None  #: bool | None: Whether the buffer holds signed values, set by sign propagation; None until then
        self.n_levels: int | None = None  #: int | None: Number of quantization levels of the buffer's values, set by sign propagation; None until then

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
        if self._type is not None:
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
        self._memory_level: str | None = None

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
        if self._type is not None:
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
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
            raise ValueError(f"Network name {name!r} is not a C identifier")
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
        folder_path : str
            Path to the location where this pickled context should be
            saved
        file_name : str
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
        """Imports a pickled NetworkContext that was saved using export_network_context

        Parameters
        ----------
        folder_path : str
            Path to the location where the pickled context is stored
        file_name : str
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
            rep_str = self.name + '_' + rep_str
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
        const_buf : ConstantBuffer
            ConstantBuffer to hoist
        pointer_type : Type[Pointer]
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
        registers the tensor once and records each consumer with ``add_user``.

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


class ExecutionBlock():
    """Deeploy abstraction to represent a operator whose kernel has been determined. Mostly used to apply various code transformations, and, finally, generate C Code

    """

    def __init__(self, operator_code_snippet: CodeSnippet | None = None):
        """Initialize a new ExecutionBlock object from a CodeSnippet

        Parameters
        ----------
        code_snippet : Optional[CodeSnippet]
            NodeTemplate + op_repr combination that makes up this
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
        op_repr : OperatorRepresentation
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
        op_repr : OperatorRepresentation
            Dictionary that holds all expressions to generate code
            from the template

        """

        self.code_snippets.append(CodeSnippet(template, op_repr))

    def hoisting(self, ctxt: NetworkContext, **kwargs) -> tuple[NetworkContext, list[str]]:
        """Helper function to run the underlying NodeTemplate's hooks to add TransientBuffers into the NetworkContext and call their align_to_context methods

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


class CodeTransformationPass():
    """Pass Object to update code generation; may either modify an execution_block's existing code snippets or add new code snippets to an execution_block
    """

    def __init__(self):
        pass

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = NO_VERBOSITY) -> tuple[NetworkContext, ExecutionBlock]:
        """Apply the CodeTransformation to an ExecutionBlock

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        execution_block : ExecutionBlock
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
                  verbose: CodeGenVerbosity = NO_VERBOSITY) -> tuple[NetworkContext, ExecutionBlock]:
        """Apply passes sequentially to a single ExecutionBlock

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        execution_block : ExecutionBlock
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
