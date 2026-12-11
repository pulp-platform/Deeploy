# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from abc import abstractmethod
from collections.abc import Sequence

import numpy as np
import onnx_graphsurgeon as gs

from deeploy.data_types.abstract import BaseType, FloatImmediate, IntegerImmediate, Pointer
from deeploy.ir.context import NO_VERBOSITY, CodeGenVerbosity, CodeTransformation, ConstantBuffer, ExecutionBlock, \
    NetworkContext, NodeTemplate, OperatorRepresentation, Shape, VariableBuffer
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.logging import FAILURE_MARK, SUCCESS_MARK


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
        """Parses the node's input and output tensors, and adds them to its op_repr. May also be used to assert certain input- and output-level characteristics like correct dimensions.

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
        Arrays and tensors must hold exactly one value.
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
        io_parse : bool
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
        op_repr : OperatorRepresentation
            NodeParser's op_repr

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
        op_repr : OperatorRepresentation
            NodeParser's op_repr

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
        op_repr : OperatorRepresentation
            The NodeParser's op_repr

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
        op_repr : OperatorRepresentation
            The NodeParser's op_repr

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
        """Initializes the execution_block with the NodeTemplate

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            The operator this NodeBinding is associated with
        op_repr : OperatorRepresentation
            The NodeParser's op_repr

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
        op_repr : OperatorRepresentation
            The NodeParser's op_repr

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
        """Initializes the execution_block and hoist all necessary transient buffers of the underlying NodeTemplate

        Parameters
        ----------
        ctxt : NetworkContext
            Current NetworkContext
        node : gs.Node
            The node that should be bound
        op_repr : OperatorRepresentation
            The NodeParser's op_repr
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

    def code_transform(self, ctxt: NetworkContext, verbose: CodeGenVerbosity = NO_VERBOSITY):
        """Applies the CodeTransformer's passes on the execution_block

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
        """Generates C Code from the encapsulated execution_block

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
        """Reset the discarded_bindings set

        """
        self.discarded_bindings = set()

    def type_check(self, ctxt: NetworkContext, node: gs.Graph) -> tuple[NetworkContext, bool]:
        """Tries to elect a binder object whose type_checker allows the node configuration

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
        """Invokes the binder's bind method to setup the execution_block and buffer hoisting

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
        input_shapes : Shape
            Graph-level input shape
        output_shapes : Shape
            Graph-level output shapes
        op_repr : OperatorRepresentation
            The node's op_repr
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
        """Invokes the mapper's type_check method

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

    def code_transform(self, ctxt: NetworkContext, verbose: CodeGenVerbosity = NO_VERBOSITY) -> NetworkContext:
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
