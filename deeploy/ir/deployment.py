# SPDX-FileCopyrightText: 2021 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import os
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from functools import reduce
from typing import Any

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnx.external_data_helper import convert_model_to_external_data

from deeploy.data_types.abstract import Pointer
from deeploy.ir.context import BACKEND_POST_BINDING_FILENAME, BACKEND_POST_PARSING_FILENAME, \
    MIDDLEWARE_POST_LOWERING_FILENAME, MIDDLEWARE_PRE_LOWERING_FILENAME, NO_VERBOSITY, CodeGenVerbosity, \
    ConstantBuffer, GlobalDefinition, NetworkContext, Schedule, StructBuffer, TransientBuffer, VariableBuffer, \
    _data_extension, _graph_extension
from deeploy.ir.nodes import ONNXLayer
from deeploy.ir.optimizers import TopologyOptimizer
from deeploy.logging import DEFAULT_LOGGER as log
from deeploy.logging import SUCCESS_MARK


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
        mapping : Dict[str, Union[ONNXLayer, Callable[[gs.Node], Any]]]
            Mapping between operator names and ONNXLayer implementations
        init_code : str
            Static initialization code for this engine
        include_list : List[str]
            List of header files to be included with `#include` directives

        """
        self.name = name  #: str: Name of this compute engine; must be unique per deployemnt
        self.mapping = dict(mapping)  #: Mapping between operator names and ONNXLayer implementations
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
        variable_buffer : Type[VariableBuffer]
            VariableBuffer subclass with correctly set allocation and
            deallocation templates
        constant_buffer : Type[ConstantBuffer]
            ConstantBuffer subclass with correctly set allocation and
            deallocation templates
        struct_buffer : Type[StructBuffer]
            StructBuffer subclass with correctly set allocation and
            deallocation templates
        transient_buffer : Type[TransientBuffer]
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


class DeploymentPlatformWrapper(DeploymentPlatform):

    def __init__(self, platform: DeploymentPlatform):
        super().__setattr__("_innerObject", platform)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._innerObject, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if hasattr(self._innerObject, name):
            setattr(self._innerObject, name, value)
        else:
            super().__setattr__(name, value)


class NetworkContainer():
    """Deeploy abstraction for containing the information needed to describe a complete neural network to be deployed

    Attributes
    ----------
    graph : gs.Graph
        The network's graph.
    scheduler : Callable[[gs.Graph], Schedule]
        Returns the graph's operators in execution order.
    layer_binding : OrderedDict[str, ONNXLayer]
        The layer of each scheduled node, by node name.
    platform : DeploymentPlatform
        The target platform.
    input_types : dict[str, type[Pointer]]
        Data type of each global network input.
    name : str
        Prefix of the generated C names.
    ctxt : NetworkContext
        The network's buffers and global definitions.
    deeploy_state_dir : str
        Folder for the intermediate states.
    parsed : bool
        Whether ``parse`` has succeeded.
    bound : bool
        Whether ``bind`` has succeeded.
    transformed : bool
        Whether ``code_transform`` has run.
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
        input_types : Dict[str, Type[Pointer]]
            DataType for each global network input
        scheduler : Callable[[gs.Graph], Schedule]
            Callable that ingests the graph and returns a list of
            operators to execute
        name : str
            Prefix to use in deployment to uniquify tensor names
        deeploy_state_dir : str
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
                                   transient_buffer = self.platform.transient_buffer_cls,
                                   name = self.name)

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

    def code_transform(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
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
                                   transient_buffer = self.platform.transient_buffer_cls,
                                   name = self.name)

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
        folder_path : str
            path to directory where to save context and graph
        file_name : str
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
        folder_path : str
            Path to the artifact directory
        file_name : str
            prefix of the saved artifacts

        """
        self.graph = NetworkDeployer._import_onnx_graph(folder_path, f"{file_name}")
        self.ctxt = NetworkContext.import_network_context(folder_path, f"{file_name}")


class NetworkDeployer(NetworkContainer):
    """Deeploy abstraction to contain an entire network and all necessary information to deploy it

    Attributes
    ----------
    lowering_optimizer : TopologyOptimizer
        Lowers the graph to operators the platform can map.
    default_channels_first : bool
        Whether the data layout is CxHxW (channels first) rather than
        HxWxC.
    entry_point_parameters : str
        C parameter list of ``<name>_init`` and ``<name>_run``.
    file_scope_buffers : bool
        Whether ``<name>_run``'s local buffers are declared at file
        scope, so that all cores share them.
    prepared : bool
        Whether ``prepare`` has completed.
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
        deployment_platform : DeploymentPlatform
            The target deployment platform
        input_types : Dict[str, Type[Pointer]]
            A mapping of global network inputs to Deeploy datatypes
        lowering_optimizer : TopologyOptimizer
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
        deeploy_state_dir : str
            Directory where intermediate states are saved


        """
        super().__init__(graph,
                         deployment_platform,
                         input_types,
                         scheduler,
                         name,
                         deeploy_state_dir = deeploy_state_dir)

        self.lowering_optimizer = copy.copy(lowering_optimizer)
        self.lowering_optimizer.passes = list(lowering_optimizer.passes)
        self.default_channels_first = default_channels_first
        self.entry_point_parameters = "void"
        self.file_scope_buffers = False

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

        log.info(f"> Export State to {MIDDLEWARE_PRE_LOWERING_FILENAME}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, MIDDLEWARE_PRE_LOWERING_FILENAME)

        log.info("- Perform Graph Lowering")
        self.graph = self.lower(self.graph)  # This lowers the graph to a deployable format

        log.info(f"> Export State {MIDDLEWARE_POST_LOWERING_FILENAME}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, MIDDLEWARE_POST_LOWERING_FILENAME)

        log.info(" - Assert all tensors have a shape annotation")
        self._assert_tensors_have_shape()

        log.info("- Perform Graph Parsing")
        try:
            self.parse(self.default_channels_first)  # This reparses the lowered graph
        except Exception as e:
            log.error(f"Error during parsing! Exporting deeploy state {BACKEND_POST_BINDING_FILENAME}[.onnx|.pkl]!")
            self.export_deeploy_state(self.deeploy_state_dir, BACKEND_POST_BINDING_FILENAME)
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
            self.export_deeploy_state(self.deeploy_state_dir, BACKEND_POST_BINDING_FILENAME)
            raise e

        log.info(f"> Export State {BACKEND_POST_PARSING_FILENAME}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, BACKEND_POST_PARSING_FILENAME)

    # Don't override this unless you know what you are doin
    def back_end(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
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

        log.info(f"> Export State {BACKEND_POST_BINDING_FILENAME}[.onnx|.pkl]")
        self.export_deeploy_state(self.deeploy_state_dir, BACKEND_POST_BINDING_FILENAME)

    # Don't override this
    def prepare(self, verbose: CodeGenVerbosity = NO_VERBOSITY):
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
                    if (hasattr(_buffer, "_memory_level") and _buffer._memory_level == level) or level == "None":
                        static_size += int((np.prod(_buffer.shape) * _buffer._type.referenced_type.type_width // 8))
                    else:
                        log.warning(f"Buffer {_buffer.name} does not have a valid memory level")

            total = static_size + dynamic_size

            log.info(f"  {level:<22}     {total:8,d}   "
                     f"({static_size:6,d} + {dynamic_size:7,d})  ")

    def generate_function(self, verbose: CodeGenVerbosity = NO_VERBOSITY) -> str:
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
