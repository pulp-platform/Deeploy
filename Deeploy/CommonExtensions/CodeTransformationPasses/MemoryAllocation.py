# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import re
from functools import partial

from Deeploy.CommonExtensions.CodeTransformationPasses.IntrospectiveCodeTransformation import \
    IntrospectiveCodeTransformationMixIn
from Deeploy.DeeployTypes import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    NodeTemplate, StructBuffer, TransientBuffer, VariableBuffer, _no_verbosity, _ReferenceBuffer


class _ArgStructAllocateTemplate(NodeTemplate):
    """Template for allocating an argument struct."""

    def __init__(self, template_str: str, buffer_name: str):
        """Initialize the argument struct allocation template.

        Parameters
        ----------
        template_str : str
            The template string.
        buffer_name : str
            The name of the buffer.
        """
        super().__init__(template_str)
        self.buffer_name = buffer_name


_stack_allocate_template = partial(
    _ArgStructAllocateTemplate,
    template_str = "${structDict.type_name} ${name} = (${structDict.type_name}) ${str(structDict)};")


class ArgumentStructGeneration(CodeTransformationPass, IntrospectiveCodeTransformationMixIn):
    """A code transformation pass that generates a struct for function arguments."""

    def __init__(self):
        super().__init__()

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        """Apply the argument struct generation transformation.

        This transformation generates a struct for the function arguments. It allocates
        memory for the struct and initializes its fields.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context.
        execution_block : ExecutionBlock
            The execution block.
        name : str
            The name of the argument.
        verbose : CodeGenVerbosity, optional
            The verbosity level for code generation.

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            The transformed network context and execution block.
        """

        references = self.extract_dynamic_references(ctxt, execution_block, True)
        buffers = [ctxt.lookup(key) for key in references]

        closure_struct_buffer_names = [
            code_snippet.template.buffer_name
            for code_snippet in execution_block.code_snippets
            if isinstance(code_snippet.template, _ArgStructAllocateTemplate)
        ]

        buffers = [buf for buf in buffers if buf.name not in closure_struct_buffer_names]

        for _buffer in buffers:
            if isinstance(_buffer, StructBuffer) and name in _buffer._users:
                execution_block.add_left(_stack_allocate_template(buffer_name = _buffer.name),
                                         _buffer._buffer_representation())

        return ctxt, execution_block


class MemoryManagementGeneration(CodeTransformationPass, IntrospectiveCodeTransformationMixIn):
    """A code transformation pass that manages memory allocation and deallocation for buffers.

    This pass is responsible for ensuring that memory is allocated for buffers when they are needed and deallocated when
    they are no longer in use."""

    def __init__(self, memory_level_regex: str | None = None):
        """Initialize the memory management generation pass.

        Parameters
        ----------
        memory_level_regex : str, optional
            A regular expression to match memory levels.
        """
        super().__init__()
        if memory_level_regex is not None:
            self.regex = re.compile(memory_level_regex)
        else:
            self.regex = None

    def is_memory_level(self, buffer: VariableBuffer) -> bool:
        """Check if the given buffer is a memory level buffer.

        Parameters
        ----------
        buffer : VariableBuffer
            The buffer to check.

        Returns
        -------
        bool
            True if the buffer is a memory level buffer, False otherwise.
        """
        if self.regex is None:
            return not hasattr(buffer, "_memoryLevel")
        else:
            return hasattr(buffer, "_memoryLevel") and self.regex.fullmatch(buffer._memoryLevel) is not None

    @staticmethod
    def is_final_input(buffer: VariableBuffer, node_name: str) -> bool:
        """Check if the given buffer is a final input buffer.

        Parameters
        ----------
        buffer : VariableBuffer
            The buffer to check.
        node_name : str
            The name of the node to check against.

        Returns
        -------
        bool
            True if the buffer is a final input buffer, False otherwise.
        """
        return not isinstance(buffer, (StructBuffer, TransientBuffer)) and \
            len(buffer._users) > 0 and node_name == buffer._users[-1]

    @staticmethod
    def is_output(buffer: VariableBuffer, node_name: str) -> bool:
        """Check if the given buffer is an output buffer.

        """
        return not isinstance(buffer, (StructBuffer, TransientBuffer)) and node_name not in buffer._users

    @staticmethod
    def is_transient(buffer: VariableBuffer, node_name: str) -> bool:
        """Check if the given buffer is a transient buffer.

        Parameters
        ----------
        buffer : VariableBuffer
            The buffer to check.
        node_name : str
            The name of the node to check against.

        Returns
        -------
        bool
            True if the buffer is a transient buffer, False otherwise.
        """
        return isinstance(buffer, TransientBuffer) and node_name in buffer._users

    @staticmethod
    def topologically_sort_buffers(buffers: list[VariableBuffer]) -> list[VariableBuffer]:
        """
        Topologically sorts a list of VariableBuffer objects based on their reference dependencies.

        This method iteratively identifies buffers that are not referenced by any other buffer in the list,
        adding them to the sorted result. Buffers that reference others (via _ReferenceBuffer and _referenceName)
        are deferred until their dependencies are resolved. The process continues until all buffers are sorted,
        or a circular reference is detected (which raises an assertion error).

        The first buffers in the sorted list are those that do not have any dependencies, while the last buffers
        are those that are only referenced by others.

        Raises
        ------
        AssertionError
            If a circular reference is detected among the buffers, preventing a valid topological sort.

        Parameters
        ----------
        buffers : List[VariableBuffer]
            The list of buffers to sort.

        Returns
        -------
        List[VariableBuffer]
            The topologically sorted list of buffers.
        """
        sorted_buffers = []
        unsorted_buffer_names = [buff.name for buff in buffers]
        last_len = len(unsorted_buffer_names)

        while len(unsorted_buffer_names) > 0:
            for buffer in buffers:
                if isinstance(buffer, _ReferenceBuffer) and buffer._reference_name in unsorted_buffer_names:
                    continue

                sorted_buffers.append(buffer)
                unsorted_buffer_names.remove(buffer.name)

            assert len(unsorted_buffer_names
                      ) != last_len, f"Circular reference detected among buffers: {unsorted_buffer_names}"
            last_len = len(unsorted_buffer_names)

        return sorted_buffers

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        """Apply the memory management generation transformation.

        This function is responsible for analyzing the memory usage of the given execution block
        and generating the necessary memory allocation and deallocation commands. It also takes care
        of managing the lifetimes of the buffers involved and ensuring that they are properly released
        when no longer needed.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context to use.
        execution_block : ExecutionBlock
            The execution block to analyze.
        name : str
            The name of the node to check against.
        verbose : CodeGenVerbosity, optional
            The verbosity level for code generation.

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            The updated network context and execution block.
        """

        references = self.extract_dynamic_references(ctxt,
                                                     execution_block,
                                                     unroll_structs = True,
                                                     include_global_references = False)
        local_buffers = [ctxt.local_objects[ref] for ref in references]
        memory_level_buffers = [buff for buff in local_buffers if self.is_memory_level(buff)]

        transients = [buff for buff in memory_level_buffers if self.is_transient(buff, name)]
        outputs = [buff for buff in memory_level_buffers if self.is_output(buff, name)]
        inputs = [buff for buff in memory_level_buffers if self.is_final_input(buff, name)]

        # We have to allocate the output buffers, unless they are global
        # Topological sorting is necessary to ensure that we allocate reference buffers before their dependents
        for buffer in reversed(self.topologically_sort_buffers(outputs + transients)):
            assert buffer._live == False, f"Tried to allocate already live buffer {buffer.name}"
            buffer._live = True

            memory_level = "None" if not hasattr(buffer, "_memoryLevel") else buffer._memoryLevel
            if memory_level not in ctxt._dynamic_size:
                ctxt._dynamic_size[memory_level] = int(buffer.size_in_bytes)
            else:
                ctxt._dynamic_size[memory_level] += int(buffer.size_in_bytes)

            execution_block.add_left(buffer.alloc_template, buffer._buffer_representation())

        for levels in ctxt._dynamic_size.keys():
            if levels not in ctxt._max_dynamic_size:
                ctxt._max_dynamic_size[levels] = max(0, ctxt._dynamic_size[levels])
            else:
                ctxt._max_dynamic_size[levels] = max(ctxt._max_dynamic_size.get(levels, 0), ctxt._dynamic_size[levels])

        for buffer in inputs + transients:
            assert buffer._live == True, f"Tried to deallocate already dead buffer {buffer.name}"
            buffer._live = False
            # Don't deallocate if it's an alias of a live buffer
            if not buffer.has_live_aliases(ctxt):
                memory_level = "None" if not hasattr(buffer, "_memoryLevel") else buffer._memoryLevel
                if memory_level not in ctxt._dynamic_size:
                    ctxt._dynamic_size[memory_level] = 0
                else:
                    ctxt._dynamic_size[memory_level] -= int(buffer.size_in_bytes)
                execution_block.add_right(buffer.dealloc_template, buffer._buffer_representation())

        return ctxt, execution_block


class MemoryPassthroughGeneration(MemoryManagementGeneration):
    """A code transformation pass that implements a 'passthrough' memory management strategy.

    In the context of code generation and memory management, 'passthrough' means that this pass does not
    perform any actual allocation or deallocation of memory buffers. Instead, it simply marks buffers as
    live or dead based on their usage, without modifying the underlying memory state and eventually generating
    code that reflects these changes.
    """

    def __init__(self, memory_hierarchy_regex: str | None = None):
        """Initialize the memory management passthrough pass.

        Args:
            memory_hierarchy_regex (Optional[str], optional): A regex pattern to match memory hierarchy.
            Defaults to None.
        """
        super().__init__(memory_hierarchy_regex)

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        """Apply the memory management passthrough transformation.

        This function marks buffers as live or dead based on their usage, without performing any actual
        memory allocation or deallocation.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context.
        execution_block : ExecutionBlock
            The execution block.
        name : str
            The name of the buffer.
        verbose : CodeGenVerbosity, optional
            The verbosity level for code generation. Defaults to _NoVerbosity.

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            The updated network context and execution block.
        """
        references = self.extract_dynamic_references(ctxt,
                                                     execution_block,
                                                     unroll_structs = True,
                                                     include_global_references = False)
        local_buffers = [ctxt.local_objects[ref] for ref in references]
        memory_level_buffers = [buff for buff in local_buffers if self.is_memory_level(buff)]

        transients = [buff for buff in memory_level_buffers if self.is_transient(buff, name)]
        outputs = [buff for buff in memory_level_buffers if self.is_output(buff, name)]
        inputs = [buff for buff in memory_level_buffers if self.is_final_input(buff, name)]

        for buffer in outputs + transients:
            assert buffer._live == False, f"Tried to allocate already live buffer {buffer.name}"

            memory_level = "None" if not hasattr(buffer, "_memoryLevel") else buffer._memoryLevel
            if memory_level not in ctxt._dynamic_size:
                ctxt._dynamic_size[memory_level] = int(buffer.size_in_bytes)
            else:
                ctxt._dynamic_size[memory_level] += int(buffer.size_in_bytes)

            buffer._live = True

        for levels in ctxt._dynamic_size.keys():
            if levels not in ctxt._max_dynamic_size:
                ctxt._max_dynamic_size[levels] = max(0, ctxt._dynamic_size[levels])
            else:
                ctxt._max_dynamic_size[levels] = max(ctxt._max_dynamic_size.get(levels, 0), ctxt._dynamic_size[levels])

        for buffer in inputs + transients:
            assert buffer._live == True, f"Tried to deallocate already dead buffer {buffer.name}"

            memory_level = "None" if not hasattr(buffer, "_memoryLevel") else buffer._memoryLevel
            if memory_level not in ctxt._dynamic_size:
                ctxt._dynamic_size[memory_level] = 0
            else:
                ctxt._dynamic_size[memory_level] -= int(buffer.size_in_bytes)

            buffer._live = False

        return ctxt, execution_block
