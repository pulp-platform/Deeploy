# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from Deeploy.AbstractDataTypes import Immediate, Pointer, Struct, VoidType, pointer_class, struct_class
from Deeploy.CommonExtensions.CodeTransformationPasses.IntrospectiveCodeTransformation import \
    IntrospectiveCodeTransformationMixIn
from Deeploy.CommonExtensions.CodeTransformationPasses.MemoryAllocation import ArgumentStructGeneration
from Deeploy.DeeployTypes import CodeGenVerbosity, CodeTransformationPass, ExecutionBlock, NetworkContext, \
    NodeTemplate, StructBuffer, TransientBuffer, _no_verbosity

# SCHEREMO: example template for a function closure call
_closure_call_template = NodeTemplate("""
// ${closureName} CLOSURE CALL
${closureName}(&${closureStructArgName});
""")

_closure_template = NodeTemplate("""
static void ${closureName}(void* ${closureName}_args){
// CLOSURE ARG CAST
% if len(closureStructArgs.value) > 0:
${closureStructArgs.type_name}* args = (${closureStructArgs.type_name}*) ${closureStructArgName};
% endif

% for argName, argType in closureStructArgs.value.items():
${argType.type_name} ${argName} = args->${argName};
% endfor

// CLOSURE FUNCTION CALL
${functionCall}

// CLOSURE ARG WRITEBACK
% if writeback:
% for argName, argType in closureStructArgs.value.items():
args->${argName} = ${argName};
% endfor
% endif
}
""")

_closure_write_back_template = NodeTemplate("""
// CLOSURE ARG WRITEBACK
% for argName, argType in closureStructArgs.value.items():
${argName} = ${closureStructArgName}.${argName};
% endfor
""")

_closure_struct_def_template = NodeTemplate("""
typedef struct ${closureStructArgs._type_def_repr()} ${closureStructArgName}_t;
""")


class ClosureExecutionBlock(ExecutionBlock):
    """
    Execution block wrapper for closure-based code generation.

    This class extends ExecutionBlock to support closure-based code generation
    patterns, where functions are wrapped in closures with argument structures.
    It maintains a reference to the base execution block that contains the
    actual code to be wrapped.

    Notes
    -----
    This class is used in the closure generation process to maintain the
    relationship between the closure wrapper and the original execution block.
    """

    def __init__(self, node_template = None, closure_block: ExecutionBlock | None = None):
        """
        Initialize a ClosureExecutionBlock.

        Parameters
        ----------
        node_template : NodeTemplate, optional
            The node template for this execution block. Default is None.
        closure_block : ExecutionBlock, optional
            The execution block to be wrapped in a closure. Default is None.
        """
        super().__init__(node_template)
        self.closure_block = closure_block

    @property
    def base_block(self):
        """
        Get the base execution block, unwrapping nested closures.

        Recursively unwraps ClosureExecutionBlock instances to find the
        underlying base execution block that contains the actual code.

        Returns
        -------
        ExecutionBlock
            The base execution block without closure wrappers.

        Notes
        -----
        This property handles nested closures by recursively calling
        base_block until a non-ClosureExecutionBlock is found.
        """
        if isinstance(self.closure_block, ClosureExecutionBlock):
            return self.closure_block.base_block
        return self.closure_block


class ClosureGeneration(CodeTransformationPass, IntrospectiveCodeTransformationMixIn):
    """
    Code transformation pass for generating function closures.

    This class transforms execution blocks into closure-based code patterns
    where functions are wrapped with argument structures. It generates the
    necessary struct definitions, closure functions, and call sites to
    enable closure-based execution patterns in generated code.


    Notes
    -----
    The closure generation process involves:
    1. Analyzing the execution block to identify dynamic references
    2. Creating a struct type to hold closure arguments
    3. Generating the closure function definition
    4. Replacing the original call with a closure call
    5. Optionally generating argument writeback code
    """

    closure_struct_arg_type: dict[str, type[Pointer | Immediate | Struct]]
    closure_struct_args: dict[str, Pointer | Immediate | Struct]

    def __init__(self,
                 closure_call_template: NodeTemplate = _closure_call_template,
                 closure_suffix = "_closure",
                 writeback: bool = True,
                 generate_struct: bool = True):
        """
        Initialize the ClosureGeneration transformation pass.

        Parameters
        ----------
        closure_call_template : NodeTemplate, optional
            Template for generating closure function calls. Default is the
            global _closureCallTemplate.
        closure_suffix : str, optional
            Suffix to append to closure function names. Default is "_closure".
        writeback : bool, optional
            Whether to generate writeback code for closure arguments.
            Default is True.
        generate_struct : bool, optional
            Whether to generate argument structure definitions. Default is True.
        """
        super().__init__()
        self.closure_suffix = closure_suffix
        self.closure_template = _closure_template
        self.closure_call_template = closure_call_template
        self.closure_struct_def_template = _closure_struct_def_template
        self.closure_write_back_template = _closure_write_back_template
        self.writeback = writeback
        self.generate_struct = generate_struct

    # Don't override this
    def _generate_closure_struct(self, ctxt: NetworkContext, execution_block: ExecutionBlock):
        """
        Generate the closure argument structure.

        Analyzes the execution block to identify dynamic references and creates
        a struct type to hold all closure arguments. This struct will be used
        to pass arguments to the closure function.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer information.
        execution_block : ExecutionBlock
            The execution block to analyze for dynamic references.

        Notes
        -----
        This method populates the following instance attributes:
        - closure_struct_arg_type: The struct class type for closure arguments
        - closure_struct_args: The struct instance with argument mappings

        The method handles different buffer types:
        - TransientBuffer: Mapped to void pointers
        - StructBuffer: Excluded from closure arguments
        - Other buffers: Use their native types
        """

        # Add closure struct info to operatorRepresentation
        closure_struct_args_type: dict[str, type[Pointer | Immediate | Struct]] = {}
        closure_struct: dict[str, Pointer | Immediate | Struct] = {}
        mako_dynamic_references = self.extract_dynamic_references(ctxt, execution_block, True)

        for arg in mako_dynamic_references:
            ref = ctxt.lookup(arg)
            if isinstance(ref, TransientBuffer):
                closure_struct_args_type[ctxt._mangle(arg)] = pointer_class(VoidType)
            elif not isinstance(ref, StructBuffer):
                closure_struct_args_type[ctxt._mangle(arg)] = ref._type

            if not isinstance(ref, StructBuffer):
                closure_struct[ctxt._mangle(arg)] = arg

        struct_cls = struct_class(self.closure_name + "_args_t", closure_struct_args_type)
        self.closure_struct_arg_type = struct_cls
        self.closure_struct_args = struct_cls(closure_struct, ctxt)

    # Don't override this
    def _generate_closure_ctxt(self, ctxt: NetworkContext, node_name: str) -> NetworkContext:
        """
        Generate closure context and global definitions.

        Creates the closure function definition and struct type definition,
        then hoists them to the global scope. This includes generating
        the actual closure function code and the argument struct typedef.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context to modify with global definitions.
        node_name : str
            The name of the node for tracking dependencies.

        Returns
        -------
        NetworkContext
            The modified network context with closure definitions added.

        Notes
        -----
        This method generates and hoists the following global definitions:
        - Closure argument struct typedef
        - Closure function definition with argument casting and optional writeback
        """

        ret = ctxt.hoist_struct(self.closure_struct_args, self.closure_name + "_args", self.closure_struct_arg_type)
        ctxt.lookup(ret)._users.append(node_name)

        all_args = {
            "closureName": self.closure_name,
            "functionCall": self.function_call,
            "closureStructArgs": ctxt.lookup(self.closure_name + "_args").struct_dict,
            "closureStructArgName": self.closure_name + "_args",
            "writeback": self.writeback
        }

        # SCHEREMO: These are global definitions
        closure = self.closure_template.generate(all_args)
        closure_struct_def = self.closure_struct_def_template.generate(all_args)
        closure_struct_name = self.closure_name + '_args_t'

        ctxt.hoist_global_definition(closure_struct_name, closure_struct_def)
        ctxt.hoist_global_definition(self.closure_name, closure)

        return ctxt

    # Don't override this
    def _generate_closure_call(self, ctxt: NetworkContext, execution_block: ExecutionBlock,
                               node_name: str) -> tuple[NetworkContext, ExecutionBlock]:
        """
        Generate the closure call and replace the original execution block.

        Creates a new ClosureExecutionBlock that wraps the original execution
        with closure call code. This includes the closure function call and
        optional argument writeback code.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context for code generation.
        execution_block : ExecutionBlock
            The original execution block to wrap with closure calls.
        node_name : str
            The name of the node for struct generation.

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            A tuple containing:
            - The modified network context
            - The new ClosureExecutionBlock with closure calls

        Notes
        -----
        This method replaces the original function call with:
        1. A closure function call (added to the left)
        2. Optional argument writeback code (added to the right if enabled)
        3. Optional argument struct generation
        """

        all_args = {
            "closureName": self.closure_name,
            "functionCall": self.function_call,
            "closureStructArgs": ctxt.lookup(self.closure_name + "_args").struct_dict,
            "closureStructArgName": self.closure_name + "_args",
            "writeback": self.writeback
        }

        execution_block = ClosureExecutionBlock(None, execution_block)

        # SCHEREMO: These replace the function call
        execution_block.add_left(self.closure_call_template, all_args)
        if self.writeback:
            execution_block.add_right(self.closure_write_back_template, all_args)
        if self.generate_struct:
            ctxt, execution_block = ArgumentStructGeneration().apply(ctxt, execution_block, node_name, _no_verbosity)

        return ctxt, execution_block

    def apply(self,
              ctxt: NetworkContext,
              execution_block: ExecutionBlock,
              name: str,
              verbose: CodeGenVerbosity = _no_verbosity) -> tuple[NetworkContext, ExecutionBlock]:
        """
        Apply the closure generation transformation.

        Transforms the given execution block into a closure-based pattern
        by generating the necessary struct, closure function, and call site.
        This is the main entry point for the closure transformation.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context containing buffer and type information.
        execution_block : ExecutionBlock
            The execution block to transform into a closure pattern.
        name : str
            The base name for generating closure-related identifiers.
        verbose : CodeGenVerbosity, optional
            The verbosity level for code generation. Default is _NoVerbosity.

        Returns
        -------
        Tuple[NetworkContext, ExecutionBlock]
            A tuple containing:
            - The modified network context with closure definitions
            - The new ClosureExecutionBlock with closure call patterns

        Notes
        -----
        The transformation process includes:
        1. Generating a unique closure name with the specified suffix
        2. Capturing the original function call code
        3. Creating the closure argument struct
        4. Generating the closure function definition in global scope
        5. Replacing the original call with a closure call pattern
        """

        # Prepend underscore to avoid name issues when beginning with problematic characters (like numbers)
        self.closure_name = "_" + name + self.closure_suffix
        self.function_call = execution_block.generate(ctxt)
        self._generate_closure_struct(ctxt, execution_block)
        ctxt = self._generate_closure_ctxt(ctxt, name)
        ctxt, execution_block = self._generate_closure_call(ctxt, execution_block, name)
        return ctxt, execution_block
