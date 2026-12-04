# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import types

import mako.codegen as codegen
from mako.lexer import Lexer
from mako.parsetree import Expression, TemplateNode, Text
from mako.template import Template

from deeploy.abstract_data_types import Pointer, Struct
from deeploy.deeploy_types import ExecutionBlock, NetworkContext, OperatorRepresentation, VariableBuffer

_NULL: str = "NULL"


class IntrospectiveCodeTransformationMixIn():
    """A mix-in class providing introspective code transformation capabilities for template-based code generation.

    This class enables analysis and manipulation of template code by parsing it into an abstract syntax tree (AST),
    allowing for dynamic transformations such as variable indexing, dereferencing, and extraction of dynamic references.
    It is designed to work with template objects and their parse trees, supporting advanced code introspection and
    modification tasks commonly required in code generation frameworks.

    Key Features
    ------------
    - Parse template source code into a tree structure for introspection.
    - Programmatically index or dereference variables within templates.
    - Extract dynamic references (e.g., buffers, tensors) used in code blocks.
    - Support for unrolling struct references and distinguishing between local/global context.
    - Efficient caching of parse trees for repeated template analysis.

    Intended Usage
    --------------
    This mix-in is intended to be used with classes that manage code templates, enabling them to inspect and transform
    template code at runtime. It is particularly useful in scenarios where code generation must adapt dynamically to
    context or user input, such as in neural network frameworks or domain-specific languages.
    """

    parse_tree_dict: dict[int, TemplateNode] = {}

    @staticmethod
    def _generate_parse_tree(template: Template) -> TemplateNode:
        """Generate the parse tree for the given template.

        Parameters
        ----------
        template : Template
            The template to parse.

        Returns
        -------
        TemplateNode
            The root node of the parse tree.
        """
        return Lexer(template._source).parse()

    @staticmethod
    def _reconstruct_code(template: Template, node: TemplateNode) -> Template:
        """Reconstruct the template from the parse tree.

        Parameters
        ----------
        template : Template
            The template to modify.
        node : TemplateNode
            The parse tree node to use.

        Returns
        -------
        Template
            The modified template.
        """
        lexer = Lexer(template._source)
        source = codegen.compile(
            node,
            template.uri,
            None,
            default_filters = template.default_filters,
            buffer_filters = template.buffer_filters,
            imports = template.imports,
            future_imports = template.future_imports,
            source_encoding = lexer.encoding,
            generate_magic_comment = True,
            strict_undefined = template.strict_undefined,
            enable_loop = template.enable_loop,
            reserved_names = template.reserved_names,
        )
        module = types.ModuleType(template.module_id)
        code = compile(source, template.module_id, "exec")

        # Execute the compiled code in the module's namespace
        exec(code, module.__dict__, module.__dict__)

        template._code = code
        template.module = module
        template.callable_ = template.module.render_body
        return template

    @staticmethod
    def _index_pointer(parse_tree: TemplateNode, ptr_name: str, index: str) -> TemplateNode:
        """Index a pointer in the parse tree.

        Parameters
        ----------
        parse_tree : TemplateNode
            The parse tree to modify.
        ptr_name : str
            The name of the pointer to index.
        index : str
            The index to use.

        Returns
        -------
        TemplateNode
            The modified parse tree.
        """
        indexes = [
            i for i, node in enumerate(parse_tree.nodes) if isinstance(node, Expression) and node.text == ptr_name
        ]

        for offset, idx in enumerate(indexes):
            bracket_open = Text("[", source = "[", lineno = 0, pos = 0, filename = None)
            index_expr = Expression(index, '', source = index, lineno = 0, pos = 0, filename = None)
            bracket_close = Text("]", source = "]", lineno = 0, pos = 0, filename = None)
            parse_tree.nodes.insert(idx + 3 * offset + 1, bracket_open)
            parse_tree.nodes.insert(idx + 3 * offset + 2, index_expr)
            parse_tree.nodes.insert(idx + 3 * offset + 3, bracket_close)

        return parse_tree

    @staticmethod
    def index_vars(template: Template, var_names: list[str], index: str) -> None:
        """Index the specified variables in the given template.

        Modifies the template in place by indexing the specified variable names.

        Parameters
        ----------
        template : Template
            The template to modify.
        var_names : List[str]
            The variable names to index.
        index : str
            The index to use.
        """
        if len(var_names) == 0:
            return
        parse_tree = IntrospectiveCodeTransformationMixIn._generate_parse_tree(template)
        for name in var_names:
            parse_tree = IntrospectiveCodeTransformationMixIn._index_pointer(parse_tree, name, index)
        IntrospectiveCodeTransformationMixIn._reconstruct_code(template, parse_tree)

    @staticmethod
    def _dereference_pointer(parse_tree: TemplateNode, ptr_name: str) -> TemplateNode:
        """Dereference a pointer in the parse tree.

        Parameters
        ----------
        parse_tree : TemplateNode
            The parse tree to modify.
        ptr_name : str
            The name of the pointer to dereference.

        Returns
        -------
        TemplateNode
            The modified parse tree with dereferenced pointers.
        """
        indexes = [
            i for i, node in enumerate(parse_tree.nodes) if isinstance(node, Expression) and node.text == ptr_name
        ]

        for offset, idx in enumerate(indexes):
            text = Text("*", source = "*", lineno = 0, pos = 0, filename = None)
            parse_tree.nodes.insert(idx + offset, text)

        return parse_tree

    @staticmethod
    def dereference_vars(template: Template, var_names: list[str]) -> None:
        """Dereference the specified variables in the given template.

        This function modifies the provided template in place by dereferencing
        the variables listed in `var_names`. The template is modified in place.

        Parameters
        ----------
        template : Template
            The template object to be modified.
        var_names : list of str
            List of variable names to dereference within the template.
        """
        if len(var_names) == 0:
            return
        parse_tree = IntrospectiveCodeTransformationMixIn._generate_parse_tree(template)
        for name in var_names:
            parse_tree = IntrospectiveCodeTransformationMixIn._dereference_pointer(parse_tree, name)
        IntrospectiveCodeTransformationMixIn._reconstruct_code(template, parse_tree)

    def extract_dynamic_references(self,
                                   ctxt: NetworkContext,
                                   execution_block: ExecutionBlock = None,
                                   unroll_structs = False,
                                   include_global_references = False):
        """Extract all dynamic references from the given execution block.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context.
        execution_block : ExecutionBlock, optional
            The execution block.
        unroll_structs : bool, optional
            Whether to unroll structs.
        include_global_references : bool, optional
            Whether to include global references.

        Returns
        -------
        List[str]
            A list of dynamic references.
        """

        mako_dynamic_references = []
        for code_snippet in execution_block.code_snippets:
            template, op_repr = code_snippet.template, code_snippet.op_repr

            new_refs = self._extract_dynamic_expressions(ctxt, op_repr, template.template, unroll_structs,
                                                         include_global_references)

            mako_dynamic_references += new_refs

        ret = IntrospectiveCodeTransformationMixIn._fix_ctxt_ordering(ctxt,
                                                                      list(dict.fromkeys(mako_dynamic_references)))

        return ret

    @staticmethod
    def _fix_ctxt_ordering(ctxt: NetworkContext, name_list: list[str]) -> list[str]:
        """Fix the ordering of context names based on their appearance in the context.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context.
        name_list : List[str]
            The list of context names to order.

        Returns
        -------
        List[str]
            The ordered list of context names.
        """
        order_list = [*ctxt.global_objects.keys(), *ctxt.local_objects.keys()]
        _name_list = sorted(name_list.copy(), key = lambda key: order_list.index(key))

        return _name_list

    def _extract_dynamic_expressions(self,
                                     ctxt: NetworkContext,
                                     op_repr: OperatorRepresentation,
                                     template: Template,
                                     unroll_structs = False,
                                     include_global_references = False):
        """Extract dynamic expressions from the given template.

        Parameters
        ----------
        ctxt : NetworkContext
            The network context.
        op_repr : OperatorRepresentation
            The operator representation mapping expressions to their representations.
        template : Template
            The template to extract expressions from.
        unroll_structs : bool, optional
            Whether to recursively unroll struct references. Defaults to False.
        include_global_references : bool, optional
            Whether to include global references in the result. Defaults to False.

        Returns
        -------
        List[str]
            A list of dynamic expressions, including local (and optionally global) references.
        """
        code_hash = hash(template._source)

        if code_hash in self.parse_tree_dict.keys():
            mako_parse_tree = self.parse_tree_dict[code_hash]
        else:
            # Parse the user-provided template
            mako_parse_tree = IntrospectiveCodeTransformationMixIn._generate_parse_tree(template)
            self.parse_tree_dict[code_hash] = mako_parse_tree

        # Filter parsing tree for expressions
        mako_expressions = [node.text for node in mako_parse_tree.nodes if isinstance(node, Expression)]

        # Filter represented expressions
        represented_expressions = [op_repr[expr] for expr in mako_expressions if expr in op_repr]

        # Add in mako expressions that are accessed through pageargs
        # Required for unknown number of data dimensions
        for expr in mako_expressions:
            if expr.startswith("pageargs["):
                # Extract key inside pageargs[]
                key = expr[len("pageargs["):-1]
                assert key.startswith("'") or key.startswith(
                    "\""), f"pageargs key must begin with a string literal, got: {key}"

                # Extract initial string literal (between first 2 " or ' characters)
                quote_char = key[0]
                end_idx = key.find(quote_char, 1)
                key = key[1:end_idx]

                assert end_idx != -1, f"pageargs key missing closing quote: {expr}"

                # Search for all expressions that begin with the given key
                for expr_key in op_repr.keys():
                    if expr_key.startswith(key):
                        represented_expressions.append(op_repr[expr_key])

        # Filter buffers from expressions
        references = [expr for expr in represented_expressions if ctxt.is_buffer(expr)]

        if unroll_structs:

            def _unroll_struct_references(val: Struct) -> list[str]:
                assert isinstance(val, Struct)
                # Recursively unroll struct references
                struct_references = []
                for field in val.value.values():
                    if isinstance(field, Struct):
                        struct_references += _unroll_struct_references(field)
                    elif isinstance(field, Pointer) and field.reference_name != _NULL:
                        struct_references.append(field.reference_name)
                return struct_references

            # Unroll local struct references
            for ref in references:
                if hasattr(ctxt.lookup(ref), "struct_dict"):
                    references += _unroll_struct_references(ctxt.lookup(ref).struct_dict)

        # Filter expressions for local variables contained in operatorRepresentation
        local_references = [ref for ref in references if ctxt.is_local(ref)]

        # Filter expressions for global variables contained in operatorRepresentation
        global_references = [ref for ref in references if ctxt.is_global(ref)]

        # Filter for dynamically allocated tensors
        dynamic_local_references = [ref for ref in local_references if ctxt.lookup(ref)._deploy]
        dynamic_global_references = [ref for ref in global_references if isinstance(ctxt.lookup(ref), VariableBuffer)]

        if include_global_references:
            return dynamic_local_references + dynamic_global_references
        else:
            return dynamic_local_references
