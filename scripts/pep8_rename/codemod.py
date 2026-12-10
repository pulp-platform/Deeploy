# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Rename Deeploy's Python names to PEP 8 from the reviewed map (restructuring Phase 0, step 0.4).

Reads ``rename_map.csv`` (written by ``inventory.py`` and reviewed by hand) and rewrites the Python files of a
repository IN PLACE. Run it on a clean checkout and review the result with ``git diff``. Modules and packages
are not renamed here (step 0.5).

The rename is position-aware, not a search-and-replace:

* a plain name is renamed through LibCST's scope analysis: each definition (variable, parameter, function,
  class, ``from ... import name``) together with exactly the references that resolve to it;
* ``x.name`` is renamed only for attributes, methods and module-level objects;
* keyword arguments (``f(name = ...)``) only for parameters and class attributes;
* strings only where they name the Python object: ``getattr``/``hasattr``/``setattr``/``delattr``,
  ``__slots__``, the namespace dict of ``type(...)``, the name of a ``TypeVar``/``NewType``/``namedtuple``, and
  ``.attr`` inside Mako ``${...}`` / ``% ...`` / ``<% %>`` expressions;
* ``add_argument("--oldName")`` keeps the command-line flag and gets ``dest = "new_name"``.

Usage::

    python scripts/pep8_rename/codemod.py --repo <checkout> [--map scripts/pep8_rename/rename_map.csv]
"""

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import libcst as cst
from libcst.metadata import Assignment, MetadataWrapper, ScopeProvider

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import ROOTS, python_files  # noqa: E402

ATTRIBUTE_KINDS = {"attribute", "class_attr", "method", "module_var", "function", "class"}
KEYWORD_KINDS = {"parameter", "class_attr"}
IMPORTABLE_KINDS = {"module_var", "function", "class"}
GETATTR_LIKE = {"getattr", "hasattr", "setattr", "delattr"}
# Inside these methods, a string equal to an attribute name is that attribute (e.g. `del d['allocTemplate']`).
STATE_HOOKS = {"__getstate__", "__setstate__", "__reduce__", "__reduce_ex__"}
NAMED_FACTORIES = {"TypeVar", "NewType", "namedtuple"}
_MAKO_EXPRESSION = re.compile(r"\$\{[^}]*\}|^[ \t]*%[^\n]*$|<%.*?%>", re.M | re.S)


def load_map(path: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Return {old: new} for every name to rename (modules and packages excluded) and {old: kinds}."""
    renames, kinds = {}, {}
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["kind"] in ("module", "package") or row["decision"] == "skip":
                continue
            new = row["decision"] or row["new"]
            if new != row["old"]:
                renames[row["old"]] = new
                kinds[row["old"]] = set(row["kind"].split("+"))
    return renames, kinds


def _string_value(node: cst.CSTNode) -> str | None:
    if isinstance(node, cst.SimpleString):
        return node.evaluated_value if isinstance(node.evaluated_value, str) else None
    return None


def _with_value(node: cst.SimpleString, value: str) -> cst.SimpleString:
    return node.with_changes(value = node.prefix + node.quote + value + node.quote)


def _callee(call: cst.Call) -> str | None:
    func = call.func
    if isinstance(func, cst.Name):
        return func.value
    if isinstance(func, cst.Attribute):
        return func.attr.value
    return None


class Renamer(cst.CSTTransformer):
    METADATA_DEPENDENCIES = (ScopeProvider,)

    def __init__(self, renames: dict[str, str], kinds: dict[str, set[str]], internal_modules: set[str], stats: Counter):
        super().__init__()
        self.renames = renames
        self.kinds = kinds
        self.internal_modules = internal_modules
        self.attribute_renames = {o: n for o, n in renames.items() if kinds[o] & ATTRIBUTE_KINDS}
        self.keyword_renames = {o: n for o, n in renames.items() if kinds[o] & KEYWORD_KINDS}
        self.string_renames = {o: n for o, n in renames.items() if kinds[o] & {"attribute", "class_attr", "method"}}
        self.stats = stats
        self.name_nodes: set[int] = set()  # ids of cst.Name nodes to rename
        self.import_paths: set[int] = set()  # ids of nodes inside `import x.y` / `from x.y import` module paths
        self.attribute_keys: set[int] = set()  # ids of strings that name an attribute (state hooks, __dict__[...])
        self._functions: list[str] = []

    # -- collection, once per module -------------------------------------------------------------------------
    def visit_Module(self, node: cst.Module) -> None:
        scopes = set(self.metadata[ScopeProvider].values()) - {None}
        for scope in scopes:
            for assignment in scope.assignments:
                if not isinstance(assignment, Assignment) or assignment.name not in self.renames:
                    continue
                target = self._definition_name(assignment.node, assignment.name)
                if target is None:
                    continue
                self.name_nodes.add(id(target))
                for access in assignment.references:
                    if isinstance(access.node, cst.Name) and access.node.value == assignment.name:
                        self.name_nodes.add(id(access.node))

    def _definition_name(self, node: cst.CSTNode, name: str) -> cst.Name | None:
        """The Name to rename for a definition, or None if the map does not list this kind of definition.

        E.g. the class ``VariableBuffer`` keeps its name although the attribute ``self.VariableBuffer`` is renamed.
        """
        kinds = self.kinds[name]
        if isinstance(node, cst.Name):
            return node if kinds & {"local", "module_var", "class_attr"} else None
        if isinstance(node, cst.Param):
            return node.name if "parameter" in kinds else None
        if isinstance(node, cst.FunctionDef):
            return node.name if kinds & {"function", "method"} else None
        if isinstance(node, cst.ClassDef):
            return node.name if "class" in kinds else None
        if not kinds & IMPORTABLE_KINDS:
            return None
        if isinstance(node, cst.ImportFrom) and self._is_internal(node) and not isinstance(node.names, cst.ImportStar):
            # `from deeploy_module import oldName` (no alias): the source module renames it, so do its uses.
            for alias in node.names:
                if alias.asname is None and isinstance(alias.name, cst.Name) and alias.name.value == name:
                    return alias.name
        return None  # `import a.b`, an explicit alias the importer chose, or a third-party import

    def _is_internal(self, node: cst.ImportFrom) -> bool:
        if node.relative:
            return True
        root = node.module
        while isinstance(root, cst.Attribute):
            root = root.value
        return isinstance(root, cst.Name) and root.value in self.internal_modules

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
        self._functions.append(node.name.value)

    def leave_FunctionDef(self, original: cst.FunctionDef, updated: cst.FunctionDef) -> cst.FunctionDef:
        self._functions.pop()
        return updated

    def visit_SimpleString(self, node: cst.SimpleString) -> None:
        if self._functions and self._functions[-1] in STATE_HOOKS:
            self.attribute_keys.add(id(node))

    def visit_Subscript(self, node: cst.Subscript) -> None:
        # x.__dict__["name"]
        if isinstance(node.value, cst.Attribute) and node.value.attr.value == "__dict__":
            for element in node.slice:
                if isinstance(element.slice, cst.Index):
                    self.attribute_keys.add(id(element.slice.value))

    def visit_Import(self, node: cst.Import) -> None:
        for alias in node.names:
            self._mark_import_path(alias.name)

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        if node.module is not None:
            self._mark_import_path(node.module)
        # The imported name itself (`from m import oldName as alias` too): the source module renames it.
        if self._is_internal(node) and not isinstance(node.names, cst.ImportStar):
            for alias in node.names:
                name = alias.name.value if isinstance(alias.name, cst.Name) else None
                if name in self.renames and self.kinds[name] & IMPORTABLE_KINDS:
                    self.name_nodes.add(id(alias.name))

    def _mark_import_path(self, node: cst.CSTNode) -> None:
        self.import_paths.add(id(node))
        if isinstance(node, cst.Attribute):
            self._mark_import_path(node.value)
            self.import_paths.add(id(node.attr))

    # -- rewriting -----------------------------------------------------------------------------------------
    def leave_Name(self, original: cst.Name, updated: cst.Name) -> cst.Name:
        if id(original) in self.name_nodes:
            self.stats["names"] += 1
            return updated.with_changes(value = self.renames[original.value])
        return updated

    def leave_Attribute(self, original: cst.Attribute, updated: cst.Attribute) -> cst.Attribute:
        attr = original.attr.value
        if id(original) in self.import_paths or attr not in self.attribute_renames:
            return updated
        self.stats["attributes"] += 1
        return updated.with_changes(attr = cst.Name(self.attribute_renames[attr]))

    def leave_Arg(self, original: cst.Arg, updated: cst.Arg) -> cst.Arg:
        if original.keyword is not None and original.keyword.value in self.keyword_renames:
            self.stats["keywords"] += 1
            return updated.with_changes(keyword = cst.Name(self.keyword_renames[original.keyword.value]))
        return updated

    def leave_Call(self, original: cst.Call, updated: cst.Call) -> cst.Call:
        callee = _callee(original)
        args = list(updated.args)
        if callee in GETATTR_LIKE and len(args) >= 2:
            args[1] = self._rename_string_arg(args[1], self.string_renames)
        elif callee in NAMED_FACTORIES and args:
            args[0] = self._rename_string_arg(args[0], self.renames)
            if callee == "namedtuple" and len(args) >= 2:
                args[1] = args[1].with_changes(value = self._rename_fields(args[1].value))
        elif callee == "type" and len(args) == 3 and isinstance(args[2].value, cst.Dict):
            args[2] = args[2].with_changes(value = self._rename_dict_keys(args[2].value))
        elif callee == "add_argument":
            args = self._add_dest(args)
        return updated.with_changes(args = args)

    def _rename_string_arg(self, arg: cst.Arg, renames: dict[str, str]) -> cst.Arg:
        value = _string_value(arg.value)
        if value in renames:
            self.stats["strings"] += 1
            return arg.with_changes(value = _with_value(arg.value, renames[value]))
        return arg

    def _rename_fields(self, node: cst.BaseExpression) -> cst.BaseExpression:
        """namedtuple field names: "a b", "a, b" or ["a", "b"]; they are attributes of the tuple."""
        if isinstance(node, cst.SimpleString) and isinstance(node.evaluated_value, str):
            # Any mapped name: a field is an attribute of the tuple even if the map only saw it as a local/parameter
            fields = re.sub(r"[A-Za-z_][A-Za-z0-9_]*", lambda m: self.renames.get(m.group(), m.group()),
                            node.evaluated_value)
            if fields != node.evaluated_value:
                self.stats["strings"] += 1
                return _with_value(node, fields)
            return node
        return self._rename_slots(node)

    def _rename_dict_keys(self, node: cst.Dict) -> cst.Dict:
        elements = []
        for element in node.elements:
            key = _string_value(getattr(element, "key", None))
            if key in self.string_renames:
                self.stats["strings"] += 1
                element = element.with_changes(key = _with_value(element.key, self.string_renames[key]))
            elements.append(element)
        return node.with_changes(elements = elements)

    def _add_dest(self, args: list[cst.Arg]) -> list[cst.Arg]:
        """Keep the command-line flag; point its `dest` at the new name, as `args.<name>` is renamed too."""
        for i, arg in enumerate(args):
            if arg.keyword is not None and arg.keyword.value == "dest":
                return [*args[:i], self._rename_string_arg(arg, self.attribute_renames), *args[i + 1:]]
        for arg in args:
            flag = _string_value(arg.value)
            if arg.keyword is None and flag and flag.startswith("--") and flag[2:] in self.attribute_renames:
                self.stats["cli_dest"] += 1
                dest = cst.Arg(keyword = cst.Name("dest"),
                               value = cst.SimpleString(f'"{self.attribute_renames[flag[2:]]}"'),
                               equal = cst.AssignEqual(whitespace_before = cst.SimpleWhitespace(" "),
                                                       whitespace_after = cst.SimpleWhitespace(" ")))
                last = args[-1].with_changes(comma = cst.Comma(whitespace_after = cst.SimpleWhitespace(" ")))
                return [*args[:-1], last, dest]
        return args

    def leave_Assign(self, original: cst.Assign, updated: cst.Assign) -> cst.Assign:
        is_slots = any(isinstance(t.target, cst.Name) and t.target.value == "__slots__" for t in original.targets)
        return updated.with_changes(value = self._rename_slots(updated.value)) if is_slots else updated

    def leave_AnnAssign(self, original: cst.AnnAssign, updated: cst.AnnAssign) -> cst.AnnAssign:
        # `__slots__: list[str] = [...]`
        is_slots = isinstance(original.target, cst.Name) and original.target.value == "__slots__"
        return updated.with_changes(value = self._rename_slots(updated.value)) if is_slots else updated

    def _rename_slots(self, value: cst.BaseExpression | None) -> cst.BaseExpression | None:
        if not isinstance(value, (cst.List, cst.Tuple)):
            return value
        elements = []
        for element in value.elements:
            name = _string_value(element.value)
            if name in self.string_renames:
                self.stats["strings"] += 1
                element = element.with_changes(value = _with_value(element.value, self.string_renames[name]))
            elements.append(element)
        return value.with_changes(elements = elements)

    def leave_SimpleString(self, original: cst.SimpleString, updated: cst.SimpleString) -> cst.SimpleString:
        value = _string_value(original)
        if id(original) in self.attribute_keys and value in self.string_renames:
            self.stats["strings"] += 1
            return _with_value(updated, self.string_renames[value])
        if "${" not in updated.value and "%" not in updated.value:
            return updated

        def rename_attributes(match: re.Match) -> str:
            return re.sub(r"\.(\s*)([A-Za-z_][A-Za-z0-9_]*)\b",
                          lambda m: "." + m.group(1) + self.string_renames.get(m.group(2), m.group(2)), match.group())

        value = _MAKO_EXPRESSION.sub(rename_attributes, updated.value)
        if value != updated.value:
            self.stats["template_attributes"] += 1
            return updated.with_changes(value = value)
        return updated


def internal_module_names(repo: Path) -> set[str]:
    """Top-level names Deeploy's own code imports: the Deeploy package and the scripts next to each other."""
    names = {"Deeploy"}
    for root in ROOTS:
        for child in (repo / root).iterdir():
            if child.suffix == ".py":
                names.add(child.stem)
            elif child.is_dir() and (child / "__init__.py").exists():
                names.add(child.name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--repo", type = Path, required = True, help = "checkout to rewrite in place")
    parser.add_argument("--map", type = Path, default = Path(__file__).resolve().parent / "rename_map.csv")
    args = parser.parse_args()

    renames, kinds = load_map(args.map)
    internal_modules = internal_module_names(args.repo)
    stats: Counter[str] = Counter()
    changed = 0
    for path in python_files(args.repo):
        source = path.read_text()
        module = MetadataWrapper(cst.parse_module(source))
        result = module.visit(Renamer(renames, kinds, internal_modules, stats)).code
        if result != source:
            path.write_text(result)
            changed += 1
    print(f"{len(renames)} names in the map, {changed} files changed")
    print(", ".join(f"{k} {v}" for k, v in sorted(stats.items())))


if __name__ == "__main__":
    main()
