# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Inventory of the non-PEP 8 names Deeploy defines (restructuring Phase 0, step 0.3).

Reads every Python file, changes nothing, and writes a CSV with one row per name to rename: the proposed
PEP 8 name, how often it occurs, and flags for the cases a reviewer must look at. The reviewed CSV is the
input of the rename codemod (step 0.4).

Run it inside the Deeploy container, so the external libraries it checks against are importable::

    python scripts/pep8_rename/inventory.py --output rename_map.csv

Type aliases (module-level ``CapWords = dict[...]``, ``Literal[...]``, ``A | B``, ``TypeVar(...)``) and class
aliases (``CapWords = OtherClass``) keep their CapWords names, as PEP 8 recommends, and are not listed.

Flags
-----
external         the name is also an attribute of a library Deeploy uses (ortools, onnx, numpy, logging,
                 ...): a name-based rename would also rewrite calls into that library.
in_string        the name occurs inside a string that is not a docstring (Mako template, getattr, dict key,
                 argparse option): the codemod does not touch strings, so these need a manual decision.
collides         the proposed name is already defined in the same scope (function, module, or class attributes
                 and methods, which share one namespace), or another name maps to the same new name and both
                 are used in one file.
shadows_builtin  the proposed name is a Python builtin or keyword.
check_spelling   the automatic conversion is uncertain (acronyms, single letters): check the proposal.
"""

import argparse
import ast
import builtins
import csv
import importlib
import io
import keyword
import re
import sys
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOTS = ("Deeploy", "DeeployTest", "Tutorials", "scripts")
# pep8_rename: this tool itself (LibCST calls its visitor methods, e.g. leave_Name, by name)
EXCLUDED_DIRS = {"third_party", "toolchain", "install", "__pycache__", "TestFiles", "Tests", "pep8_rename"}
EXCLUDED_DIR_PREFIXES = ("TEST_",)
# Folders that keep their name (not importable; CI, docs and scripts use the path). Their contents are renamed.
KEPT_DIRS = {"DeeployTest"}

# Library objects whose attribute names must not be renamed.
EXTERNAL_OBJECTS = {
    "ortools.constraint_solver.pywrapcp": ["Solver", "IntVar", "IntExpr", "SolutionCollector", "Constraint"],
    "onnx_graphsurgeon": ["Graph", "Node", "Variable", "Constant", "Tensor"],
    "onnx": ["ModelProto", "GraphProto", "NodeProto", "TensorProto", "AttributeProto", "helper", "numpy_helper"],
    "google.protobuf.message": ["Message"],
    "numpy": ["ndarray", "dtype"],
    "mako.template": ["Template"],
    "logging": ["Logger", "Formatter", "Handler", "LoggerAdapter"],
    "argparse": ["ArgumentParser", "Namespace"],
}

# Fixed spellings (restructuring plan, decided 2026-12-01). Platform names are one word; known acronyms are
# separate words even when stacked (CMSISCLCABinding -> cmsis_clca_binding). Matching is case-sensitive.
FIXED_WORDS = {
    "PULPOpen": "pulpopen",
    "MemPool": "mempool",
    "SoftHier": "softhier",
    "CortexM": "cortexm",
    "GAP9": "gap9",
    "XDNA2": "xdna2",
    "Xheep": "xheep",
    "XHeep": "xheep",
    "GVSoC": "gvsoc",
    "iDMA": "idma",
    "Im2Col": "im2col",
}
ACRONYMS = ("CMSIS", "CLCA", "MHSA", "ITA", "RQS", "RQ", "GEMM", "GELU", "RMS", "SSR", "SGD", "FP", "MMA", "MM", "DW",
            "PW", "IO", "ONNX", "DMA", "MCHAN", "NCHW", "NHWC", "NCWH", "ReLU")
# Integer variants of operators carry a lowercase `i` prefix (iSoftmax, iRQSGELU); it becomes its own word.
I_PREFIXED = ("RQS", "GELU", "Softmax", "LayerNorm", "Layernorm", "RMSNorm", "RMSnorm", "RMS", "Hardswish", "NoNorm",
              "LeakyReLU")

_I_PREFIX = re.compile(r"i(?=(%s))" % "|".join(I_PREFIXED))
_FIXED_WORD = re.compile("|".join(sorted((re.escape(w) for w in [*FIXED_WORDS, *ACRONYMS]), key = len, reverse = True)))
_ACRONYM_THEN_WORD = re.compile(r"([A-Z]+)([A-Z][a-z])")
_LOWER_THEN_UPPER = re.compile(r"([a-z0-9])([A-Z])")
_DIGIT_LETTER = re.compile(r"(\d)_([a-z])(?=_|$)")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _split_words(segment: str) -> str:
    segment = _ACRONYM_THEN_WORD.sub(r"\1_\2", segment)
    return _LOWER_THEN_UPPER.sub(r"\1_\2", segment).lower().strip("_")


def to_snake_case(name: str) -> str:
    """Convert ``camelCase``/``PascalCase`` to ``snake_case``, keeping leading underscores.

    ``mapPlatform`` -> ``map_platform``, ``getHWConstraints`` -> ``get_hw_constraints``,
    ``NCHWtoNHWC`` -> ``nchw_to_nhwc``, ``Conv2D`` -> ``conv2d``, ``MemPoolOptimizer`` -> ``mempool_optimizer``,
    ``PULPiRQSGELUBindings`` -> ``pulp_i_rqs_gelu_bindings``, ``MHSA_1H`` -> ``mhsa_1h``.
    """
    core = name.lstrip("_")
    prefix = name[:len(name) - len(core)]
    if is_constant_case(core):  # already split by underscores: _WEIGHT_BANDWIDTH -> _weight_bandwidth
        return prefix + core.lower()
    core = _I_PREFIX.sub("_i_", core)
    words, position = [], 0
    for match in _FIXED_WORD.finditer(core):
        words.append(_split_words(core[position:match.start()]))
        words.append(FIXED_WORDS.get(match.group(), match.group().lower()))
        position = match.end()
    words.append(_split_words(core[position:]))
    snake = re.sub(r"_+", "_", "_".join(w.strip("_") for w in words if w.strip("_")))
    return prefix + _DIGIT_LETTER.sub(r"\1\2", snake)


def to_cap_words(name: str) -> str:
    """Remove inner underscores from a class name, keeping leading ones: ``_Conv2D_8_Template`` -> ``_Conv2D8Template``."""
    core = name.lstrip("_")
    prefix = name[:len(name) - len(core)]
    return prefix + "".join(part[:1].upper() + part[1:] for part in core.split("_"))


def is_snake_case(name: str) -> bool:
    return name == name.lower()


def is_constant_case(name: str) -> bool:
    plain = re.sub(r"\d+x\d+", "", name)  # kernel sizes such as 3x3 are not lowercase words
    return plain == plain.upper() and any(c.isalpha() for c in plain) and len(name.strip("_")) > 1


def is_cap_words(name: str) -> bool:
    """CapWords, also allowing the integer-variant prefix (iSoftmaxParser; decided 2026-12-01)."""
    core = name.lstrip("_")
    core = core[1:] if len(core) > 1 and core[0] == "i" and core[1].isupper() else core
    return bool(core) and core[0].isupper() and "_" not in core


def needs_check(old: str, new: str) -> bool:
    """Heuristic: acronyms not in the fixed spellings, or single-letter words, deserve a human look."""
    words = [w for w in new.strip("_").split("_") if w != "i"]
    unknown_acronym = re.search(r"[A-Z]{2,}", _FIXED_WORD.sub("", old))
    return bool(unknown_acronym) or any(len(w) == 1 for w in words) or len(old.strip("_")) == 1


Scope = tuple[str, ...]

# Attributes, methods and class attributes share one namespace through `self`, across classes.
ATTRIBUTE_SCOPE: Scope = ("<attributes>",)


@dataclass
class Entry:
    kinds: set[str] = field(default_factory = set)
    definitions: list[str] = field(default_factory = list)
    files: set[str] = field(default_factory = set)
    scopes: set[Scope] = field(default_factory = set)


class DefinitionCollector(ast.NodeVisitor):
    """Collect every name a file defines per scope, and the non-PEP 8 ones by kind."""

    def __init__(self, path: str, entries: dict[str, Entry], scope_names: dict[Scope, set[str]]):
        self._path = path
        self._entries = entries
        self._scope_names = scope_names
        self._scopes: list[str] = ["module"]
        self._qualname: list[str] = []

    def _scope(self, kind: str) -> Scope:
        if kind in ("method", "attribute", "class_attr"):
            return ATTRIBUTE_SCOPE
        return (self._path, *self._qualname)

    def _add(self, name: str, kind: str, node: ast.AST) -> None:
        scope = self._scope(kind)
        self._scope_names[scope].add(name)
        if name.startswith("__") and name.endswith("__"):
            return
        if kind == "class":
            if is_cap_words(name):
                return
        elif is_snake_case(name) or (kind in ("module_var", "class_attr") and is_constant_case(name)):
            return
        entry = self._entries[name]
        entry.kinds.add(kind)
        entry.files.add(self._path)
        entry.scopes.add(scope)
        if len(entry.definitions) < 3:
            entry.definitions.append(f"{self._path}:{node.lineno}")

    def _add_target(self, target: ast.AST, kind: str) -> None:
        for node in ast.walk(target):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self._add(node.id, kind, node)

    def _variable_kind(self) -> str:
        return {"module": "module_var", "class": "class_attr"}.get(self._scopes[-1], "local")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._add(node.name, "class", node)
        self._scopes.append("class")
        self._qualname.append(node.name)
        self.generic_visit(node)
        self._qualname.pop()
        self._scopes.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        if not isinstance(node, ast.Lambda):
            self._add(node.name, "method" if self._scopes[-1] == "class" else "function", node)
        self._scopes.append("function")
        self._qualname.append(f"{getattr(node, 'name', '<lambda>')}:{node.lineno}")
        arguments = node.args
        for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs + [arguments.vararg, arguments.kwarg]:
            if arg is not None and arg.arg not in ("self", "cls"):
                self._add(arg.arg, "parameter", arg)
        self.generic_visit(node)
        self._qualname.pop()
        self._scopes.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function
    visit_Lambda = _visit_function

    def _is_type_alias(self, node: ast.Assign | ast.AnnAssign) -> bool:
        """Module-level ``CapWords = dict[...] | Literal[...] | A | B | TypeVar(...) | OtherClass``: PEP 8 keeps CapWords."""
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if self._scopes[-1] != "module" or len(targets) != 1 or not isinstance(targets[0], ast.Name):
            return False
        if not is_cap_words(targets[0].id):
            return False
        if isinstance(node, ast.AnnAssign):
            return getattr(node.annotation, "id", getattr(node.annotation, "attr", None)) == "TypeAlias"
        value = node.value
        if isinstance(value, ast.Call):
            return getattr(value.func, "id", getattr(value.func, "attr", None)) in ("TypeVar", "NewType")
        if isinstance(value, (ast.Name, ast.Attribute)):
            return is_cap_words(getattr(value, "id", getattr(value, "attr", "")))
        return isinstance(value, ast.Subscript) or (isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr))

    def visit_Assign(self, node: ast.Assign) -> None:
        if self._is_type_alias(node):
            self._scope_names[self._scope("module_var")].add(node.targets[0].id)
            self.generic_visit(node)
            return
        for target in node.targets:
            self._add_target(target, self._variable_kind())
            self._add_self_attributes(target)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self._is_type_alias(node):
            self._scope_names[self._scope("module_var")].add(node.target.id)
            self.generic_visit(node)
            return
        self._add_target(node.target, self._variable_kind())
        self._add_self_attributes(node.target)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._add_self_attributes(node.target)
        self.generic_visit(node)

    def _visit_loop_target(self, node: ast.For | ast.AsyncFor | ast.comprehension) -> None:
        self._add_target(node.target, self._variable_kind())
        self.generic_visit(node)

    visit_For = _visit_loop_target
    visit_AsyncFor = _visit_loop_target
    visit_comprehension = _visit_loop_target

    def visit_withitem(self, node: ast.withitem) -> None:
        if node.optional_vars is not None:
            self._add_target(node.optional_vars, self._variable_kind())
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._add(node.name, self._variable_kind(), node)
        self.generic_visit(node)

    def _add_self_attributes(self, target: ast.AST) -> None:
        for node in ast.walk(target):
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name) and node.value.id == "self"):
                self._add(node.attr, "attribute", node)


def python_files(repo: Path) -> list[Path]:
    files = []
    for root in ROOTS:
        for path in sorted((repo / root).rglob("*.py")):
            parts = path.relative_to(repo).parts[:-1]
            if any(p in EXCLUDED_DIRS or p.startswith(EXCLUDED_DIR_PREFIXES) for p in parts):
                continue
            files.append(path)
    return files


def docstring_lines(tree: ast.AST) -> set[int]:
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(
                    first.value.value, str):
                lines.add(first.lineno)
    return lines


def external_names() -> set[str]:
    names = set(dir(builtins))
    for module_name, objects in EXTERNAL_OBJECTS.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            print(f"warning: cannot import {module_name}; its names are not checked", file = sys.stderr)
            continue
        names.update(dir(module))
        for obj_name in objects:
            names.update(dir(getattr(module, obj_name, None)))
    return names


def path_rows(repo: Path, files: list[Path]) -> list[dict[str, str]]:
    """One row per module file or package directory whose name is not snake_case."""
    rows = {}
    for path in files:
        rel = path.relative_to(repo)
        for i, part in enumerate(rel.parts):
            name = part[:-3] if part.endswith(".py") else part
            if is_snake_case(name) or name.startswith("__") or name in KEPT_DIRS:
                continue
            old = "/".join(rel.parts[:i + 1])
            kind = "module" if part.endswith(".py") else "package"
            new = "/".join([*(p for p in rel.parts[:i]), to_snake_case(name) + (".py" if kind == "module" else "")])
            rows[old] = {"kind": kind, "old": old, "new": new}
    return list(rows.values())


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--repo", type = Path, default = Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type = Path, required = True)
    args = parser.parse_args()

    files = python_files(args.repo)
    entries: dict[str, Entry] = defaultdict(Entry)
    scope_names: dict[Scope, set[str]] = defaultdict(set)
    code_refs: Counter[str] = Counter()
    string_refs: Counter[str] = Counter()
    docstring_refs: Counter[str] = Counter()

    sources = {}
    for path in files:
        rel = str(path.relative_to(args.repo))
        source = path.read_text()
        tree = ast.parse(source, filename = rel)
        sources[rel] = (source, docstring_lines(tree))
        DefinitionCollector(rel, entries, scope_names).visit(tree)

    files_using: dict[str, set[str]] = defaultdict(set)
    for rel, (source, docstrings) in sources.items():
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.NAME and token.string in entries:
                code_refs[token.string] += 1
                files_using[token.string].add(rel)
            elif token.type == tokenize.STRING:
                counter = docstring_refs if token.start[0] in docstrings else string_refs
                for word in _IDENTIFIER.findall(token.string):
                    if word in entries:
                        counter[word] += 1

    external = external_names()
    new_names = {
        old: (to_cap_words(old) if entry.kinds == {"class"} else to_snake_case(old)) for old, entry in entries.items()
    }
    olds_by_new: dict[str, list[str]] = defaultdict(list)
    for old, new in new_names.items():
        olds_by_new[new].append(old)

    rows = []
    for old, entry in sorted(entries.items()):
        new = new_names[old]
        flags = []
        if old in external:
            flags.append("external")
        if string_refs[old]:
            flags.append("in_string")
        # A scope sees its own names and those of every enclosing scope (function -> class -> module).
        visible = {scope[:i] for scope in entry.scopes for i in range(1, len(scope) + 1)}
        clashes_in_scope = new != old and any(new in scope_names[scope] for scope in visible)
        # Two names mapped to the same new name only conflict where both are used in one file.
        merges_in_file = any(files_using[old] & files_using[peer] for peer in olds_by_new[new] if peer != old)
        if clashes_in_scope or merges_in_file:
            flags.append("collides")
        if new in dir(builtins) or keyword.iskeyword(new):
            flags.append("shadows_builtin")
        if needs_check(old, new):
            flags.append("check_spelling")
        rows.append({
            "kind": "+".join(sorted(entry.kinds)),
            "old": old,
            "new": new,
            "code_refs": code_refs[old],
            "string_refs": string_refs[old],
            "docstring_refs": docstring_refs[old],
            "files": len(entry.files),
            "flags": " ".join(flags),
            "defined_at": " ".join(entry.definitions),
            "decision": "",
        })
    rows.extend({**row, "decision": ""} for row in path_rows(args.repo, files))

    columns = [
        "kind", "old", "new", "code_refs", "string_refs", "docstring_refs", "files", "flags", "defined_at", "decision"
    ]
    with args.output.open("w", newline = "") as f:
        writer = csv.DictWriter(f, fieldnames = columns, restval = "")
        writer.writeheader()
        writer.writerows(rows)

    by_kind = Counter(row["kind"] for row in rows)
    by_flag = Counter(flag for row in rows for flag in row.get("flags", "").split())
    unflagged = sum(1 for row in rows if not row.get("flags"))
    print(f"{len(files)} files, {len(rows)} names -> {args.output}")
    print("by kind:", ", ".join(f"{k} {n}" for k, n in by_kind.most_common()))
    print("by flag:", ", ".join(f"{k} {n}" for k, n in by_flag.most_common()), f"| no flag: {unflagged}")


if __name__ == "__main__":
    main()
