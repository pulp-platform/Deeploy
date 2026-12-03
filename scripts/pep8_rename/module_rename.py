# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Rename Deeploy's modules and packages to PEP 8 (restructuring Phase 0, step 0.5a).

The new names follow from the rules below (step 0.4 word rules, ``PACKAGE_NAMES``, ``KEPT``, ``OVERRIDES``),
so the map is derived from the checkout itself. Two commands, run from any directory on a clean checkout:

``map``
    Write the map as CSV for review: one row per module and package of ``Deeploy/`` and
    ``DeeployTest/testUtils/`` with its new path, the files that import it and flags (stdlib name, override, ...).
``apply``
    Rename IN PLACE, then review the result with ``git diff --staged``. Also the way to migrate a branch that
    still has the old names, before rebasing it onto the rename:

    * Python: absolute and relative imports, ``from pkg import module`` together with every use of that
      module's local name (``AddTemplate.referenceTemplate`` -> ``add_template.referenceTemplate``), and
      dotted or slashed module paths in comments, docstrings and strings;
    * other text files (docs, Tutorials, READMEs, .gitignore, ...): dotted or slashed module paths;
    * ``git mv`` of every file, ``pyproject.toml`` package discovery, and ``Deeploy.py``: a deprecated alias
      that keeps ``import Deeploy.X.Y`` working for one release.

    A path is renamed only as far as its components are in the map, so ``Deeploy.git``, URLs such as
    ``.../Deeploy/issues`` and ``DeeployTest/`` are left alone. ``CHANGELOG.md`` is history and is not touched.

Usage::

    python scripts/pep8_rename/module_rename.py --repo <checkout> map --out module_map.csv
    python scripts/pep8_rename/module_rename.py --repo <checkout> apply

Format afterwards with the pre-commit versions of isort and yapf.
"""

import argparse
import ast
import csv
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import libcst as cst
import libcst.helpers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import to_snake_case  # noqa: E402  same word rules as step 0.4

SCOPE = ("Deeploy/", "DeeployTest/testUtils/")
ROOTS = {"Deeploy": "Deeploy", "testUtils": "DeeployTest/testUtils"}  # first dotted component -> path
SKIPPED = ("scripts/pep8_rename/", "CHANGELOG.md", "DeeployTest/Tests/")

# Decided 2026-12-03: short final names for the extension packages; testRunner stays (to be removed soon).
PACKAGE_NAMES = {
    "CommonExtensions": "common",
    "EngineExtension": "engines",
    "FutureExtension": "futures",
    "MemoryLevelExtension": "memory_hierarchy",
    "TilingExtension": "tiling",
}
KEPT = {"testRunner"}
# Spellings the step 0.4 word rules get wrong for module names, applied to the snake_case result.
OVERRIDES = {"col2_im": "col2im", "mliraie": "mlir_aie", "pulpl3": "pulp_l3", "mix_in": "mixin"}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd = repo, text = True)


def tracked(repo: Path, *patterns: str) -> list[str]:
    return git(repo, "ls-files", "--", *patterns).split()


def dotted(path: str) -> str:
    """``Deeploy/Targets/Generic/Parsers.py`` -> ``Deeploy.Targets.Generic.Parsers``."""
    path = path.removesuffix(".py").removesuffix("/__init__")
    return path.removeprefix("DeeployTest/").replace("/", ".")


# -- map ---------------------------------------------------------------------------------------------------------


def new_component(name: str) -> tuple[str, bool]:
    """New name of one path component and whether it differs from the word rules."""
    if name == "Deeploy":
        return "deeploy", False
    if name in PACKAGE_NAMES:
        return PACKAGE_NAMES[name], True
    if name in KEPT:
        return name, True
    rule = to_snake_case(name)
    fixed = rule
    for bad, good in OVERRIDES.items():
        fixed = fixed.replace(bad, good)
    return fixed, fixed != rule


def build_map(repo: Path) -> list[dict[str, str]]:
    files = tracked(repo, "*.py")
    nodes = {}
    for f in (f for f in files if f.startswith(SCOPE)):
        parts = f.split("/")
        for i, part in enumerate(parts):
            old = "/".join(parts[:i + 1])
            if old in nodes or old == "DeeployTest" or part == "__init__.py":
                continue
            new_parts = ["DeeployTest"] if parts[0] == "DeeployTest" else []
            for p in parts[len(new_parts):i + 1]:
                new_parts.append(new_component(p.removesuffix(".py"))[0] + (".py" if p.endswith(".py") else ""))
            override = new_component(part.removesuffix(".py"))[1]
            nodes[old] = dict(kind = "module" if part.endswith(".py") else "package",
                              old = old,
                              new = "/".join(new_parts),
                              override = override)

    importers = defaultdict(set)  # dotted module -> files importing it
    for f in files:
        try:
            tree = ast.parse((repo / f).read_text(), f)
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    importers[alias.name].add(f)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                importers[node.module].add(f)
                for alias in node.names:
                    importers[f"{node.module}.{alias.name}"].add(f)

    targets = defaultdict(list)
    for n in nodes.values():
        targets[n["new"].lower()].append(n["old"])
    rows = []
    for n in sorted(nodes.values(), key = lambda n: n["old"].lower()):
        name = dotted(n["old"])
        users = {u for k, v in importers.items() if k == name or k.startswith(name + ".") for u in v}
        flags = []
        if len(targets[n["new"].lower()]) > 1:
            flags.append("collision")
        if Path(n["new"]).name.removesuffix(".py") in sys.stdlib_module_names:
            flags.append("stdlib_name")
        if n["override"]:
            flags.append("override")
        if n["kind"] == "package" and not (repo / n["old"] / "__init__.py").exists():
            flags.append("no_init")
        rows.append(
            dict(kind = n["kind"],
                 old = n["old"],
                 new = n["new"],
                 old_import = name,
                 new_import = dotted(n["new"]),
                 importers = len(users - {n["old"]}),
                 flags = " ".join(flags)))
    return rows


# -- apply -------------------------------------------------------------------------------------------------------


class Renames:
    """Old -> new for paths (``Deeploy/Targets/Generic``) and dotted modules (``Deeploy.Targets.Generic``)."""

    def __init__(self, rows: list[dict[str, str]]):
        self.paths = {r["old"]: r["new"] for r in rows}
        self.modules = {r["old_import"]: r["new_import"] for r in rows}

    def component(self, parent_path: str, name: str) -> str | None:
        """New name of ``name`` inside the old package ``parent_path``, or None if it is not a module there."""
        for old in (f"{parent_path}/{name}", f"{parent_path}/{name}.py"):
            if old in self.paths:
                return Path(self.paths[old]).name.removesuffix(".py")
        return None

    def dotted(self, name: str) -> str:
        """Rename the module part of a dotted name, keeping what follows (``...Parsers.AddParser``)."""
        parts = name.split(".")
        if parts[0] not in ROOTS:
            return name
        path, out = ROOTS[parts[0]], [Path(self.paths.get(ROOTS[parts[0]], parts[0])).name]
        for i, part in enumerate(parts[1:], 1):
            new = self.component(path, part)
            if new is None:
                return ".".join(out + parts[i:])
            path, out = f"{path}/{part}", out + [new]
        return ".".join(out)


_PATH = re.compile(r"\b(Deeploy|testUtils)((?:[./][A-Za-z_][A-Za-z0-9_]*)+)")
_BARE_IMPORT = re.compile(r"\bimport Deeploy\b(?![./\w])")


def rename_text(text: str, renames: Renames) -> str:
    """Rename dotted (``Deeploy.Targets``) and slashed (``Deeploy/Targets/X.py``) module paths in any text."""

    def one(match: re.Match) -> str:
        root, rest = match.group(1), match.group(2)
        pieces = re.findall(r"([./])([A-Za-z_][A-Za-z0-9_]*)", rest)
        path, out, renamed = ROOTS[root], [], False
        for i, (sep, part) in enumerate(pieces):
            new = renames.component(path, part)
            if new is None:
                out += [s + p for s, p in pieces[i:]]
                break
            renamed = True
            path = f"{path}/{part}"
            out.append(sep + new)
        if not renamed:
            return match.group(0)
        return Path(renames.paths[ROOTS[root]]).name + "".join(out)

    return _BARE_IMPORT.sub("import deeploy", _PATH.sub(one, text))


def reexported(repo: Path, package: str, name: str) -> bool:
    """True if ``from package import name`` gets a symbol the package's ``__init__`` re-exports, not the module."""
    init = repo / package.replace(".", "/").replace("testUtils", "DeeployTest/testUtils", 1) / "__init__.py"
    if not init.exists():
        return False
    for node in ast.parse(init.read_text()).body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if any(alias.name == name or alias.asname == name for alias in node.names if alias.name != "*"):
            return True
        if any(alias.name == "*" for alias in node.names) and node.module:
            source = node.module if node.level == 0 else f"{package}.{node.module}"
            module = init.parent / f"{source.removeprefix(package + '.').replace('.', '/')}.py"
            if module.exists() and name in top_level_names(module):
                return True
    return False


def top_level_names(module: Path) -> set[str]:
    names = set()
    for node in ast.parse(module.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def module_expr(name: str) -> cst.Attribute | cst.Name:
    parts = name.split(".")
    expr: cst.Attribute | cst.Name = cst.Name(parts[0])
    for part in parts[1:]:
        expr = cst.Attribute(value = expr, attr = cst.Name(part))
    return expr


class ImportRenamer(cst.CSTTransformer):
    """Rename module paths in imports and the local names bound by ``from package import module``."""

    def __init__(self, repo: Path, renames: Renames, package: str):
        self.repo, self.renames, self.package = repo, renames, package
        self.local: dict[str, str] = {}  # local name of an imported module -> new name
        self.skip: set[int] = set()  # ids of Name nodes that are attributes or keywords

    def absolute(self, node: cst.ImportFrom) -> str | None:
        module = cst.helpers.get_full_name_for_node(node.module) if node.module else ""
        if not node.relative:
            return module
        base = self.package.split(".")[:len(self.package.split(".")) - (len(node.relative) - 1)]
        return ".".join(base + ([module] if module else []))

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        source = self.absolute(node)
        if source is None or source.split(".")[0] not in ROOTS or isinstance(node.names, cst.ImportStar):
            return
        for alias in node.names:
            name = alias.name.value
            full = f"{source}.{name}"
            if full in self.renames.modules and not reexported(self.repo, source, name) and alias.asname is None:
                new = self.renames.modules[full].rsplit(".", 1)[1]
                if new != name:
                    self.local[name] = new

    def visit_Attribute(self, node: cst.Attribute) -> None:
        self.skip.add(id(node.attr))

    def visit_Arg(self, node: cst.Arg) -> None:
        if node.keyword is not None:
            self.skip.add(id(node.keyword))

    def leave_ImportFrom(self, original: cst.ImportFrom, updated: cst.ImportFrom) -> cst.ImportFrom:
        source = self.absolute(original)
        if source is None or source.split(".")[0] not in ROOTS:
            return updated
        new_source = self.renames.dotted(source)
        if new_source != source and original.module is not None:
            # relative imports keep their dots: only the components after them are renamed
            kept = len(cst.helpers.get_full_name_for_node(original.module).split("."))
            updated = updated.with_changes(module = module_expr(".".join(new_source.split(".")[-kept:])))
        if isinstance(updated.names, cst.ImportStar):
            return updated
        names = []
        for alias in updated.names:
            name = alias.name.value
            full = f"{source}.{name}"
            if full in self.renames.modules and not reexported(self.repo, source, name):
                alias = alias.with_changes(name = cst.Name(self.renames.modules[full].rsplit(".", 1)[1]))
            names.append(alias)
        return updated.with_changes(names = names)

    def leave_Import(self, original: cst.Import, updated: cst.Import) -> cst.Import:
        names = []
        for alias in updated.names:
            name = cst.helpers.get_full_name_for_node(alias.name)
            new = self.renames.dotted(name)
            names.append(alias.with_changes(name = module_expr(new)) if new != name else alias)
        return updated.with_changes(names = names)

    def leave_Name(self, original: cst.Name, updated: cst.Name) -> cst.Name:
        if id(original) in self.skip or original.value not in self.local:
            return updated
        return updated.with_changes(value = self.local[original.value])


def rename_python(repo: Path, path: str, renames: Renames) -> str:
    source = (repo / path).read_text()
    package = dotted(path).rsplit(".", 1)[0] if not path.endswith("__init__.py") else dotted(path)
    tree = cst.parse_module(source)
    renamer = ImportRenamer(repo, renames, package)
    tree.visit(renamer)  # collect the local module names first: uses can come before the import in nested code
    clash = {new for new in renamer.local.values() if re.search(rf"\b{new}\b", source)}
    if clash:
        raise SystemExit(f"{path}: new local name(s) already used: {sorted(clash)}")
    renamer.skip.clear()
    return rename_text(tree.visit(renamer).code, renames)


def shim(rows: list[dict[str, str]]) -> str:
    # Every component is renamed by its own name, wherever it sits, so a table of names is enough.
    parts = {}
    for r in rows:
        if r["old_import"].startswith("Deeploy."):
            old, new = r["old_import"].rsplit(".", 1)[1], r["new_import"].rsplit(".", 1)[1]
            assert parts.setdefault(old, new) == new, f"{old} has two new names"
    names = "\n".join(
        f'    "{old}": "{new}",' for old, new in sorted(parts.items(), key = lambda p: p[0].lower()) if old != new)
    return f'''# SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Deprecated: the package ``Deeploy`` is now ``deeploy`` and its modules are snake_case.

``import Deeploy.X.Y`` keeps working for one release, returns the same module objects as the new path and
warns once per old module with the name to use instead.
Generated by ``scripts/pep8_rename/module_rename.py``; delete it when the deprecation period ends.
"""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

# Old module or package name -> new name, wherever it sits in the path.
_RENAMED = {{
{names}
}}


def _warn(old: str, new: str) -> None:
    # Attribute the warning to the importing code: count the frames of this file up to it (the import
    # machinery's frames are not counted by warnings.warn).
    level, frame = 1, sys._getframe(1)
    while frame is not None:
        if not frame.f_code.co_filename.startswith("<frozen importlib"):
            level += 1
            if frame.f_code.co_filename != __file__:
                break
        frame = frame.f_back
    warnings.warn(f"'{{old}}' is deprecated, import '{{new}}' instead (the old name goes in the next release)",
                  DeprecationWarning,
                  stacklevel = level)


class _AliasLoader(importlib.abc.Loader):

    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module):
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path, target = None):
        # "deeploy." too: `from Deeploy.X import OldModule` looks OldModule up under the package's new name
        if not fullname.startswith(("Deeploy.", "deeploy.")):
            return None
        new = ".".join(["deeploy"] + [_RENAMED.get(part, part) for part in fullname.split(".")[1:]])
        spec = None if new == fullname else importlib.util.find_spec(new)
        if spec is None:
            return None
        if spec.submodule_search_locations is None:  # modules only: one warning per import, not per parent
            _warn(fullname, new)
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new))


_warn("Deeploy", "deeploy")
sys.meta_path.insert(0, _AliasFinder())
sys.modules[__name__] = importlib.import_module("deeploy")
'''


def apply(repo: Path, rows: list[dict[str, str]]) -> None:
    renames = Renames(rows)
    python = [f for f in tracked(repo, "*.py") if not f.startswith(SKIPPED)]
    # all files first, then write: re-exports are read from the original __init__ files
    rewritten = {f: rename_python(repo, f, renames) for f in python}
    for f, new in rewritten.items():
        if new != (repo / f).read_text():
            (repo / f).write_text(new)
    mentions = git(repo, "grep", "-lIE", r"\b(Deeploy|testUtils)[./]|import Deeploy\b", "--", ".").split()
    for f in (f for f in mentions if not f.endswith(".py") and not f.startswith(SKIPPED)):
        text = (repo / f).read_text()
        new = rename_text(text, renames)
        if new != text:
            (repo / f).write_text(new)

    pyproject = repo / "pyproject.toml"
    old = '[tool.setuptools.packages.find]\ninclude = ["Deeploy*"]'
    assert old in pyproject.read_text(), "pyproject.toml: package discovery changed, update this script"
    pyproject.write_text(pyproject.read_text().replace(
        old, '[tool.setuptools]\npy-modules = ["Deeploy"]  # deprecated alias, see Deeploy.py\n\n'
        '[tool.setuptools.packages.find]\ninclude = ["deeploy*"]'))
    git(repo, "add", "--update")  # stage the edits before moving, so `git mv` carries them

    for f in tracked(repo, *SCOPE):
        parts = f.split("/")
        new = "/".join(Path(renames.paths.get("/".join(parts[:i + 1]), parts[i])).name for i in range(len(parts)))
        if new != f:
            (repo / new).parent.mkdir(parents = True, exist_ok = True)
            git(repo, "mv", f, new)
    for old_root in ("Deeploy", "DeeployTest/testUtils"):  # empty folders only; untracked files are kept
        for folder in sorted((repo / old_root).rglob("*"), key = lambda p: -len(p.parts)) + [repo / old_root]:
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()

    (repo / "Deeploy.py").write_text(shim(rows))
    git(repo, "add", "Deeploy.py")


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--repo", type = Path, required = True, help = "checkout to read (map) or rewrite (apply)")
    parser.add_argument("--out", type = Path, help = "map: CSV file to write (default: standard output)")
    parser.add_argument("command", choices = ["map", "apply"])
    args = parser.parse_args()
    repo = args.repo.resolve()
    rows = build_map(repo)
    if args.command == "apply":
        apply(repo, rows)
        return
    with open(args.out, "w", newline = "") if args.out else sys.stdout as fh:
        writer = csv.DictWriter(fh, fieldnames = list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
