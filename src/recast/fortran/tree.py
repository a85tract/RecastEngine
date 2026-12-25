"""Questions a stage asks of the source *tree* rather than of one unit.

The frontend analyses one file at a time. Some facts a later stage needs
are spread over the tree: which file defines module ``X``; what integer a
parameter another module declares evaluates to; which names a unit
use-imports from a given set of modules. This module answers those, over
the tree the operator pointed the run at, and nothing else -- no domain
table lives here. Which modules count as *constants modules* is the
caller's to say; a domain extension says it from its conventions.
"""

from __future__ import annotations

import functools
import math
import re
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "MODULE_DEFINITION",
    "SUFFIXES",
    "integer_parameters",
    "module_sources",
    "modules_defined",
    "named_extents",
    "parameter_names",
    "revision",
    "source_text",
    "use_imports",
]

SUFFIXES = frozenset({".f90", ".f95", ".f03", ".f08", ".f"})
MODULE_DEFINITION = re.compile(r"^\s*module\s+(?!procedure\b)(\w+)", re.IGNORECASE | re.MULTILINE)
USE = re.compile(
    r"USE\b\s*(?:,\s*\w+\s*)?(?:::)?\s*(?P<module>\w+)(?:\s*,\s*ONLY\s*:\s*(?P<only>.*))?$",
    re.IGNORECASE | re.DOTALL,
)


def sources(root: Path) -> list[Path]:
    """Every Fortran file under ``root``, in a fixed order."""
    return [p for p in sorted(root.rglob("*")) if p.suffix.lower() in SUFFIXES and p.is_file()]


_TEXTS: dict[Path, tuple[tuple[int, int], str, frozenset[str]]] = {}


def _revision_of(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


def _text_entry(path: Path) -> tuple[tuple[int, int], str, frozenset[str]]:
    """``(revision, text, modules defined)`` for one file, read once per
    revision. The planner asks which file defines a module a few hundred
    times per unit, and each asking used to read and scan the whole tree;
    the answer changes only when a file does, which its size and mtime say."""
    stamp = _revision_of(path)
    cached = _TEXTS.get(path)
    if cached is None or cached[0] != stamp:
        text = path.read_text(errors="replace")
        defined = frozenset(m.group(1).lower() for m in MODULE_DEFINITION.finditer(text))
        cached = _TEXTS[path] = (stamp, text, defined)
    return cached


def source_text(path: Path) -> str:
    """The file's text, decoded with replacement, cached per revision."""
    return _text_entry(path)[1]


def modules_defined(path: Path) -> frozenset[str]:
    """The lower-case names of the modules ``path`` defines, cached per revision."""
    return _text_entry(path)[2]


def revision(root: Path) -> tuple[tuple[str, int, int], ...]:
    """Every Fortran file under ``root`` with its size and mtime, in a fixed
    order: what a cache of tree-level answers keys on. A file added, removed
    or edited under the root changes it; nothing else does."""
    entries: list[tuple[str, int, int]] = []
    for path in sources(root):
        try:
            stamp = _revision_of(path)
        except OSError:
            continue
        entries.append((str(path.relative_to(root)), *stamp))
    return tuple(entries)


def module_sources(root: Path, modules: frozenset[str]) -> list[Path]:
    """The files under ``root`` that define one of ``modules`` (lower-case names)."""
    found: list[Path] = []
    for path in sources(root):
        try:
            defined = modules_defined(path)
        except OSError:
            continue
        if defined & modules:
            found.append(path)
    return found


def use_imports(
    record: dict[str, Any], modules: frozenset[str], skip: frozenset[str] = frozenset()
) -> list[str]:
    """Remote names this unit use-imports, with an ONLY list, from ``modules``.

    Module scope and every subprogram scope alike. A bare ``use`` of one of
    the modules names nothing and imports everything; that is not resolved
    here (there is no list to resolve) and the rules refuse the references,
    which is the right answer for a request nobody spelled out. ``skip``
    names to leave out -- kind parameters, typically, which are assumptions
    rather than constants.
    """
    statements: list[str] = list(record.get("use_statements") or [])
    for sub in record.get("subprograms", ()):
        statements.extend(sub.get("use_statements") or [])
    names: list[str] = []
    for statement in statements:
        match = USE.match(statement.strip())
        if not match or match.group("module").lower() not in modules or not match.group("only"):
            continue
        for item in match.group("only").split(","):
            remote = item.split("=>", 1)[-1].strip().lower()
            if remote and remote not in skip and remote not in names:
                names.append(remote)
    return names


def named_extents(subprograms: list[dict[str, Any]]) -> list[str]:
    """Names that spell a declared extent of a dummy array and are not
    themselves dummies -- ``a1(nlev)`` -- so a parameter the file
    use-imports. The oracle's wrapper and the gate's sampler both need its
    value."""
    names: list[str] = []
    for sub in subprograms:
        dummies = {a["name"].lower() for a in sub["args"]}
        for argument in sub["args"]:
            for dim in argument.get("dims") or ():
                for bound in (dim.get("lb"), dim.get("ub")):
                    for token in re.findall(r"[A-Za-z_]\w*", str(bound or "")):
                        lowered = token.lower()
                        if lowered not in dummies and lowered not in names:
                            names.append(lowered)
    return names


_PARAMETERS: dict[Path, set[str]] = {}


def parameter_names(files: list[Path], kind_assumptions: dict[str, str] | None = None) -> set[str]:
    """The names declared ``parameter`` in these modules, by the engine's
    own interface record; cached per file."""
    from recast.fortran import interface

    names: set[str] = set()
    for path in files:
        if path not in _PARAMETERS:
            try:
                record = interface.extract(path, kind_assumptions=kind_assumptions or {})
                _PARAMETERS[path] = {
                    str(p["name"]).lower() for p in record.get("module_parameters", ())
                }
            except Exception:  # an unparsable file declares nothing we can read
                _PARAMETERS[path] = set()
        names |= _PARAMETERS[path]
    return names


_PARAMETER_DTYPES: dict[tuple[Path, tuple[tuple[str, str], ...]], dict[str, str]] = {}


def parameter_dtypes(
    files: list[Path], kind_assumptions: dict[str, str] | None = None
) -> dict[str, str]:
    """Name -> dtype for every ``parameter`` these modules declare, by the
    engine's own interface record under ``kind_assumptions``; cached per
    file and assumption table. A later file's answer does not overwrite an
    earlier one's -- two modules declaring one name is the tree's problem,
    and the first is what ``parameter_names``' set would also have held."""
    from recast.fortran import interface

    kinds = tuple(sorted((k.lower(), v) for k, v in (kind_assumptions or {}).items()))
    dtypes: dict[str, str] = {}
    for path in files:
        key = (path, kinds)
        if key not in _PARAMETER_DTYPES:
            try:
                record = interface.extract(path, kind_assumptions=dict(kinds))
                _PARAMETER_DTYPES[key] = {
                    str(p["name"]).lower(): str(p["dtype"])
                    for p in record.get("module_parameters", ())
                    if p.get("dtype")
                }
            except Exception:  # an unparsable file declares nothing we can read
                _PARAMETER_DTYPES[key] = {}
        for name, dtype in _PARAMETER_DTYPES[key].items():
            dtypes.setdefault(name, dtype)
    return dtypes


def integer_parameters(
    names: list[str],
    root: Path,
    modules: frozenset[str],
    extra: tuple[Path, ...] = (),
    kind_assumptions: dict[str, str] | None = None,
) -> dict[str, int]:
    """``{name: value}`` for the names that resolve to an integer constant
    in the tree's ``modules`` -- or in ``extra`` files, for a module that
    sizes its own type with its own parameter; the rest are left out, and
    the stage that needed them says so.

    Parameters only: a module *variable*'s initializer (``nlev = -1``) is
    not its value in the run, and an extent folded from it is wrong.
    """
    from recast.fortran.expr import render
    from recast.fortran.use import UnresolvedConstant, resolve

    files = [*extra, *module_sources(root, modules)]
    values: dict[str, int] = {}
    if not names or not files:
        return values
    parameters = parameter_names(files, kind_assumptions)
    for name in names:
        if name not in parameters:
            continue
        value = _evaluate(
            name,
            files,
            functools.partial(resolve, kind_assumptions=kind_assumptions),
            render,
            UnresolvedConstant,
        )
        if isinstance(value, int) and not isinstance(value, bool):
            values[name] = value
    return values


def _single(value: Any) -> float:
    """``value`` rounded to IEEE single, as a Python float: what a compiler
    stores into a default-real constant, without NumPy."""
    import struct

    return float(struct.unpack("f", struct.pack("f", float(value)))[0])


def _evaluate(
    name: str, files: list[Path], resolve: Any, render: Any, unresolved: type[BaseException]
) -> Any:
    """The value of one named constant, or ``None`` where the tree does not
    initialize it with something a parameter can be folded from."""
    # Lazy, like ``render`` above: ``expr`` parses, and this module is imported
    # by paths that must stay importable without the ``fortran`` extra.
    from recast.fortran.expr import (
        PYTHON_POWER,
        PYTHON_QUOTIENT,
        fold_check,
        int_div,
        int_pow,
        python_call,
        typed,
        with_integer_division,
    )

    try:
        records = resolve([name], files)
    except unresolved:
        return None
    env: dict[str, Any] = {}
    kinds: dict[str, str | None] = {}
    try:
        for entry in records:
            # Integer arithmetic where Fortran's ``/`` truncates; a single
            # rounded to single before it is widened, as the compiler stores
            # it (``_f32`` below); a fold that would be another number is
            # refused by ``fold_check`` and the value is left unknown.
            storage = fold_check(entry["expr"], entry.get("kind_dtype"))
            text = render(
                with_integer_division(entry["expr"], env=kinds),
                real=lambda t: f"float('{t}')",
                real32=lambda t: f"_f32('{t}')",
                integer=lambda t: t,
                name=lambda t: t.upper(),
                call=lambda f, a, k: python_call(f, a, real64="float", result_kind=k),
                dtype=lambda k: k,
                quotient=lambda a, b: f"{PYTHON_QUOTIENT}({a}, {b})",
                power=lambda a, b: f"{PYTHON_POWER}({a}, {b})",
            )
            if storage == "single":
                text = f"_f32({text})"
            if entry.get("dtype") == "int" and typed(entry["expr"], kinds) == "real":
                text = f"int({text})"  # an integer parameter over a real truncates
            scope = {"__builtins__": {}, "max": max, "min": min, "abs": abs, "int": int}
            scope.update({"float": float, "math": math, "sys": sys, "_f32": _single})
            scope[PYTHON_QUOTIENT] = int_div
            scope[PYTHON_POWER] = int_pow
            env[entry["name"].upper()] = eval(text, scope, dict(env))  # noqa: S307
            kinds[entry["name"]] = entry.get("dtype") or typed(entry["expr"], kinds)
    except Exception:  # an initializer shape the renderer has no rule for
        return None
    return env.get(name.upper())
