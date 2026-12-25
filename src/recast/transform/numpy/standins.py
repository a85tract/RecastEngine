"""Python stand-ins for the modules a candidate imports but never ports.

The emitter binds every ``use`` of a non-companion module to an import --
``import abortutils_numpy as _abortutils`` -- so that a USE'd name never
comes out bare. When such a module is a *stub* under the frontend, nothing
translates it and nothing would put ``abortutils_numpy`` on the path; the
bit-exact gate then fails on the import before it compares a number. This
module writes the files those imports name, into the candidate itself, so
the candidate stays what the gate assumes it is: self-contained.

What a stand-in carries:

* every initialized module-level entity of the Fortran module, resolved
  from the tree with ``recast.fortran.use.resolve`` and rendered by the same
  ``use_constants_module`` the candidate's own use-constants come from --
  so ``clm_varcon_numpy.tfrz`` is the same parsed expression as ``TFRZ``,
  in both spellings;
* a ``_Record`` for every module variable of derived type, for whoever
  drives the translation to fill;
* every other module variable at its declared shape -- **storage**
  (``recast.fortran.state``): a zero buffer, or the values a module-level
  DATA statement put there, with an EQUIVALENCE set one buffer viewed by
  each of its names. A module without subprograms is nothing but this, and
  a kernel that reads it reads what an init routine of another module
  wrote: the differential gate mirrors the reference's values into these
  buffers before it draws (``recast.oracle.mirror``);
* for a framework module, whatever the caller's ``framework`` table says a
  standalone run answers -- ``endrun`` raises, the kinds are NumPy dtypes.
  That table is the one piece of knowledge here, and it is the caller's;
* for an argument-less function of the module the unit calls
  (``framework_inputs``: ELM's ``get_step_size()``), a function that answers
  from ``_answers`` -- what the flat adapter set from the recording -- and
  raises, naming the rule, when nothing set it. The framework table wins
  where it defines the same name (#96).

A name the stand-in does not define raises an ``AttributeError`` that says
what a stub module can answer, rather than the bare one.

A name the tree initializes with something ``resolve`` cannot evaluate --
``selected_real_kind(12)``, a namelist default read at run time -- is
skipped, and the skip is recorded on the candidate. The stand-in is for the
import to succeed and for constants to agree; it is not a translation of
the framework, and it does not pretend to be one.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from recast.fortran.tree import MODULE_DEFINITION, module_sources

__all__ = ["STAND_IN_HEADER", "stand_ins"]

STAND_IN_HEADER = '"""Stand-in for Fortran module '
"""How every stand-in file begins: what tells one from a translation."""

STUB_IMPORT = re.compile(r"^\s*import (?P<module>\w+)_numpy as (?P<alias>_\w+)\s*$", re.MULTILINE)


def _derived_state(path: Path, kinds: dict[str, str]) -> list[str]:
    """Module variables of derived type, by the engine's own interface
    record -- a regex over the text trips on the ``contains`` a type-bound
    procedure section puts inside the type definition."""
    from recast.fortran import interface

    try:
        record = interface.extract(path, kind_assumptions=kinds)
    except Exception:  # an unparsable sibling is not this stand-in's failure
        return []
    return [
        str(entry["name"]).lower()
        for entry in record.get("module_state", ())
        if "TYPE(" in str(entry.get("dtype", "")).upper()
    ]


USE_LINE = re.compile(
    r"^\s*use\b\s*(?:,\s*(?:non_)?intrinsic\s*)?(?:::)?\s*(?P<module>\w+)",
    re.IGNORECASE | re.MULTILINE,
)


def _used_files(path: Path, root: Path, known: list[Path]) -> list[Path]:
    """The files of the modules ``path`` use-imports, transitively, that the
    search path ``known`` lacks. A module's PARAMETER may be initialized
    from a name another module exports (WW3's w3gdatmd:
    ``ICLOSE_TRPL = ICLO_TRPL``, ``USE W3GSRUMD``); that module is a
    translated one, not a stub or a constants module, so it was not on the
    resolver's path and the stand-in left the PARAMETER out. A file whose
    initializers do not parse is left off: it would only take the rest of
    the module's constants with it."""
    from recast.fortran.tree import module_sources, source_text
    from recast.fortran.use import harvest

    seen = {p.resolve() for p in known}
    out: list[Path] = []
    queue = [path]
    visited: set[str] = set()
    while queue:
        current = queue.pop(0)
        wanted = {
            m.group("module").lower() for m in USE_LINE.finditer(source_text(current))
        } - visited
        visited |= wanted
        for found in module_sources(root, frozenset(wanted)):
            if found.resolve() in seen:
                continue
            seen.add(found.resolve())
            try:
                harvest(found)
            except Exception:  # noqa: S112 -- an unparsable module is not this stand-in's failure
                continue
            out.append(found)
            queue.append(found)
    return out


def _module_file(module: str, root: Path) -> Path | None:
    for path in module_sources(root, frozenset({module})):
        if any(m.group(1).lower() == module for m in MODULE_DEFINITION.finditer(path.read_text())):
            return path
    return None


def _resolved_entities(
    path: Path, files: list[Path], kind_assumptions: dict[str, str] | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    from recast.fortran.expr import UnsupportedExpression, fold_check
    from recast.fortran.use import UnresolvedConstant, harvest, resolve

    resolved: list[dict[str, Any]] = []
    seen: set[str] = set()
    skipped: list[str] = []
    for name in harvest(path):
        try:
            records = resolve([name], files, kind_assumptions)
            # A constant the fold cannot store exactly is left out of the
            # stand-in and named in the report, not folded at another width.
            for entry in records:
                fold_check(entry["expr"], entry.get("kind_dtype"))
        except UnresolvedConstant:
            skipped.append(name)
            continue
        except UnsupportedExpression as error:
            skipped.append(f"{name} ({error})")
            continue
        except Exception as error:  # an initializer shape build() has no rule for
            skipped.append(f"{name} ({type(error).__name__})")
            continue
        for entry in records:
            if entry["name"] not in seen:
                seen.add(entry["name"])
                resolved.append(entry)
    return resolved, skipped


def stand_ins(
    emitted: str,
    root: Path,
    existing: set[str],
    *,
    modules: frozenset[str],
    framework: dict[str, str] | None = None,
    kind_assumptions: dict[str, str] | None = None,
    framework_inputs: list[dict[str, str]] | None = None,
) -> tuple[dict[Path, bytes], dict[str, Any]]:
    """Files for every ``import X_numpy`` in ``emitted`` that ``existing`` lacks.

    ``modules`` are the tree's stub and constants modules, whose files are
    the resolver's search path; ``framework`` maps a module name to the
    Python text a standalone run answers its calls with;
    ``framework_inputs`` are the unit record's -- the argument-less
    functions of stub modules it calls, ``{module, name, dtype}``. Returns
    ``(files, report)``; the report says per module what was resolved and
    what was skipped, for ``Candidate.notes``.
    """
    from recast.transform.numpy.constants import use_constants_module

    framework = framework or {}
    kinds = kind_assumptions or {}
    recorded: dict[str, list[dict[str, str]]] = {}
    for given in framework_inputs or []:
        recorded.setdefault(str(given["module"]).lower(), []).append(given)
    files: dict[Path, bytes] = {}
    report: dict[str, Any] = {}
    search = module_sources(root, modules)
    for match in STUB_IMPORT.finditer(emitted):
        module = match.group("module").lower()
        filename = f"{module}_numpy.py"
        if filename in existing or filename in {str(p) for p in files}:
            continue
        path = _module_file(module, root)
        pieces = [
            f"{STAND_IN_HEADER}{module}, written by RecastEngine.",
            "",
            "Not a translation: the module is a stub under the frontend. Its",
            "initialized entities are resolved from the source tree; framework",
            'calls are answered the way a standalone run answers them."""',
            "",
            "import numpy as np  # noqa: F401",
            "",
            "",
            "class _Record:",
            '    """A module variable of derived type: components are set by whoever',
            '    drives the translation (the flat adapters, a harness)."""',
            "",
            "    def __init__(self, **fields):",
            "        self.__dict__.update(fields)",
            "",
            "    def __getattr__(self, name):",
            "        raise AttributeError(",
            "            f'{name}: component not carried by the flat plan (left to the module)'",
            "        )",
            "",
        ]
        entry: dict[str, Any] = {"source": None, "resolved": [], "skipped": []}
        if path is not None:
            entry["source"] = path.name
            deps = [path, *[s for s in search if s != path]]
            # The modules it use-imports come first: the resolver's later
            # files win a name both declare, so they only fill what the
            # module and the stub/constants modules leave unresolved.
            # Nearer modules later, so a module's own USE beats one it reaches
            # through another.
            deps = [*reversed(_used_files(path, root, deps)), *deps]
            resolved, skipped = _resolved_entities(path, deps, kinds)
            entry["resolved"] = [e["name"] for e in resolved]
            entry["skipped"] = skipped
            if resolved:
                body = use_constants_module(resolved, module).splitlines()
                # The shared renderer's header (docstring, numpy import) is
                # already above; keep only the constant lines after it.
                start = body.index("import numpy as np") + 1
                pieces.extend(ln for ln in body[start:] if ln)
                pieces.append("")
                pieces.extend(f"{e['name']} = {e['name'].upper()}" for e in resolved)
                pieces.append("")
            state = _derived_state(path, kinds)
            if state:
                pieces.extend(f"{name} = _Record()" for name in state)
                pieces.append("")
                entry["state"] = state
            storage_lines, carried, not_carried = _storage(path, root, module, kinds)
            if storage_lines:
                pieces.extend(storage_lines)
                pieces.append("")
                entry["storage"] = carried
            entry["skipped"] = [*entry["skipped"], *not_carried]
        answered = [
            e
            for e in recorded.get(module, [])
            if not _framework_defines(framework.get(module, ""), str(e["name"]))
        ]
        if answered:
            pieces.extend(_recorded_functions(module, answered))
            entry["framework_inputs"] = [str(e["name"]) for e in answered]
        if module in framework:
            pieces.append(framework[module])
            entry["framework"] = True
        pieces.extend(_unknown_name_guard(module))
        files[Path(filename)] = ("\n".join(pieces) + "\n").encode()
        report[module] = entry
    return files, report


STORAGE_DTYPES = {
    "float64": "np.float64",
    "float32": "np.float32",
    "int32": "np.int32",
    "int64": "np.int64",
    "bool": "np.bool_",
}


def _storage(
    path: Path, root: Path, module: str, kinds: dict[str, str]
) -> tuple[list[str], list[str], list[str]]:
    """The module's variables at their declared shapes (``recast.fortran.state``).

    A module without subprograms is storage: a kernel that ``use``s it reads
    tables an init routine of another module filled. Every variable whose
    shape folds is a buffer here -- zero, or what a module-level DATA
    statement put in it -- and an EQUIVALENCE set is one buffer with each
    name a view at its offset, so a write through ``ka`` is read through
    ``absa`` as it is in Fortran. The differential gate mirrors the
    reference's values into these buffers before it draws. Returns
    ``(lines, carried names, skipped "name (reason)" entries)``.
    """
    from recast.fortran.state import module_storage

    try:
        storage = module_storage(path, root, module=module, kind_assumptions=kinds)
    except Exception as error:  # an unparsable sibling is not this stand-in's failure
        return [], [], [f"<storage> ({type(error).__name__}: {error})"[:200]]
    lines: list[str] = []
    if storage.variables:
        lines += [
            "# Module storage: every variable at its declared shape, zero (or its",
            "# DATA values) until the gate mirrors the reference's initialised",
            "# values into it; an EQUIVALENCE set is one buffer viewed by each name.",
        ]
    for buffer, length in sorted(storage.buffers.items()):
        dtype = next(v.dtype for v in storage.variables if v.buffer == buffer)
        lines.append(f"{buffer} = np.zeros(({length},), dtype={STORAGE_DTYPES[dtype]})")
    for var in storage.variables:
        name = var.name
        if var.dtype == "str":
            if var.shape:
                lines.append(f"{name} = np.full({var.shape!r}, '', dtype=object)")
            else:
                lines.append(f"{name} = ''")
            continue
        dtype = STORAGE_DTYPES[var.dtype]
        if var.buffer is not None:
            view = f"{var.buffer}[{var.offset}:{var.offset + var.size}]"
            lines.append(f"{name} = {view}.reshape({var.shape!r}, order='F')")
            if var.values is not None:
                lines.append(
                    f"{name}[...] = np.array({list(var.values)!r}, dtype={dtype})"
                    f".reshape({var.shape!r}, order='F')"
                )
            continue
        if not var.shape:
            value = var.values[0] if var.values else 0
            lines.append(f"{name} = {dtype}({value!r})")
        elif var.values is None:
            lines.append(f"{name} = np.zeros({var.shape!r}, dtype={dtype})")
        else:
            lines.append(
                f"{name} = np.array({list(var.values)!r}, dtype={dtype})"
                f".reshape({var.shape!r}, order='F')"
            )
    # An allocatable array has no storage until the run allocates it: held
    # unallocated (``None``, as a translated module holds its own), so a
    # recording of the run's allocation binds to it (RAMSES ``hydro_commons``'
    # ``uold``); a draw that reads it without one fails on the ``None``.
    held = sorted(name for name, dtype in storage.allocatables.items() if dtype in STORAGE_DTYPES)
    lines += [
        f"{name} = None  # allocatable, unallocated until a recording binds it" for name in held
    ]
    carried = [v.name for v in storage.variables] + held
    skipped = [
        f"{name} (storage: {why})"
        for name, why in sorted(storage.skipped.items())
        if name not in held
    ]
    return lines, carried, skipped


def _framework_defines(text: str, name: str) -> bool:
    """Whether the framework table's text for a module binds ``name``."""
    pattern = rf"^\s*(?:def\s+{re.escape(name)}\s*\(|{re.escape(name)}\s*=)"
    return re.search(pattern, text, re.M) is not None


def _recorded_functions(module: str, entries: list[dict[str, str]]) -> list[str]:
    """The argument-less functions of a stub module, answering from what the
    flat adapter set (``_answers``) and refusing by name otherwise."""
    lines = [
        "# Recorded inputs: the value the run held for each argument-less function",
        "# of this module the unit calls, set by the flat adapter before the body",
        "# runs (the plan's ``<module>__<function>``; RecastEngine #96).",
        "_answers = {}",
        "",
        "",
    ]
    for entry in entries:
        name = str(entry["name"])
        flat = f"{module}__{name}"
        lines += [
            f"def {name}():",
            f"    if {name!r} in _answers:",
            f"        return _answers[{name!r}]",
            "    raise RuntimeError(",
            f'        "{module}.{name}: argument-less framework function; no framework answer "',
            f'        "and no recorded input -- the flat plan carries it as {flat}, and the "',
            f'        "adapter sets {module}_numpy._answers[{name!r}] from the recording"',
            "    )",
            "",
            "",
        ]
    return lines


def _unknown_name_guard(module: str) -> list[str]:
    """A module-level ``__getattr__`` (PEP 562): a call into a name the
    stand-in does not carry says what it is, instead of a bare AttributeError
    at the first trace."""
    return [
        "def __getattr__(name):",
        "    raise AttributeError(",
        f"        f'{module}.{{name}}: not carried by this stand-in -- a stub module answers '",
        "        'only its resolved constants, its storage at declared shape, the framework '",
        "        'table, and the recorded argument-less functions of the plan (RecastEngine #96)'",
        "    )",
    ]
