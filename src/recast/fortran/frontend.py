"""The reference Frontend: Fortran source in, Units and Facts out.

This is the module the ``recast.frontends`` entry point names, and the only one
in the package that the engine calls directly. Everything under it -- parsing,
interfaces, constants, chunking, effects -- is analysis migrated from the
source pipeline; this file is the part that binds it to the
``Frontend`` contract and decides nothing else.

Two properties are worth stating because they are easy to break later.

*It imports no parser at import time.* fparser2 arrives with the
``recast-engine[fortran]`` extra. Registering the plugin must not require it,
so an installation without the extra still gets a working ``recast doctor`` and
a plugin list that mentions ``fortran``; the missing dependency surfaces on the
first ``discover`` or ``analyze`` call, named, with the install line.

*It reports, it does not repair.* A file that will not parse becomes a Unit
carrying the parse error, not a silently absent one -- a discovery pass that
quietly drops the eleven files it choked on is how a translation campaign
reports 96% coverage of a source tree it never read.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from recast import OUTPUT_DIRNAME, WORKSPACE_DIRNAME
from recast.errors import ConfigError, RecastError
from recast.model import Facts, Unit
from recast.plugins.frontend import Frontend

UID_PREFIX = "fortran"

SUFFIXES = frozenset({".f90", ".f95", ".f03", ".f08", ".f", ".for", ".ftn"})
"""Matched case-insensitively, so ``.F90`` (a common convention) is included.

Fixed-form suffixes are here because fparser's reader picks free or fixed form
from the extension itself. A ``.F90`` that still needs cpp run over it is the
``preprocess`` hook's problem, not this list's.
"""

INTRINSIC_MODULES = frozenset(
    {
        "iso_fortran_env",
        "iso_c_binding",
        "ieee_arithmetic",
        "ieee_exceptions",
        "ieee_features",
        "omp_lib",
        "omp_lib_kinds",
        "openacc",
    }
)
"""Modules the standard (or a compiler) provides, so no file in a tree defines them.

A dependency resolver that did not know these would go looking for a
``iso_fortran_env`` to translate, and the pipeline this came from does exactly
that -- it is one of the defects its author catalogued.
"""

MODULE_DEFINITION = re.compile(
    r"^\s*module\s+(?!(?:procedure|function|subroutine|pure|elemental|impure"
    r"|recursive|non_recursive)\b)(\w+)",
    re.IGNORECASE | re.MULTILINE,
)
"""A module statement. ``module function f(...)`` inside an interface block
is a separate-module procedure's interface, not a module named ``function``."""

SUBMODULE_DEFINITION = re.compile(
    r"^\s*submodule\s*\(\s*(\w+)(?:\s*:\s*\w+)?\s*\)\s*(\w+)", re.IGNORECASE | re.MULTILINE
)
"""``submodule (parent[:ancestor]) name`` defines ``name`` and depends on
``parent`` (#29)."""
"""``module X``, but not ``module procedure X``."""

PROGRAM_DEFINITION = re.compile(r"^\s*program\s+\w+", re.IGNORECASE | re.MULTILINE)
"""A main program statement: the third kind of program unit a file names."""

EXTERNAL_DEFINITION = re.compile(
    r"^[ \t]*(?:[a-z][\w\s(),*=:]*?\s)?(?:subroutine|function)\s+([a-z_]\w*)",
    re.IGNORECASE | re.MULTILINE,
)
"""A subprogram statement of a file of bare externals, its prefix allowed
(``recursive subroutine``, ``real(kind=8) function``). Loose on purpose,
like the oracle's text scan: it names candidates, and the file's own
record decides whether the name is a top-level procedure of it."""

INTERFACE_BLOCK = re.compile(
    r"^[ \t]*interface\b.*?^[ \t]*end[ \t]*interface\b", re.IGNORECASE | re.MULTILINE | re.DOTALL
)
"""An interface block declares; a name inside one is not defined here."""

USE_STATEMENT = re.compile(
    r"USE\b\s*(?:,\s*\w+\s*)?(?:::)?\s*(?P<module>\w+)"
    r"(?:\s*,\s*ONLY\s*:\s*(?P<only>.*))?$",
    re.IGNORECASE | re.DOTALL,
)
"""Both spellings, including ``USE, INTRINSIC :: iso_fortran_env``."""

FRAMEWORK_INPUT_DTYPES = frozenset({"float64", "float32", "int32", "bool", "str"})
"""The result kinds an argument-less function of a stub module is recorded
in: the scalars a flat signature declares (#96)."""

ONLY_ITEM = re.compile(r"^\s*(?:[\w.]+\s*=>\s*)?(\w+)\s*$")
"""One entry of an ``ONLY`` list, reduced to the name the *used* module knows
it by -- the right-hand side of a rename. Entries that are not a plain
identifier (``operator(+)``, ``assignment(=)``) do not match, and are not
names a module can be asked whether it declares."""


def only_names(clause: str | None) -> set[str]:
    """The remote names an ``ONLY`` clause asks a module for."""
    if not clause:
        return set()
    return {
        match.group(1).lower() for item in clause.split(",") if (match := ONLY_ITEM.match(item))
    }


def declared_names(record: dict[str, Any]) -> set[str]:
    """Every name a module's own interface record declares.

    Not the same as everything the module makes visible: a module that
    ``use``s another re-exports its public entities without declaring one of
    them. That gap is the point -- it is how a re-export module is told apart
    from one that answers for itself.
    """
    names = {s["name"] for s in record.get("subprograms", ())}
    names |= set(record.get("generics", {}))
    names |= set(record.get("types", {}))
    names |= set(record.get("kind_map", {}))
    for group in ("module_parameters", "module_state"):
        names |= {entry["name"] for entry in record.get(group, ())}
    return {n.lower() for n in names}


SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "build",
        "dist",
        OUTPUT_DIRNAME,
        WORKSPACE_DIRNAME,
    }
)
"""Directories that are not somebody's source.

The last two are in the list for a reason the others are not: they are the
engine's *own* output. An oracle build leaves generated wrappers under one, and
a discovery pass that reads them back finds units the previous run created --
so the same tree yields a different unit set before and after a run, and the
second run offers to translate the first one's scaffolding. ``output/`` is
normally outside the tree, which is the real fix; it is skipped by name as well
for the case where someone points ``config["output"]`` back inside, and on the
same reading that already skips ``build`` and ``dist``. ``WORKSPACE_DIRNAME``
stays for trees carrying a run from before ``output/``."""


class UnparsableSource(RecastError):
    """A source file the parser rejected, reported at ``analyze`` time."""


def _require_fparser() -> None:
    """Import the parser, or explain which extra is missing.

    Any other ``ImportError`` is a real bug and is re-raised untouched -- being
    helpful about the optional dependency must not swallow a typo in this
    package's own imports.
    """
    try:
        import recast.fortran._parse  # noqa: F401
    except ImportError as exc:
        if (exc.name or "").split(".")[0] != "fparser":
            raise
        raise ConfigError(
            "the fortran frontend needs fparser2, which is not installed. "
            "Install it with: pip install 'recast-engine[fortran]'"
        ) from exc


def _subprograms_of(scope: Any) -> list[tuple[str, Any]]:
    """``(lowercased name, node)`` for every subprogram in a scope, in source order."""
    from recast.fortran._parse import f03, walk

    out = []
    for sub in walk(scope, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
        if _inside_interface(sub):
            # An interface body declares a signature and has no code; an
            # abstract interface `func` beside a real `func` would otherwise
            # be discovered twice under one uid.
            continue
        stmt = walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0]
        name = str(stmt.children[1]).lower()
        host = _host_of(sub)
        # An internal procedure is named under its host: two hosts may each
        # contain a `func`, and one uid per subprogram is the contract.
        out.append((f"{host}/{name}" if host else name, sub))
    return out


def _host_of(node: Any) -> str | None:
    """The name of the subprogram this one is contained in, if any."""
    from recast.fortran._parse import f03, walk

    parent = getattr(node, "parent", None)
    while parent is not None:
        if isinstance(parent, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
            stmt = walk(parent, (f03.Subroutine_Stmt, f03.Function_Stmt))[0]
            return str(stmt.children[1]).lower()
        parent = getattr(parent, "parent", None)
    return None


def _inside_interface(node: Any) -> bool:
    from recast.fortran._parse import f03

    parent = getattr(node, "parent", None)
    while parent is not None:
        if isinstance(parent, f03.Interface_Block):
            return True
        parent = getattr(parent, "parent", None)
    return False


def _external_calls(sub: Any, known: set[str]) -> list[str]:
    """Names this subprogram calls that are not defined alongside it.

    ``interface.extract_subprogram`` deliberately reports only resolved calls,
    because that is what a translation order needs. The call graph needs the
    other half too: an unresolved name is either a Unit in another file or a
    dependency nobody has accounted for, and both are worth seeing.
    """
    from recast.fortran._parse import f03, walk

    return sorted(
        {
            name
            for call in walk(sub, f03.Call_Stmt)
            if (name := str(call.children[0]).lower()) not in known
        }
    )


DERIVED = re.compile(r"UNKNOWN\(TYPE\((\w+)\)\)", re.IGNORECASE)


def _derived_out_as_inout(records: list[dict[str, Any]]) -> list[str]:
    """Re-declare every derived-type ``intent(out)`` (or intent-less) dummy
    in these records as ``INOUT`` -- subprograms and interface bodies alike,
    because a call through an interface is spelled from the interface's
    intents and the two have to agree. Returns what was changed."""
    corrected: list[str] = []
    for record in records:
        entries = [*record.get("subprograms", ()), *record.get("interfaces", {}).values()]
        for sub in entries:
            for argument in sub.get("args", ()):
                if argument.get("intent") in ("OUT", "UNKNOWN") and DERIVED.match(
                    str(argument.get("dtype"))
                ):
                    argument["intent"] = "INOUT"
                    corrected.append(
                        f"{record.get('module', '?')}/{sub['name']}/{argument['name']}"
                    )
    return corrected


_DISCOVERED: dict[tuple[Any, ...], list[Unit]] = {}


def _has_unknown_dummies(record: dict[str, Any]) -> bool:
    """Whether a dummy of ``record`` is still of no intent -- the ones a
    sibling's procedure can settle (``companion_intents``)."""
    return any(
        argument.get("intent") == "UNKNOWN"
        for sub in record.get("subprograms") or ()
        for argument in sub.get("args") or ()
    )


def companion_intents(companions: list[dict[str, Any]]) -> dict[str, list[tuple[str, str]]]:
    """Use-associated procedure -> its dummies as ``(name, intent)`` pairs,
    under the local spelling a use-rename gives, from each companion's
    record.

    What ``interface.extract``'s ``external_intents`` reads: a dummy handed
    to one of these procedures' OUT/INOUT dummies is written there. A public
    procedure only, and only the names a ``use, only:`` lets in. One local
    name two companions give different intents keeps an intent only where
    they agree, UNKNOWN elsewhere -- under-reporting a write is the one
    direction this table must not err in.
    """
    from recast.fortran.interface import _callee_intents

    records: list[dict[str, Any]] = []
    for companion in companions:
        record = companion["record"]
        renames = companion.get("renames") or {}
        only = companion.get("only")
        renamed = set(renames.values())
        for sub in record.get("subprograms") or ():
            if sub.get("host") or not sub.get("public", True):
                continue
            remote = str(sub["name"]).lower()
            spellings = [local for local, target in renames.items() if target == remote]
            if remote not in renamed:
                spellings.append(remote)
            for local in spellings:
                if only is not None and local not in only:
                    continue
                records.append({"name": local, "args": sub.get("args") or []})
    return _callee_intents(records)


_FACTS: dict[tuple[Any, ...], Facts] = {}


class FortranFrontend(Frontend):
    """Fortran 2008 as parsed by fparser2.

    Units come at two granularities and both are emitted: one per file for the
    module or program it defines, and one per subprogram inside it, with
    ``parent`` set. A Transform that rewrites whole modules and a Transform
    that translates one kernel then select the granularity they want instead of
    each re-deriving it.
    """

    name = "fortran"
    languages = ("fortran",)

    def __init__(
        self,
        *,
        kind_assumptions: dict[str, str] | None = None,
        extern_constants: Iterable[str] = (),
        intent_overrides: dict[str, Any] | None = None,
        externals: dict[str, dict[str, Any]] | None = None,
        stub_modules: Iterable[str] = (),
        stood_in_modules: Iterable[str] = (),
        stub_procedure_names: Mapping[str, Iterable[str]] | None = None,
        exclude: Iterable[str] = (),
        module_files: Mapping[str, str] | None = None,
        buffer_out_arrays: str = "unsizable",
        constant_modules: Iterable[str] = (),
        derived_intent_out_as_inout: bool = False,
        flatten: bool | dict[str, Any] = False,
        default_real: str | None = None,
    ) -> None:
        """
        ``kind_assumptions`` maps kind parameters this tree use-imports from
        sources that are not in it (``{"r8": "float64"}``). ``default_real``
        is the kind a bare ``real`` -- and an unsuffixed literal, and
        ``real(x)`` without a kind -- has in the build being translated:
        ``float32`` (the language's default) or ``float64`` (a tree built
        with ``-fdefault-real-8``). It is the ``""`` entry of the kind table
        and is recorded there, so the constants fold, the translation and
        the oracle's reference build read one setting. ``extern_constants``
        names constants a sibling translation already defines, so that an
        expression over them classifies as resolvable rather than as a refusal.
        ``intent_overrides`` is ``{subprogram: {arg: "IN"|"OUT"|"INOUT"}}`` for
        dummy arguments the source declares no intent for. ``externals`` is
        ``{procedure: {"out_positions": [...]}}`` for procedures called from
        this tree whose source is not in it. ``stub_modules`` names modules a
        unit may ``use`` that are not to be resolved against the tree even if
        it contains them -- a framework whose calls a domain package answers
        with stubs rather than with a translation.

        All four are configuration rather than module state on purpose: the
        command-line ancestor of this frontend kept them in globals and in
        files it went looking for, which made the answer depend on what had run
        before and on what happened to be on disk beside the source.

        They are also all recorded in ``Facts.provenance``. Each one is a fact
        the source does not state, so Facts that carry the answer without
        carrying the assumption cannot be checked by anyone reading them later.
        """
        self.kind_assumptions = dict(kind_assumptions or {})
        if default_real is not None:
            if default_real not in ("float32", "float64"):
                raise ConfigError(
                    f"default_real must be 'float32' or 'float64', not {default_real!r}"
                )
            self.kind_assumptions[""] = default_real
        self.extern_constants = frozenset(extern_constants)
        self.intent_overrides = dict(intent_overrides or {})
        self.externals = dict(externals or {})
        self.stub_modules = frozenset(m.lower() for m in stub_modules)
        # Modules whose *source is in the tree* but whose private state the
        # project stands in: the flattener leaves such a state to the
        # module's own declaration instead of refusing it (the way the CLUBB
        # extension does for ``error_code``), while the module is still
        # compiled, translated and ported like any other. ``stub_modules``
        # says the source is not here at all; this says only whose value a
        # private variable runs on.
        self.stood_in_modules = frozenset(m.lower() for m in stood_in_modules)
        # For a stub module the tree does not carry: which of its names are
        # procedures. Unsaid, every name imported from it is taken for one
        # and the record says so (``stub_procedures_assumed``).
        self.stub_procedure_names = {
            module.lower(): {str(n).lower() for n in names}
            for module, names in (stub_procedure_names or {}).items()
        }
        self.exclude = tuple(Path(d) for d in exclude)
        self.module_files = {
            str(module).lower(): Path(path) for module, path in (module_files or {}).items()
        }
        """``{module: file}`` (the file relative to the root): which of two
        files that both define a module is the tree's -- the one the build
        compiles (CISM stages ``parallel_mpi.f90`` and ``parallel_slap.f90``,
        each ``module cism_parallel``). Every other file's definition of that
        module is not a unit and not what a ``use`` of it resolves to.
        Unnamed, two definitions of one module are a refusal where a tree
        target has to pick one (``recast.transform.numpy.tree``)."""
        self.buffer_out_arrays = buffer_out_arrays
        """``"unsizable"`` (the default) or ``"all"``: which intent(out) arrays
        are the caller's buffer -- see ``interface._mark_buffer_out_arrays``."""
        self.constant_modules = frozenset(m.lower() for m in constant_modules)
        """Modules whose parameters size things in this tree; the integer
        value of every name that spells a dummy's extent is looked up there
        and stored on ``Facts.extra["dim_parameters"]``."""
        self.derived_intent_out_as_inout = derived_intent_out_as_inout
        """Re-declare a derived-type ``intent(out)`` dummy as ``inout``.

        By the standard an ``intent(out)`` dummy is undefined on entry; a
        tree that reads such an object's components on entry works only
        because the components are pointers, whose association every
        compiler in practice leaves alone. The translation follows the
        standard and hands such a routine a fresh object, which then has no
        components; this option says the program relies on the other thing,
        and ``Facts.provenance`` records every dummy it changed."""
        self.flatten = flatten
        """Plan a flat adapter for every subroutine that takes a derived-type
        dummy (``recast.fortran.flatten``) and store the plans on
        ``Facts.extra["flat_plans"]``. ``True``, or a dict of
        ``FlatConventions`` fields the tree spells differently."""
        self._module_indexes: dict[Path, dict[str, Path]] = {}
        self._submodule_parents: dict[Path, dict[str, str]] = {}
        # Per tree: the synthetic module of every file of bare externals
        # (``bare_module_name``) -> its file; procedure name -> that module;
        # and the synthetic names a real module of the tree already takes.
        self._bare_files: dict[Path, dict[str, Path]] = {}
        self._external_indexes: dict[Path, dict[str, str]] = {}
        self._bare_conflicts: dict[Path, dict[str, Path]] = {}
        self._analyzed: dict[
            tuple[str, str, str | None, tuple[tuple[str, str], ...], tuple[str, ...]],
            dict[str, Any],
        ] = {}
        self._settled_records: dict[tuple[Any, ...], dict[str, Any]] = {}

    # --- discovery -----------------------------------------------------------

    def configuration(self) -> dict[str, Any]:
        """The constructor arguments that rebuild this frontend, JSON-plain.

        Recorded in every unit's provenance (``frontend_config``) so the
        transforms analyze a companion with the frontend the unit had: a
        default one knows no constant modules, no stood-in modules and does
        not flatten, and a companion taking a derived-type object then has
        no flat plan and its kernel is gone -- while an extension's factory
        defaults hid the gap on the trees it was built for.
        """
        return {
            "kind_assumptions": dict(self.kind_assumptions),
            "extern_constants": sorted(self.extern_constants),
            "intent_overrides": dict(self.intent_overrides),
            "externals": dict(self.externals),
            "stub_modules": sorted(self.stub_modules),
            "stood_in_modules": sorted(self.stood_in_modules),
            "stub_procedure_names": {
                m: sorted(n) for m, n in sorted(self.stub_procedure_names.items())
            },
            "exclude": [str(d) for d in self.exclude],
            "module_files": {m: str(f) for m, f in sorted(self.module_files.items())},
            "buffer_out_arrays": self.buffer_out_arrays,
            "constant_modules": sorted(self.constant_modules),
            "derived_intent_out_as_inout": bool(self.derived_intent_out_as_inout),
            "flatten": self.flatten if isinstance(self.flatten, dict) else bool(self.flatten),
        }

    def _tree_key(self, root: Path) -> tuple[str, str, tuple[tuple[str, int, int], ...]]:
        """What the answers below are a function of: this frontend's
        configuration, the root, and the revision of every file under it."""
        from recast.fortran.tree import revision

        resolved = Path(root).resolve()
        return (json.dumps(self.configuration(), sort_keys=True), str(resolved), revision(resolved))

    def discover(self, root: Path) -> Iterable[Unit]:
        _require_fparser()
        key = self._tree_key(root)
        units = _DISCOVERED.get(key)
        if units is None:
            units = _DISCOVERED[key] = list(self._walk(Path(root)))
        return list(units)

    def _walk(self, root: Path) -> Iterator[Unit]:
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in SUFFIXES or not path.is_file():
                continue
            relative = path.relative_to(root)
            if SKIP_DIRS & set(relative.parts[:-1]):
                continue
            if any(relative.is_relative_to(directory) for directory in self.exclude):
                continue
            yield from self._units_in(path, relative, root)

    def _units_in(self, path: Path, rel: Path, root: Path) -> Iterator[Unit]:
        from recast.fortran._parse import STD, digest, f03, walk
        from recast.fortran._parse import parse as parse_file
        from recast.fortran.interface import node_span, scopes_in

        sha = digest(path)
        try:
            ast = parse_file(path)
        except Exception as exc:  # fparser raises several unrelated types
            # Named for the file, because the module name is exactly what we
            # failed to learn. Analysis of this Unit will refuse; discovery of
            # the rest of the tree carries on.
            yield Unit(
                uid=f"{UID_PREFIX}:{rel.stem.lower()}",
                kind="file",
                sources=(rel,),
                attrs={"digest": sha, "parse_error": f"{type(exc).__name__}: {exc}"},
            )
            return

        # Every program unit the file defines -- a file holding two modules,
        # or a module and the program that uses it, is two Units, each
        # analyzed under its own name. A submodule is a module scope. A file
        # of bare external subprograms is a module scope too, under the
        # synthetic name the frontend gives it (``bare_module_name``): the
        # recipe translates modules, and the file's procedures are the
        # public procedures of that module -- unless a real module of the
        # tree already has the name, in which case the file stays a ``file``
        # the analysis refuses by name, rather than two units of one uid.
        externals = self._external_index(root)
        for mod_name, scope_kind, scope in scopes_in(ast, path):
            chosen = self.module_files.get(mod_name)
            if chosen is not None and chosen != rel:
                # the configured file's definition is the tree's
                continue
            attrs: dict[str, Any] = {"digest": sha, "std": STD}
            if scope_kind == "file":
                taken = self._bare_conflicts.get(root.resolve(), {}).get(mod_name)
                if taken is not None:
                    yield Unit(
                        uid=f"{UID_PREFIX}:{rel.stem.lower()}",
                        kind="file",
                        sources=(rel,),
                        attrs={
                            **attrs,
                            "refused": f"a file of bare subprograms would be read as module "
                            f"{mod_name!r}, which {taken.relative_to(root.resolve())} defines",
                        },
                    )
                    return
                attrs["bare_file"] = True
            kind = "module" if scope_kind in ("module", "submodule", "file") else scope_kind
            module_uid = f"{UID_PREFIX}:{mod_name}"
            # What this scope ``use``s, as uids: the run walks a unit after
            # the siblings it imports, so a translation that imports a
            # sibling's (``import bspline_kinds_module_numpy``) finds it.
            # A call into a file of bare externals is a dependency of the
            # same kind, on that file's synthetic module.
            defined = {name.rsplit("/", 1)[-1] for name, _sub in _subprograms_of(scope)}
            called = {
                externals[name]
                for _name, sub in _subprograms_of(scope)
                for name in _external_calls(sub, defined)
                if name in externals
            }
            uses = sorted(
                (
                    {
                        f"{UID_PREFIX}:{str(u.children[2]).lower()}"
                        for u in walk(scope, f03.Use_Stmt)
                        if u.children[2] is not None
                    }
                    | {f"{UID_PREFIX}:{name}" for name in called}
                )
                - {module_uid}
            )
            yield Unit(
                uid=module_uid,
                kind=kind,
                sources=(rel,),
                attrs={**attrs, "uses": uses},
            )

            for sub_name, sub in _subprograms_of(scope):
                yield Unit(
                    uid=f"{module_uid}/{sub_name}",
                    kind="subprogram",
                    sources=(rel,),
                    parent=module_uid,
                    attrs={"digest": sha, "line_span": list(node_span(sub))},
                )

    # --- analysis ------------------------------------------------------------

    def analyze(self, unit: Unit, root: Path) -> Facts:
        _require_fparser()
        # Once per (frontend configuration, tree revision, unit), process-wide.
        # The transforms rebuild the frontend from a unit's provenance to
        # analyze its companions, the NumPy bundling and the JAX port each
        # for themselves, and a tree's companions are shared between its
        # units; without this every companion was analyzed several times per
        # unit, and the analysis -- the flat plans above all -- is most of a
        # port's wall clock. The Facts are shared and nothing writes to them
        # after this returns. A refusal is not cached: it is raised again.
        key = (
            *self._tree_key(root),
            unit.uid,
            unit.kind,
            tuple(str(s) for s in unit.sources),
            unit.parent,
            json.dumps(unit.attrs, sort_keys=True, default=str),
        )
        facts = _FACTS.get(key)
        if facts is None:
            facts = _FACTS[key] = self._analyze(unit, root)
        return facts

    def _analyze(self, unit: Unit, root: Path) -> Facts:
        from recast.fortran import constants as constants_mod
        from recast.fortran import interface as interface_mod
        from recast.fortran._parse import STD, digest, f03
        from recast.fortran._parse import parse as parse_file
        from recast.fortran.effects import side_channels
        from recast.fortran.interface import (
            _scope_of,
            companion_externals,
            subprogram_key,
        )
        from recast.fortran.rwset import block_rwsets, scope_for

        path = self._source_of(unit, Path(root))
        if "parse_error" in unit.attrs:
            raise UnparsableSource(
                f"{unit.uid}: {path} did not parse -- {unit.attrs['parse_error']}"
            )
        if "refused" in unit.attrs:
            raise ConfigError(f"{unit.uid}: {unit.attrs['refused']}")

        # Kinds the tree states before kinds the operator assumes: a sibling
        # file that defines ``wp`` is evidence, and the operator's table is
        # for what no file in the tree says. The operator still wins where
        # both speak, because an override nothing can outvote is not one.
        # Which program unit of the file this is: its uid names it. A file
        # of bare subprograms has one scope, the file, under the synthetic
        # module name its uid carries.
        own = (unit.parent or unit.uid).split(":", 1)[1]
        scope_name = own
        tree_kinds = self._tree_kinds(path, Path(root), own)
        record = interface_mod.extract(
            path,
            kind_assumptions={
                **{name: found["dtype"] for name, found in tree_kinds.items()},
                **self.kind_assumptions,
            },
            intent_overrides=self.intent_overrides,
            buffer_out_arrays=self.buffer_out_arrays,
            scope=scope_name,
        )
        consts = constants_mod.extract(
            path,
            extern_names=set(self.extern_constants) | self._use_imported_parameters(record, root),
            scope=scope_name,
            kind_assumptions={
                **{name: found["dtype"] for name, found in tree_kinds.items()},
                **{k: v for k, v in record.get("kind_map", {}).items() if v.startswith("float")},
                **self.kind_assumptions,
            },
        )

        _mod_name, _spec, scope = _scope_of(parse_file(path), path, scope_name)
        nodes = dict(_subprograms_of(scope))
        if isinstance(scope, f03.Main_Program):
            nodes[own] = scope  # the program body is a subprogram of its own unit
        defined = set(nodes)
        plain_names = {key.rsplit("/", 1)[-1] for key in defined}

        module_uid = unit.parent or unit.uid
        wanted = self._selected(unit, defined)

        subprograms = [s for s in record["subprograms"] if subprogram_key(s) in wanted]

        # The read/write scope has to know the sibling modules' procedures --
        # which names are calls, and which positions they write -- or every
        # call into one scores as reads of its actuals and no write. That is
        # the fact the pipeline's ``--companions`` carried into its check, and
        # ``companion_externals`` derives it from each sibling's own record;
        # a use-rename is looked up under the local spelling the call uses.
        # The operator's table wins where both name a procedure.
        companions, unresolved = self._companions(record, path, Path(root))
        # A call into a file of bare externals the tree holds is a call into
        # a sibling too, reached through that file's synthetic module: the
        # record gets a ``USE`` for it, and the walk runs once more so the
        # bare sibling is a companion like any module it names (its calls
        # bind, its reference compiles it in). Decided after the modules
        # are resolved, because a use-associated name wins over an implicit
        # external of the same name.
        synthetic = self._bare_use_statements(record, Path(root))
        if synthetic:
            record = {**record, "use_statements": [*record["use_statements"], *synthetic]}
            companions, unresolved = self._companions(record, path, Path(root))
        # A dummy handed to a sibling's writer is written: the intents are
        # settled once more against the companions' procedures, as they are
        # extracted, before their own settlement -- the table a companion
        # view of this module is settled against too (``_settled``), so the
        # two agree on what every procedure here returns.
        external_intents = (
            companion_intents(self._companions(record, path, Path(root), settle=False)[0])
            if _has_unknown_dummies(record)
            else {}
        )
        if external_intents:
            settled = interface_mod.extract(
                path,
                kind_assumptions={
                    **{name: found["dtype"] for name, found in tree_kinds.items()},
                    **self.kind_assumptions,
                },
                intent_overrides=self.intent_overrides,
                buffer_out_arrays=self.buffer_out_arrays,
                scope=scope_name,
                external_intents=external_intents,
            )
            record = {**settled, "use_statements": record["use_statements"]}
            subprograms = [s for s in record["subprograms"] if subprogram_key(s) in wanted]
        dependencies = self._companion_dependencies(companions, own.lower(), Path(root))
        # A submodule declares no interface of its own: the generic that
        # renames its module procedures behind a public name lives in the
        # parent module (fftpack's ``interface fftshift`` over the submodule's
        # ``fftshift_crk``/``fftshift_rrk``). The specifics are private, so the
        # f2py-golden wrapper has to reach them through that generic; the
        # parent's generics are threaded onto the submodule record here, where
        # the parent's own record is already resolved as a companion.
        parent_name = str(record.get("submodule_of") or "").lower()
        if parent_name:
            own_names = {str(s["name"]).lower() for s in record.get("subprograms", ())}
            parent_generics = next(
                (
                    c["record"].get("generics") or {}
                    for c in companions
                    if str(c.get("module", "")).lower() == parent_name
                ),
                {},
            )
            inherited = {
                generic: specifics
                for generic, specifics in parent_generics.items()
                if any(str(s).lower() in own_names for s in specifics)
            }
            if inherited:
                record = {
                    **record,
                    "generics": {**(record.get("generics") or {}), **inherited},
                }
        # A submodule's procedures belong to its parent's namespace -- `use
        # parent` reaches them -- so the parent's translation re-exports them
        # (#29). Which submodules, and what they define, is a fact about the
        # tree, and this is where the tree is read.
        submodules: dict[str, list[str]] = {}
        if record.get("is_module") and not record.get("submodule_of"):
            for name in self._submodules_of(str(record["module"]).lower(), Path(root)):
                source = self._module_index(Path(root).resolve()).get(name)
                record_of = self._readable(source, interface_mod.extract, name) if source else None
                if record_of is None:
                    continue
                exported = [s["name"] for s in record_of["subprograms"] if not s.get("host")]
                if exported:
                    submodules[name] = exported
        if submodules:
            record = {**record, "submodules": submodules}
        # An allocatable this module declares and another module of the tree
        # allocates (MFC's m_riemann_solvers over m_riemann_state's
        # flux_src_rsx_vf) has that ALLOCATE's lower bounds -- in the module
        # that declares it and in every module that reads it by use (MFC's
        # m_riemann_solver_hllc), whose translation takes a use-associated
        # array's bounds from the companion's record.
        visible = {
            str(e["name"]).lower()
            for rec in (record, *(c["record"] for c in companions))
            for e in (*(rec.get("module_state") or ()), *(rec.get("module_parameters") or ()))
        }
        if record.get("is_module") and not record.get("submodule_of"):
            record = interface_mod.user_allocate_bounds(record, path, Path(root), visible)
        companions = [
            {
                **c,
                "record": interface_mod.user_allocate_bounds(
                    c["record"], Path(root).resolve() / c["source"], Path(root), visible
                ),
            }
            if c["record"].get("is_module") and not c["record"].get("submodule_of")
            else c
            for c in companions
        ]
        corrected = (
            _derived_out_as_inout([record, *(c["record"] for c in companions)])
            if self.derived_intent_out_as_inout
            else []
        )
        externals = dict(self.externals)
        declared: dict[str, dict[str, Any]] = {}
        for companion in companions:
            table = companion_externals(companion["record"])
            for local, remote in companion["renames"].items():
                if remote in table:
                    table[local] = table[remote]
            # An INTERFACE block in one companion (fftpack's, over a file of
            # bare externals) gives way to the definition in another: that is
            # what the translation calls, whatever intents the block states.
            defined = {s["name"] for s in companion["record"]["subprograms"]}
            only_declared = {
                d.get("name") for d in (companion["record"].get("interfaces") or {}).values()
            } - defined
            for name, entry in table.items():
                if companion["renames"].get(name, name) in only_declared:
                    declared.setdefault(name, entry)
                else:
                    externals.setdefault(name, entry)
        externals = {**declared, **externals}
        # A procedure use-imported from a stubbed module is a call the
        # translation answers with a stub -- ``pass`` for CLUBB's stats_update
        # -- so on this side too its actuals are neither read nor written.
        # Procedures only: a constant the same module exports (constants_clubb
        # is a stub and a table of constants) is a read on both sides. The
        # stub module's own record says which names are procedures; a stub
        # the tree does not carry is taken at its import list.
        assumed_stubs: dict[str, list[str]] = {}
        framework_inputs: list[dict[str, str]] = []
        stub_noops: set[str] = set()
        stub_loggers: dict[str, list[str]] = {}
        stub_procedures = self._stub_procedures(
            record, Path(root), assumed_stubs, framework_inputs, stub_noops, stub_loggers
        )
        for name in stub_procedures:
            stubbed = {"kind": "subroutine", "out_positions": [], "buffer_positions": []}
            externals.setdefault(name, {**stubbed, "stub": True})
        record = {**record, "stub_procedures": sorted(stub_procedures)}
        if stub_noops:
            # Subroutines of a stub module that read their arguments and
            # write nothing back: the translation answers a call with a
            # no-op rather than a raise (a log line, a timer, a diagnostic
            # print), and names them here so the candidate says which.
            record["stub_noop_procedures"] = sorted(stub_noops)
        if stub_loggers:
            # Those of them that write a record to a unit (a log line): the
            # hosted translation (``log_writes``) calls them through the
            # stand-in, where the bridge runs the compiled subroutine,
            # ``{local: [module, name]}``.
            record["stub_log_procedures"] = dict(sorted(stub_loggers.items()))
        if framework_inputs:
            # An argument-less function of a stub module is a value the run
            # held (ELM's ``get_step_size()`` off the ESMF clock), not a call
            # the translation can answer: it goes on the record as a
            # recorded input of the unit, and the flat plan carries it (#96).
            # Once per function: a unit's subprograms each ``use`` the module
            # for themselves (CanopyHydrology imports get_step_size twice).
            distinct = {(e["module"], e["name"]): e for e in framework_inputs}
            record["framework_inputs"] = [distinct[key] for key in sorted(distinct)]
        if assumed_stubs:
            record["stub_procedures_assumed"] = {
                module: sorted(names) for module, names in sorted(assumed_stubs.items())
            }

        imported_dtypes = self._use_imported_dtypes(record, root)
        if imported_dtypes:
            record = {**record, "use_imported_dtypes": imported_dtypes}

        callgraph: dict[str, list[str]] = {}
        effects: dict[str, Any] = {}
        bare_externals = self._external_index(Path(root))
        for sub in subprograms:
            sub_name = subprogram_key(sub)
            sub_uid = f"{module_uid}/{sub_name}"
            # A call into a bare sibling names that sibling's unit; every
            # other unresolved name is left as it is, a dependency nobody
            # here accounted for.
            callgraph[sub_uid] = [f"{module_uid}/{c}" for c in sub["calls"]] + [
                f"{UID_PREFIX}:{bare_externals[c]}/{c}"
                if c in bare_externals and bare_externals[c] != own.lower()
                else c
                for c in _external_calls(nodes[sub_name], plain_names)
            ]
            scope = scope_for(
                record,
                sub_name,
                externals=externals,
                companions=tuple(c["record"] for c in companions),
            )
            effects[sub_uid] = {
                # Constant state is split out of ``module_state_read`` for the
                # flat plan's benefit; the subprogram still reads it, and an
                # rwset compared against the Fortran has to say so.
                "reads": sorted(
                    set(sub["module_state_read"]) | set(sub.get("constant_state_read") or ())
                ),
                "writes": sub["module_state_written"],
                "optional_args": sub["present_calls"],
                **side_channels(nodes[sub_name]),
                # Per block, so a Verifier comparing against a translation can
                # name the piece of code that disagrees rather than the routine.
                "blocks": block_rwsets(nodes[sub_name], scope),
            }

        facts = Facts(
            unit=unit.uid,
            interface={**record, "subprograms": subprograms},
            constants=self._narrow_constants(consts, wanted),
            callgraph=callgraph,
            effects=effects,
            provenance={
                "frontend": self.name,
                "parser": "fparser2",
                "standard": STD,
                "source": str(unit.sources[0]) if unit.sources else str(path),
                "digest": digest(path),
                "kind_assumptions": dict(self.kind_assumptions),
                # Kinds read out of a sibling file rather than assumed. Kept
                # apart from the assumptions above so that provenance says
                # which of the two a dtype rests on -- and names the file, so
                # a wrong precision is one lookup rather than a bisection.
                "kind_sources": tree_kinds,
                "extern_constants": sorted(self.extern_constants),
                "intent_overrides": dict(self.intent_overrides),
                "externals": dict(self.externals),
                "stub_modules": sorted(self.stub_modules),
                "stub_procedure_names": {
                    m: sorted(n) for m, n in sorted(self.stub_procedure_names.items())
                },
                # Everything above and the rest, as the factory takes it: what
                # a transform rebuilds this frontend from for a companion.
                "frontend_config": self.configuration(),
                # What this unit ``use``s that the same tree defines. The
                # translation of a module that calls into a sibling needs the
                # sibling's declarations, and a resolver that ran on the
                # operator's config alone could only answer for a tree the
                # operator had already mapped by hand.
                "companions": companions,
                # What the companions themselves ``use``. Not in scope here --
                # this unit cannot name them -- but a reference build compiles
                # the companions from source, and a compiler wants every
                # ``.mod`` under them.
                "companion_dependencies": dependencies,
                # A module the tree defines and this one uses, that could not
                # be read. Its calls will refuse; this says why.
                "companions_unresolved": unresolved,
                **({"derived_intent_out_as_inout": corrected} if corrected else {}),
            },
        )
        self._tree_facts(facts, Path(root), path)
        return facts

    def _tree_facts(self, facts: Facts, root: Path, path: Path) -> None:
        """What the tree says about this unit's interface, on ``Facts.extra``:
        the integer value of every name that sizes a dummy array, and the
        flat-adapter plans -- computed once here, read by the oracle, the
        transform and the recorder."""
        from recast.fortran.tree import integer_parameters, named_extents

        if self.constant_modules:
            names = named_extents(facts.interface.get("subprograms", []))
            values = integer_parameters(
                names, root, self.constant_modules, (path,), self.kind_assumptions
            )
            if values:
                facts.extra["dim_parameters"] = values
        if self.flatten:
            try:
                from recast.fortran.flatten import FlatConventions, plans_for
            except ImportError as exc:
                raise ConfigError(
                    "flatten: flat adapters for derived-type and module-state "
                    "interfaces are not installed in this RecastEngine; run "
                    "without `flatten`"
                ) from exc

            spelled = self.flatten if isinstance(self.flatten, dict) else {}
            conventions = FlatConventions(
                kind_assumptions=dict(self.kind_assumptions),
                constant_modules=self.constant_modules,
                stub_modules=self.stub_modules | self.stood_in_modules,
                **spelled,
            )
            plans = plans_for(facts, root, conventions)
            if plans:
                facts.extra["flat_plans"] = [p.to_dict() for p in plans]
            # The components whose lower bounds only the run knows, from the
            # same tree-wide ALLOCATE table the planner reads: the
            # translation subscripts them by the object's own bounds.
            from recast.fortran.flatten import run_bound_components

            bounded = run_bound_components(Path(root))
            if bounded:
                facts.interface["run_bound_components"] = bounded

    def _use_imported_parameters(self, record: dict[str, Any], root: str | Path) -> set[str]:
        """Parameters this unit use-imports, with an ONLY list, from the
        tree's constants modules. A module parameter over one of them --
        ELM's ``icol_sunwall = isturb_MIN*10 + 2`` in column_varcon, over
        landunit_varcon's ``isturb_MIN`` -- is an expression the classifier
        can spell only if it knows the name; without this it was a
        ``# SKIPPED`` line in the constants file and an AttributeError the
        first time a kernel read it. The translation resolves the same
        names into ``<module>_use_constants.py`` and refuses the unit when
        one does not resolve, so every name here is defined there."""
        from recast.fortran.tree import module_sources, parameter_names, use_imports

        if not self.constant_modules:
            return set()
        wanted = use_imports(record, self.constant_modules, frozenset(self.kind_assumptions))
        if not wanted:
            return set()
        files = module_sources(Path(root).resolve(), self.constant_modules)
        if not files:
            return set()
        return set(wanted) & parameter_names(files, self.kind_assumptions)

    def _use_imported_dtypes(self, record: dict[str, Any], root: str | Path) -> dict[str, str]:
        """Name -> dtype for the parameters ``_use_imported_parameters``
        names, as the constants modules declare them. What generic dispatch
        types a use-imported actual by: ``cvmix_put(vars, 'Mdiff',
        cvmix_zero, n)`` over a REAL and an INTEGER specific is decided by
        ``cvmix_zero``'s declaration, which lives in a file this unit does
        not contain. Recorded on the unit so the translation and the
        read/write analysis dispatch from one table."""
        from recast.fortran.tree import module_sources, parameter_dtypes, use_imports

        if not self.constant_modules:
            return {}
        wanted = use_imports(record, self.constant_modules, frozenset(self.kind_assumptions))
        if not wanted:
            return {}
        files = module_sources(Path(root).resolve(), self.constant_modules)
        if not files:
            return {}
        declared = parameter_dtypes(files, self.kind_assumptions)
        return {name: declared[name] for name in wanted if name in declared}

    def _tree_kinds(
        self, path: Path, root: Path, own: str | None = None
    ) -> dict[str, dict[str, str]]:
        """Kind parameters this file ``use``s that another file in the tree defines.

        ``integer, parameter :: wp = real64`` in one file and ``real(wp)``
        in the next is how nearly every library in the corpus spells its
        working precision, and reading only the second file leaves ``wp``
        unresolved. Unresolved is the right answer when nothing states it --
        but here something does, one file over, and the tree is already
        indexed by module name for the companion walk.

        Returns ``{kind name: {"dtype", "module", "source"}}``, keyed by the
        name the *defining* module gives it, which is what
        ``interface.kind_aliases_from_use`` matches a local rename against.
        Follows a ``use`` onward on the same rule as ``_companions``: always
        through a bare one, and through an ``only`` list whose names the used
        module does not itself declare, which is what a re-export module looks
        like. First definition wins, in module-name order, so two files that
        disagree give the same answer every run.
        """
        from recast.fortran import interface as interface_mod
        from recast.fortran._parse import f03, parse, walk

        resolved_root = root.resolve()
        index = self._module_index(resolved_root)
        found: dict[str, dict[str, str]] = {}
        ast = parse(path)
        pending = [str(u) for u in walk(ast, f03.Use_Stmt)]
        parent = interface_mod.submodule_parent(ast)
        if parent:
            # A submodule's kinds come from its parent by host association,
            # the same way ``extract`` gives it a synthetic ``USE parent``.
            pending.insert(0, f"USE {parent}")
        seen: set[str] = set()
        while pending:
            statement = pending.pop(0)
            match = USE_STATEMENT.match(statement.strip())
            if not match:
                continue
            module = match.group("module").lower()
            if module in seen or module in INTRINSIC_MODULES or module in self.stub_modules:
                continue
            seen.add(module)
            source = index.get(module)
            if source is None or module == own:
                continue
            # A sibling that does not parse costs the kinds it would have
            # supplied and nothing else; ``_companions`` records the why.
            record_of = self._readable(source, interface_mod.extract, module)
            if record_of is None:
                continue
            for name, dtype in sorted(record_of.get("kind_map", {}).items()):
                found.setdefault(
                    name,
                    {
                        "dtype": dtype,
                        "module": module,
                        "source": str(source.relative_to(resolved_root)),
                    },
                )
            if self._carries_on(match, record_of):
                pending.extend(record_of.get("use_statements", ()))
        return found

    def _stub_procedures(
        self,
        record: dict[str, Any],
        root: Path,
        assumed: dict[str, list[str]] | None = None,
        framework_inputs: list[dict[str, str]] | None = None,
        noops: set[str] | None = None,
        loggers: dict[str, list[str]] | None = None,
    ) -> set[str]:
        """The local names this unit imports from stubbed modules that are
        procedures of theirs -- calls the translation stubs. A stub module the
        tree does not carry contributes every name it is imported for unless
        ``stub_procedure_names`` says otherwise, and ``assumed`` (when given)
        collects those names per module. A bare ``use`` of a stub module lets
        every procedure of it in: the module's own record says which names
        those are when the tree carries it, ``stub_procedure_names`` when it
        does not (CISM's ``use glimmer_log`` reaches ``write_log`` in thirty
        files, and none of them names it on an ``only`` list).

        ``framework_inputs`` (when given) collects, per import, the
        procedures that are *functions with no dummy arguments* of a stub
        module the tree carries -- ``{module, name, local, dtype}``, the
        result's dtype -- because such a function is a value the run held
        rather than an action a stub can stand in for (#96).

        ``noops`` (when given) collects the imported names that are
        *subroutines whose every dummy is intent(in)* by the stub module's
        own record: a call to one reads its arguments and writes nothing
        the caller can see, so a stand-in that does nothing is the call's
        honest translation. A subroutine that writes an argument, or one
        whose interface the tree does not carry, is not one of these.

        ``loggers`` (when given) maps those of them whose body writes a
        record to a unit (``output_writes``: CISM's ``write_log``) to
        ``[module, name]``: the benchmark's log, which a hosted run keeps."""
        from recast.fortran import interface as interface_mod

        index = self._module_index(root.resolve())
        names: set[str] = set()
        assumed = {} if assumed is None else assumed
        for statement in record.get("use_statements", ()):
            match = USE_STATEMENT.match(statement.strip())
            if not match or match.group("module").lower() not in self.stub_modules:
                continue
            module = match.group("module").lower()
            imported = {
                item.split("=>", 1)[0].strip().lower(): item.split("=>", 1)[-1].strip().lower()
                for item in (match.group("only") or "").split(",")
                if item.strip()
            }
            source = index.get(module)
            procedures = None
            argless: dict[str, str] = {}
            reads_only: set[str] = set()
            writers: set[str] = set()
            if source is not None:
                record_of = self._readable(source, interface_mod.extract, module)
                if record_of is not None:
                    procedures = {str(sub["name"]).lower() for sub in record_of["subprograms"]}
                    procedures |= {g.lower() for g in record_of.get("generics") or {}}
                    reads_only = {
                        str(sub["name"]).lower()
                        for sub in record_of["subprograms"]
                        if sub.get("kind") == "subroutine"
                        and sub.get("public", True)
                        and all(a.get("intent") == "IN" for a in sub.get("args") or ())
                    }
                    writers = {
                        str(sub["name"]).lower()
                        for sub in record_of["subprograms"]
                        if sub.get("output_writes")
                    }
                    # A result the flat signature can carry, only: a function
                    # returning a derived type (ESMF's clock time) stays a
                    # stub call the stand-in refuses by name at run time.
                    argless = {
                        str(sub["name"]).lower(): str(sub.get("result_dtype"))
                        for sub in record_of["subprograms"]
                        if sub.get("kind") == "function"
                        and not sub.get("args")
                        and str(sub.get("result_dtype")) in FRAMEWORK_INPUT_DTYPES
                    }
            if procedures is None and module in self.stub_procedure_names:
                # The tree does not carry the module; the operator says
                # which of its names are procedures (CLUBB's ``netcdf``).
                procedures = self.stub_procedure_names[module]
            if match.group("only") is None and procedures is not None:
                # A bare ``use``: every procedure of the module is visible
                # under its own name. (A bare use of a module nothing
                # describes contributes nothing: there is no name to take.)
                imported = {name: name for name in sorted(procedures)}
            for local, remote in imported.items():
                if noops is not None and remote in reads_only:
                    noops.add(local)
                    if loggers is not None and remote in writers:
                        loggers[local] = [module, remote]
                if procedures is None:
                    # Nothing says whether the name is a procedure or a
                    # constant. It is treated as a procedure -- the stub
                    # answers a call, and a constant would reach the
                    # translation unbound -- and the assumption is recorded
                    # on the record, so a read of a constant it dropped
                    # from both sides of the read/write check is not
                    # silent (#32 row 21).
                    names.add(local)
                    assumed.setdefault(module, []).append(local)
                elif remote in procedures:
                    names.add(local)
                    if remote in argless and framework_inputs is not None:
                        framework_inputs.append(
                            {
                                "module": module,
                                "name": remote,
                                "local": local,
                                "dtype": argless[remote],
                            }
                        )
        return names

    def _companions(
        self, record: dict[str, Any], path: Path, root: Path, settle: bool = True
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Modules this one ``use``s that another file in the tree defines.

        Direct dependencies only, as the pipeline's ``auto_translate`` resolves
        them: a companion's own companions are its translation's business, not
        this one's. Three kinds of ``use`` are not companions -- an intrinsic
        module, one the operator listed as stubbed, and one nothing in the tree
        defines, which is external by definition and reaches the translation as
        a refusal or a shim instead of as a guess.

        The target's naming (what to import it as, what to call it in the
        emitted source) is deliberately not decided here. That is a property of
        the backend, and two backends over these same facts should not have to
        agree on it.
        """
        from recast.fortran import constants as constants_mod
        from recast.fortran import interface as interface_mod

        resolved_root = root.resolve()
        index = self._module_index(resolved_root)
        own = str(record.get("module", "")).lower()
        found: dict[str, dict[str, Any]] = {}
        unresolved: list[dict[str, str]] = []
        # Use association is transitive through a bare ``use``: if this module
        # bare-uses B and B bare-uses C, C's public entities are visible here
        # too, and a call into one of them has to resolve. A ``use, only:``
        # does not carry anything further, so the walk stops at those.
        pending = list(record.get("use_statements", ()))
        seen_statements: set[str] = set()
        stubs_read: set[str] = set()
        re_exported: list[str] = []
        while pending:
            statement = pending.pop(0)
            if statement in seen_statements:
                continue
            seen_statements.add(statement)
            match = USE_STATEMENT.match(statement.strip())
            if not match:
                continue
            module = match.group("module").lower()
            if module == own:
                continue
            renames = {
                local.strip().lower(): remote.strip().lower()
                for local, remote in (
                    item.split("=>", 1)
                    for item in (match.group("only") or "").split(",")
                    if "=>" in item
                )
            }
            if module in found:
                # A second ``use`` of the same module widens what it lets in:
                # CLUBB's saturation says ``use model_flags, only: I_sat_sphum``
                # and, a few lines on, ``use model_flags, only:
                # saturation_bolton, ...``. Keeping only the first statement's
                # list left the saturation formulas invisible, and the emitter
                # spelled them as a stub module's lower-case attributes.
                seen = found[module]
                seen["renames"].update(renames)
                if seen["only"] is not None:
                    seen["only"] = (
                        None
                        if match.group("only") is None
                        else sorted(set(seen["only"]) | set(self._only_names(match)))
                    )
                if self._carries_on(match, seen["record"]):
                    pending.extend(seen["record"].get("use_statements", ()))
                continue
            if module in INTRINSIC_MODULES:
                continue
            if module in self.stub_modules:
                # A stub stands in for the module's procedures, not for what
                # it re-exports: CISM's ``use glimmer_log`` makes visible the
                # ``this_rank`` glimmer_log itself takes from cism_parallel.
                # Its USE statements widen, after the walk, what a companion
                # found on another path lets in (``re_exported``).
                if module not in stubs_read:
                    stubs_read.add(module)
                    re_exported.extend(self._stub_uses(index.get(module), module, match))
                continue
            source = index.get(module)
            if source is None:
                continue
            try:
                record_of = self._extracted(source, "interface", interface_mod.extract, module)
                if settle:
                    record_of = self._settled(record_of, source, resolved_root, module)
                # The companion's constants are read under the kinds its own
                # file resolves and the tree defines for it. Not its interface
                # record: ``declared_names`` counts a kind map's names as the
                # module's own, and a kind it merely re-exports would then
                # stop the walk that finds the module that defines it.
                sibling_kinds = {
                    name: found["dtype"]
                    for name, found in self._tree_kinds(source, resolved_root, module).items()
                }
                constants_of = self._extracted(
                    source,
                    "constants",
                    constants_mod.extract,
                    module,
                    {**sibling_kinds, **record_of.get("kind_map", {})},
                    frozenset(self._use_imported_parameters(record_of, resolved_root)),
                )
            except Exception as error:  # fparser raises several unrelated types
                # A sibling that does not parse is not this unit's failure. It
                # drops out of the companion set, its calls refuse the way any
                # unresolved call does, and the reason is recorded rather than
                # left to be re-derived from a stack trace.
                unresolved.append(
                    {
                        "module": module,
                        "source": str(source.relative_to(resolved_root)),
                        "reason": f"{type(error).__name__}: {error}".split("\n")[0][:200],
                    }
                )
                continue
            only = sorted(self._only_names(match)) if match.group("only") is not None else None
            found[module] = {
                "module": module,
                "source": str(source.relative_to(resolved_root)),
                "record": record_of,
                "constants": constants_of,
                "renames": renames,
                # The names a ``use, only:`` lets in, spelled as this module
                # sees them; ``None`` for a bare use. What is not let in is
                # not visible here, and a same-named local, alias or
                # associate of this module must not be mistaken for it.
                "only": only,
            }
            if self._carries_on(match, record_of):
                pending.extend(record_of.get("use_statements", ()))
        # What a stub re-exports from a companion the walk found: that
        # companion's only-list widens (no new companion: a module reached
        # only through a stub stays out of this unit's scope, as before).
        while re_exported:
            match = USE_STATEMENT.match(re_exported.pop(0).strip())
            if not match:
                continue
            module = match.group("module").lower()
            if module in self.stub_modules and module not in stubs_read:
                stubs_read.add(module)
                re_exported.extend(self._stub_uses(index.get(module), module, match))
                continue
            widened = found.get(module)
            if widened is None or module == own:
                continue
            widened["renames"].update(
                {
                    local.strip().lower(): remote.strip().lower()
                    for local, remote in (
                        item.split("=>", 1)
                        for item in (match.group("only") or "").split(",")
                        if "=>" in item
                    )
                }
            )
            if widened["only"] is not None:
                widened["only"] = (
                    None
                    if match.group("only") is None
                    else sorted(set(widened["only"]) | set(self._only_names(match)))
                )
        return list(found.values()), unresolved

    def _stub_uses(self, source: Path | None, module: str, match: re.Match[str]) -> list[str]:
        """A stub module's own USE statements, where the ``use`` of it that
        ``match`` is carries on (``_carries_on``); none for a stub the tree
        does not define or that does not parse -- its re-exports then stay
        unknown, as before."""
        from recast.fortran import interface as interface_mod

        if source is None:
            return []
        try:
            stub = self._extracted(source, "interface", interface_mod.extract, module)
        except Exception:  # fparser raises several unrelated types
            return []
        return list(stub.get("use_statements", ())) if self._carries_on(match, stub) else []

    def _companion_dependencies(
        self, companions: list[dict[str, Any]], own: str, root: Path
    ) -> list[dict[str, Any]]:
        """Tree files the *companions* need in order to compile.

        A companion is handed to a reference build as source, and gfortran
        cannot compile ``use types, only: dp`` without ``types.mod``: the
        file that would produce it was never in the build, and the whole unit
        stops at "cannot open module file". Visibility stops the companion
        walk at an ``only`` list the used module can answer for
        (``_carries_on``); a compiler stops nowhere, so the closure it needs
        is wider than the one this unit can see.

        Deliberately kept apart from the companions rather than folded in.
        Nothing in these modules is visible here, and putting them in scope
        would let a name in this unit resolve through a module it cannot
        name. They are what the build needs, and they say so.
        """
        from recast.fortran import interface as interface_mod

        resolved_root = root.resolve()
        index = self._module_index(resolved_root)
        seen = {str(c["module"]).lower() for c in companions} | {own}
        found: dict[str, dict[str, Any]] = {}
        pending: list[str] = []
        for companion in companions:
            record_of = companion.get("record", {})
            # A companion's calls into a file of bare externals: the build
            # links that file too, or the extension loads with the symbol
            # undefined (RRTMG's init over the k_g file's ``lw_kgb01``).
            pending.extend(record_of.get("use_statements", ()))
            pending.extend(self._bare_use_statements(record_of, resolved_root))
        while pending:
            statement = pending.pop(0)
            match = USE_STATEMENT.match(statement.strip())
            if not match:
                continue
            module = match.group("module").lower()
            if module in seen or module in INTRINSIC_MODULES or module in self.stub_modules:
                continue
            seen.add(module)
            source = index.get(module)
            if source is None:
                continue
            # A sibling that does not parse costs the build the file it would
            # have named; the unit still stops at the compiler, and says so
            # there rather than here.
            record_of = self._readable(source, interface_mod.extract, module)
            if record_of is None:
                continue
            found[module] = {
                "module": module,
                "source": str(source.relative_to(resolved_root)),
                "record": record_of,
            }
            pending.extend(record_of.get("use_statements", ()))
            pending.extend(self._bare_use_statements(record_of, resolved_root))
        return [found[name] for name in sorted(found)]

    def _bare_use_statements(self, record: dict[str, Any], root: Path) -> list[str]:
        """``USE <stem>_mod, ONLY: a, b`` for every call this record makes
        into a file of bare externals the tree holds -- the statements the
        source would carry if the file were the module the frontend reads
        it as (``bare_module_name``).

        The Fortran rule: an unresolved procedure reference is an external,
        resolved by name at link time, and a file of the tree that defines
        a top-level procedure of that name is what the link would find. A
        name any module this record ``use``s declares is that module's --
        use association wins over the implicit external -- and a name the
        file defines itself, or that the target file holds only as an
        internal procedure, is not reached this way.
        """
        from recast.fortran import interface as interface_mod

        externals = self._external_index(root)
        if not externals:
            return []
        own = str(record.get("module", "")).lower()
        defined = {str(s["name"]).lower() for s in record.get("subprograms", ())}
        wanted: dict[str, set[str]] = {}
        for sub in record.get("subprograms", ()):
            for called in sub.get("external_calls") or ():
                name = str(called).lower()
                target = externals.get(name)
                if target is None or target == own or name in defined:
                    continue
                wanted.setdefault(target, set()).add(name)
        if not wanted:
            return []
        index = self._module_index(root)
        visible: set[str] = set()
        for statement in record.get("use_statements", ()):
            match = USE_STATEMENT.match(statement.strip())
            if not match:
                continue
            module = match.group("module").lower()
            source = index.get(module)
            if source is None or module in self._bare_files.get(root.resolve(), {}):
                continue
            record_of = self._readable(source, interface_mod.extract, module)
            if record_of is not None:
                visible |= declared_names(record_of)
        statements: list[str] = []
        for target, names in sorted(wanted.items()):
            source = index.get(target)
            record_of = self._readable(source, interface_mod.extract, target) if source else None
            if record_of is None:
                continue
            top_level = {
                str(s["name"]).lower() for s in record_of["subprograms"] if not s.get("host")
            }
            reached = sorted((names - visible) & top_level)
            if reached:
                statements.append(f"USE {target}, ONLY: {', '.join(reached)}")
        return statements

    def _external_index(self, root: Path) -> dict[str, str]:
        """``procedure name -> the synthetic module of the file of bare
        externals that defines it``, for one tree (see ``_module_index``)."""
        resolved = root.resolve()
        self._module_index(resolved)
        return self._external_indexes[resolved]

    @staticmethod
    def _only_names(match: re.Match[str]) -> set[str]:
        """The local names a ``use, only:`` list lets in (``a => b`` lets ``a``)."""
        return {
            item.split("=>", 1)[0].strip().lower()
            for item in (match.group("only") or "").split(",")
            if item.strip()
        }

    @staticmethod
    def _carries_on(match: re.Match[str], record: dict[str, Any]) -> bool:
        """Whether to follow a resolved module's own ``use`` statements.

        A bare ``use`` always carries: every public entity of that module is
        visible here, including the ones it use-associated itself.

        A ``use, only:`` carries nothing further *as a rule* -- but only when
        the module can answer for the names asked of it. A module that is
        nothing but ``use basic; use strings`` re-exports; the only-list then
        names entities it does not declare, and stopping there leaves them
        unresolved, as external calls and UNKNOWN kinds, with the file that
        defines them sitting in the same tree. So the walk continues exactly
        when something asked for is not there.
        """
        if match.group("only") is None:
            return True
        return bool(only_names(match.group("only")) - declared_names(record))

    def _settled(
        self, record: dict[str, Any], source: Path, root: Path, module: str
    ) -> dict[str, Any]:
        """A companion's record with its intents settled against its own
        companions, as its own analysis settles them (``_analyze``): a
        caller of it here and its translation there agree on what it
        returns. One level: its companions are read as extracted."""
        from recast.fortran import interface as interface_mod

        if not _has_unknown_dummies(record):
            return record
        companions, _ = self._companions(record, source, root, settle=False)
        external_intents = companion_intents(companions)
        if not external_intents:
            return record
        key = (
            source.resolve(),
            module,
            json.dumps(external_intents, sort_keys=True),
            tuple(sorted(self.kind_assumptions.items())),
        )
        settled = self._settled_records.get(key)
        if settled is None:
            settled = self._settled_records[key] = interface_mod.extract(
                source,
                kind_assumptions=dict(self.kind_assumptions),
                buffer_out_arrays=self.buffer_out_arrays,
                scope=module,
                external_intents=external_intents,
            )
        return settled

    def _readable(
        self, source: Path, extract: Any, scope: str | None = None
    ) -> dict[str, Any] | None:
        """``_extracted`` for a file this unit only consults, not one it is.

        ``None`` where the extraction raised: fparser reports an unparsable
        file with any of several unrelated exception types, and a sibling's
        syntax is not a reason to fail the unit that merely ``use``s it.
        """
        try:
            return self._extracted(source, "interface", extract, scope)
        except Exception:
            return None

    def _extracted(
        self,
        source: Path,
        kind: str,
        extract: Any,
        scope: str | None = None,
        kind_assumptions: dict[str, str] | None = None,
        extern_names: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """One extraction per (file revision, kind, scope), however many units
        want it. ``scope`` names the program unit of the file -- the module a
        ``use`` asked for -- so a file holding two modules answers for the
        right one. ``extern_names`` are the constants a companion use-imports
        from the tree's constants modules, known to its classifier the way
        the unit's own are (``_use_imported_parameters``).

        A tree of forty modules is forty analyses, and without this each would
        re-extract every sibling it depends on.
        """
        from recast.fortran._parse import digest

        kinds = {**(kind_assumptions or {}), **self.kind_assumptions}
        key = (
            digest(source),
            kind,
            scope,
            tuple(sorted(kinds.items())),
            tuple(sorted(extern_names)),
        )
        cached = self._analyzed.get(key)
        if cached is None:
            if kind == "interface":
                cached = extract(
                    source,
                    kind_assumptions=kinds,
                    buffer_out_arrays=self.buffer_out_arrays,
                    scope=scope,
                )
            else:
                # The constants of a file are read under the kinds its own
                # interface resolved -- its parameters, its use-renames, what
                # the tree defines -- so ``epsilon(1.0_wp)`` in a companion
                # is of the width ``wp`` has there.
                cached = extract(
                    source,
                    extern_names=set(self.extern_constants) | set(extern_names),
                    scope=scope,
                    kind_assumptions=kinds,
                )
            self._analyzed[key] = cached
        return cached

    def _module_index(self, root: Path) -> dict[str, Path]:
        """``module name -> the file that defines it``, for one tree.

        Read with a regex rather than by parsing: this runs over every file in
        the tree to answer a question about one of them, and a module statement
        is not a construct a parser is needed for. Comments and line
        continuations are removed first, which is the whole of the syntax that
        can hide one.
        """
        from recast.fortran.interface import bare_module_name

        resolved = root.resolve()
        index = self._module_indexes.get(resolved)
        if index is not None:
            return index
        index = {}
        parents: dict[str, str] = {}
        # A file that defines no module, submodule or program and holds a
        # subprogram is a file of bare externals: indexed under its synthetic
        # module name (``bare_module_name``) after every real module, so a
        # real module of that name keeps it and the file is a conflict.
        bare: dict[str, tuple[Path, list[str]]] = {}
        for candidate in sorted(resolved.rglob("*")):
            if candidate.suffix.lower() not in SUFFIXES or not candidate.is_file():
                continue
            if SKIP_DIRS & set(candidate.relative_to(resolved).parts[:-1]):
                continue
            if any(
                candidate.relative_to(resolved).is_relative_to(directory)
                for directory in self.exclude
            ):
                continue
            text = candidate.read_text(errors="replace")
            text = re.sub(r"!.*", "", text)
            text = re.sub(r"&\s*\n\s*&?", " ", text)
            modules = MODULE_DEFINITION.findall(text)
            submodules = SUBMODULE_DEFINITION.findall(text)
            relative = candidate.relative_to(resolved)
            for name in modules:
                chosen = self.module_files.get(name.lower())
                if chosen is None or chosen == relative:
                    index.setdefault(name.lower(), candidate)
            for parent, name in submodules:
                index.setdefault(name.lower(), candidate)
                parents.setdefault(name.lower(), parent.lower())
            if modules or submodules or PROGRAM_DEFINITION.search(text):
                continue
            procedures = [
                name.lower() for name in EXTERNAL_DEFINITION.findall(INTERFACE_BLOCK.sub("", text))
            ]
            if procedures:
                bare.setdefault(bare_module_name(candidate), (candidate, procedures))
        bare_files: dict[str, Path] = {}
        externals: dict[str, str] = {}
        conflicts: dict[str, Path] = {}
        for synthetic, (candidate, procedures) in sorted(bare.items()):
            if synthetic in index:
                conflicts[synthetic] = index[synthetic]
                continue
            index[synthetic] = candidate
            bare_files[synthetic] = candidate
            for name in procedures:
                externals.setdefault(name, synthetic)
        self._module_indexes[resolved] = index
        self._submodule_parents[resolved] = parents
        self._bare_files[resolved] = bare_files
        self._external_indexes[resolved] = externals
        self._bare_conflicts[resolved] = conflicts
        return index

    def _submodules_of(self, module: str, root: Path) -> list[str]:
        """The submodules of ``module`` the tree defines, in name order."""
        resolved = root.resolve()
        self._module_index(resolved)
        parents = self._submodule_parents.get(resolved, {})
        return sorted(name for name, parent in parents.items() if parent == module)

    def _source_of(self, unit: Unit, root: Path) -> Path:
        if not unit.sources:
            raise ConfigError(
                f"unit {unit.uid!r} carries no source file; it did not come from {self.name}"
            )
        path = root / unit.sources[0]
        if not path.is_file():
            raise ConfigError(
                f"unit {unit.uid!r} names {unit.sources[0]}, which is not a file under {root}"
            )
        return path

    @staticmethod
    def _selected(unit: Unit, defined: set[str]) -> set[str]:
        """Which subprograms this Unit's Facts should cover.

        A module-level Unit covers all of them; a subprogram Unit covers one.
        Narrowing here rather than in each analysis is what lets a Transform
        that works on one kernel be handed Facts it can trust are about that
        kernel.
        """
        if unit.kind != "subprogram":
            return defined
        name = unit.uid[len(unit.parent) + 1 :] if unit.parent else unit.uid.rsplit("/", 1)[-1]
        if name not in defined:
            raise UnparsableSource(
                f"unit {unit.uid!r} names subprogram {name!r}, which the source no longer defines"
            )
        return {name}

    @staticmethod
    def _narrow_constants(consts: dict[str, Any], wanted: set[str]) -> dict[str, Any]:
        """Drop the parts of a whole-file constants record that are about other subprograms.

        Module parameters stay whatever the Unit is: a subprogram's translated
        constants module still has to define the module-level parameters it
        reads.

        ``wanted`` holds host-qualified keys; the constants record keys on the
        subprogram's own name, because two internal procedures of one name
        hoist to the same constant anyway -- the name is derived from the
        digits, not from where they were written.
        """
        wanted = {key.rsplit("/", 1)[-1] for key in wanted}
        hoisted = {}
        for name, entry in consts["hoisted_literals"].items():
            locations = [loc for loc in entry["locations"] if loc.split(":", 1)[0] in wanted]
            if locations:
                hoisted[name] = {**entry, "locations": locations}
        return {
            **consts,
            "local_parameters": [
                p for p in consts["local_parameters"] if p["subprogram"] in wanted
            ],
            "literal_map": {k: v for k, v in consts["literal_map"].items() if k in wanted},
            "hoisted_literals": hoisted,
        }


def factory(**config: Any) -> FortranFrontend:
    return FortranFrontend(
        kind_assumptions=config.get("kind_assumptions"),
        default_real=config.get("default_real"),
        stub_procedure_names=config.get("stub_procedure_names"),
        exclude=config.get("exclude") or (),
        module_files=config.get("module_files"),
        extern_constants=config.get("extern_constants", ()),
        intent_overrides=config.get("intent_overrides"),
        externals=config.get("externals"),
        # ``"unsizable"`` (the default) or ``"all"``: which intent(out)
        # arrays are the caller's buffer. A tree written the way CLUBB's is
        # (corpus/clubb_solve) asks for the faithful convention from its
        # config, the way the CLUBB extension's frontend does.
        buffer_out_arrays=config.get("buffer_out_arrays", "unsizable"),
        # Modules the project stands in (corpus/clubb_solve's ``error_code``):
        # the flattener leaves their private state to the module rather than
        # refusing it, the way the CLUBB extension's conventions do.
        stub_modules=config.get("stub_modules") or (),
        stood_in_modules=config.get("stood_in_modules") or (),
        constant_modules=config.get("constant_modules") or (),
        derived_intent_out_as_inout=bool(config.get("derived_intent_out_as_inout", False)),
        # A tree target flattens derived-type and module-state interfaces:
        # ``True`` or the flat conventions' fields. Off by default, as the
        # class is; a recipe or a companion rebuilt from provenance asks.
        flatten=config.get("flatten", False),
    )
