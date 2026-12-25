"""The Fortran-to-NumPy Transform: the emitter, bound to the plugin contract.

This is what the ``translate`` recipe's ``transform`` stage names, and the
end of the split that ``docs/splitting-the-translator.md`` describes: the
pipeline's ``main()`` was argument parsing, file discovery, table loading,
and rendering in one function, and everything except the plumbing has moved
into the layers below. What is left here is exactly a ``Transform.apply``:
take a Unit and its Facts, consult the operator's tables, produce a
Candidate, decide nothing about correctness.

The Candidate carries the whole product of a translation: the generated
module, its constants module, its use-constants module when the source
imports constants from modules that are not being translated, the
translation of every sibling module the generated one imports -- and, in
``notes``, the block report and the name-protocol table. The report says
which blocks are mechanical and which are deferred, and the deferred list is
the agent queue: a partial Candidate with an honest list of what it could
not do is a normal result, and it is what the agentic placement of this same
slot consumes next.

Deterministic, and checkably so: the same Unit, Facts and config produce the
same ``Candidate.digest()``, which conformance holds this Transform to. The
one integrity rule enforced here is that the source on disk must still be
the source the Facts describe -- Facts carry the digest of what was
analyzed, and translating a file that changed since analysis would produce a
Candidate whose provenance quietly lies.

Like the frontend, this module imports none of its heavy dependencies at
import time. fparser2 and NumPy arrive with the ``fortran`` and ``translate``
extras; registering the plugin must not require them, so a bare install
still gets a working ``recast doctor``, and the missing extras surface on
the first ``apply``, named, with the install line.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from recast import references
from recast.errors import ConfigError
from recast.model import Candidate, Facts, Unit
from recast.plugins.transform import Transform

if TYPE_CHECKING:
    from recast.transform.numpy.expressions import Remote

__all__ = ["NumpyTranslation", "companion_tables", "factory"]

BACKEND_PACKAGES = ("fparser", "numpy", "mpmath")
"""What the emitter stack needs installed before it can be imported."""


def _require_backend() -> None:
    """Import the emitter stack's dependencies, or name the missing extras.

    Any other ``ImportError`` is a real bug and is re-raised untouched --
    being helpful about the optional dependencies must not swallow a typo in
    this package's own imports.
    """
    try:
        import recast.transform.numpy.modules  # noqa: F401
    except ImportError as exc:
        if (exc.name or "").split(".")[0] not in BACKEND_PACKAGES:
            raise
        raise ConfigError(
            "the numpy translation backend needs fparser2 and numpy, which are "
            "not installed. Install them with: pip install 'recast-engine[fortran,translate]'"
        ) from exc


def companion_scopes(companions: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Module -> {name: spelling} over every companion: the names a scope's
    own ``use <module>`` binds, in that module's namespace, spelled as
    ``companion_tables`` spells them. The table the module-wide
    ``companion_globals`` cannot be: there the first companion to declare a
    name wins, and RRTMG's sixteen ``rrlw_kgNN`` all declare ``absa``, each
    used by its own internal procedure of taumol."""
    from recast.transform.numpy.constants import defined_module_parameters
    from recast.transform.numpy.vocabulary import pysafe

    aliases = _aliases(companions)
    scopes: dict[str, dict[str, str]] = {}
    for companion in companions:
        record = companion["record"]
        alias = companion.get("alias") or aliases[id(companion)]
        defined = (
            defined_module_parameters(companion["constants"])
            if companion.get("constants")
            else set()
        )
        scope = scopes.setdefault(_module_of(companion), {})
        for parameter in record["module_parameters"]:
            name = parameter["name"]
            attr = pysafe(name.upper()) if name.upper() in defined else pysafe(name)
            scope.setdefault(name, f"{alias}.{attr}")
        for state in record["module_state"]:
            scope.setdefault(state["name"], f"{alias}.{pysafe(state['name'])}")
    return scopes


def companion_tables(
    companions: list[dict[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], dict[str, Remote], dict[str, str], tuple[str, ...]]:
    """The four views of the companion configuration.

    Each entry describes one already-translated sibling module: its interface
    ``record``, the ``alias`` the generated code calls it by, the ``module_py``
    file that alias imports, and any use-``renames``. One entry feeds four
    consumers -- semantics wants the records, the emitters want the remotes
    and the globals, the module renderer wants the import lines -- and
    deriving all four here keeps them from drifting apart.
    """
    from recast.transform.numpy.constants import defined_module_parameters
    from recast.transform.numpy.expressions import Remote
    from recast.transform.numpy.vocabulary import pysafe

    records: list[dict[str, Any]] = []
    remotes: dict[str, Remote] = {}
    globals_: dict[str, str] = {}
    imports: list[str] = []
    aliases = _aliases(companions)
    for companion in companions:
        record = companion["record"]
        records.append(record)
        alias = companion.get("alias") or aliases[id(companion)]
        module_py = companion.get("module_py") or f"{_module_of(companion)}_numpy"
        imports.append(f"import {module_py} as {alias}")
        subprograms = {s["name"]: s for s in record["subprograms"]}
        renames = {k.lower(): v.lower() for k, v in (companion.get("renames") or {}).items()}
        for local, remote in renames.items():
            if remote in subprograms:
                remotes[local] = Remote(alias, remote)
        for subprogram in record["subprograms"]:
            remotes.setdefault(subprogram["name"], Remote(alias, subprogram["name"]))
        # A procedure the sibling declares through an INTERFACE block and does
        # not define: an interface module over a compiled library. It is
        # reached the way every other name of that module is -- through the
        # sibling's alias -- because that is where the source says it lives,
        # and a translation of the library is not this engine's to invent.
        for declared in (record.get("interfaces") or {}).values():
            if declared.get("kind") in ("subroutine", "function"):
                remotes.setdefault(declared["name"], Remote(alias, declared["name"]))
        # A parameter is spelled as the companion's constants file spells it:
        # upper-case when that file defines it, lower-case when the file has
        # only a SKIPPED line for it. Without the companion's constants record
        # nothing is known to be defined, and every name is lower-case -- which
        # is what the pipeline does with no constants.py beside the interface.
        defined = (
            defined_module_parameters(companion["constants"])
            if companion.get("constants")
            else set()
        )
        # ``use m, only: a, b => c`` lets ``a`` and ``b`` in and nothing
        # else; a global the only-list keeps out is not a name this module
        # can mean (ELM's Photosynthesis associates ``c3psn`` while
        # pftvarcon, used with an only-list, exports one of the same name).
        only = companion.get("only")
        reverse = {v: k for k, v in renames.items()}
        visible = None if only is None else set(only)
        # Nor is an entity the sibling keeps private (F2018 8.5.2): MFC's
        # m_surface_tension (``private; public :: ...``) declares its own
        # ``is1``, and m_riemann_solver_hllc, which uses it before
        # m_riemann_state, means m_riemann_state's public one.
        hidden = (
            {
                str(e["name"])
                for e in (*record["module_parameters"], *record["module_state"])
                if str(e["name"]) not in set(record.get("public") or ())
            }
            if record.get("default_private")
            else set(record.get("private") or ())
        )
        if hidden:
            visible = (
                {e["name"] for e in (*record["module_parameters"], *record["module_state"])}
                if visible is None
                else visible
            ) - hidden
        for parameter in record["module_parameters"]:
            name = parameter["name"]
            if visible is not None and name not in visible:
                continue
            attr = pysafe(name.upper()) if name.upper() in defined else pysafe(name)
            globals_.setdefault(name, f"{alias}.{attr}")
        for state in record["module_state"]:
            if visible is not None and state["name"] not in visible:
                continue
            globals_.setdefault(state["name"], f"{alias}.{pysafe(state['name'])}")
        for parameter in record["module_parameters"]:
            local = reverse.get(parameter["name"])
            if local:
                # A use-rename shadows a same-named global another companion
                # registered first: assigned, never setdefault-guarded.
                name = parameter["name"]
                attr = pysafe(name.upper()) if name.upper() in defined else pysafe(name)
                globals_[local] = f"{alias}.{attr}"
        for state in record["module_state"]:
            local = reverse.get(state["name"])
            if local:
                globals_[local] = f"{alias}.{pysafe(state['name'])}"
    _bind_borrowed_bounds(companions, aliases, globals_, imports)
    return tuple(records), remotes, globals_, tuple(imports)


def _bind_borrowed_bounds(
    companions: list[dict[str, Any]],
    aliases: dict[int, str],
    globals_: dict[str, str],
    imports: list[str],
) -> None:
    """A companion's ALLOCATE bound is spelled in the companion's namespace.

    The reader borrows the bound -- its subscripts of the companion's
    allocatable shift by it -- so it borrows the spelling too. A name in the
    bound that the reader's own USE lists did not let in (ELM's ColumnType
    allocates ``dz(begc:endc, -nlevsno+1:nlevgrnd)`` and PhotosynthesisMod
    imports nothing named ``nlevsno``) is bound to the module that declares
    it: the companion itself, the module the companion's USE names, or any
    other companion; a module none of the companions is gets imported under
    ``_<module>``. Left bare, the subscript was a ``NameError``.
    """
    import re

    from recast.fortran.interface import CONFLICTING_BOUNDS
    from recast.transform.numpy.constants import defined_module_parameters
    from recast.transform.numpy.names import USE_STATEMENT
    from recast.transform.numpy.vocabulary import pysafe

    def declares(record: dict[str, Any], name: str) -> bool:
        return any(p["name"] == name for p in record["module_parameters"]) or any(
            s["name"] == name for s in record["module_state"]
        )

    by_module = {_module_of(c): (c.get("alias") or aliases[id(c)], c["record"]) for c in companions}
    # A companion's parameter as its constants file spells it (upper-case
    # where the file defines it), as ``companion_tables`` binds the ones the
    # reader's USE lets in.
    defined = {
        _module_of(c): defined_module_parameters(c["constants"]) if c.get("constants") else set()
        for c in companions
    }
    for companion in companions:
        record = companion["record"]
        alias = companion.get("alias") or aliases[id(companion)]
        borrowed = list((record.get("module_allocate_bounds") or {}).values())
        # A derived-type component's ALLOCATE too (``allocate(this%dz(begc:endc,
        # -nlevsno+1:nlevgrnd))`` in the type's own init routine).
        for components in (record.get("types") or {}).values():
            borrowed += [
                c["allocated_dims"] for c in components.values() if c.get("allocated_dims")
            ]
        # And an explicit-shape array's declared bounds: RRTMG's rrsw_wvn
        # declares ``nspa(jpb1:jpb2)`` with parrrsw's ``jpb1``, which taumol16's
        # ``nspa(16)`` shifts by and whose USE lists do not name (a NameError).
        borrowed += [
            state["dims"]
            for state in record.get("module_state", ())
            if state.get("dims") and all(isinstance(d, dict) for d in state["dims"])
        ]
        for bounds in borrowed:
            if bounds == CONFLICTING_BOUNDS:
                continue
            names = {
                n.lower()
                for d in bounds
                for n in re.findall(r"[A-Za-z_]\w*", f"{d['lb']} {d['ub']}")
            }
            for name in sorted(names):
                if name in globals_:
                    continue
                if declares(record, name):
                    globals_[name] = f"{alias}.{pysafe(name)}"
                    continue
                for statement in record.get("use_statements", ()):
                    match = USE_STATEMENT.match(statement)
                    if not match or not match.group(2):
                        continue
                    items = {}
                    for item in match.group(2).split(","):
                        local, _, remote = (x.strip().lower() for x in item.partition("=>"))
                        items[local] = remote or local
                    if name not in items:
                        continue
                    module = match.group(1).lower()
                    remote = items[name]
                    if module in by_module:
                        home_alias = by_module[module][0]
                        if remote.upper() in defined[module]:
                            remote = remote.upper()
                    else:
                        home_alias = f"_{module}"
                        line = f"import {module}_numpy as {home_alias}"
                        if line not in imports:
                            imports.append(line)
                    globals_[name] = f"{home_alias}.{pysafe(remote)}"
                    break
                else:
                    for other_alias, other in by_module.values():
                        if declares(other, name):
                            globals_[name] = f"{other_alias}.{pysafe(name)}"
                            break


def _aliases(companions: list[dict[str, Any]]) -> dict[int, str]:
    """What the emitted module imports each companion as.

    The pipeline's rule -- ``_<module>``, shortened to ``_<first three>`` past
    ten characters -- because a translation has to import its
    siblings under the names the pipeline's output uses or the two files
    disagree on every reference. The shortening collides
    (``micro_mg_utils`` and ``micro_mg2_0`` are both ``_mic``), which the
    pipeline does not notice because its companion lists are written by hand;
    a resolver that derives them has to, so a collision lengthens the prefix
    until it stops.
    """
    taken: dict[str, str] = {}
    chosen: dict[int, str] = {}
    for companion in companions:
        if companion.get("alias"):
            taken.setdefault(companion["alias"], "")
            continue
        module = _module_of(companion)
        length = 3 if len(module) > 10 else len(module)
        while length < len(module) and taken.get(f"_{module[:length]}", module) != module:
            length += 1
        alias = f"_{module[:length]}"
        taken.setdefault(alias, module)
        chosen[id(companion)] = alias
    return chosen


def _module_of(companion: dict[str, Any]) -> str:
    """The Fortran module a companion entry is about."""
    return str(companion.get("module") or companion["record"].get("module", "")).lower()


def _constants_over_refused(record: dict[str, Any], refused: dict[str, str]) -> dict[str, Any]:
    """The constants record with every parameter written over a refused
    use-imported name turned into a skip that names it.

    The frontend classified ``real(dp), parameter :: floor = 2 * safe_min``
    as an expression over a known name because ``safe_min`` is use-imported
    from a constants module; the resolver then could not spell ``safe_min``.
    Rendered, the line would be ``2 * None`` and the constants file would
    fail to import, taking every subprogram of the unit with it. Skipped, it
    is one more deferred entity, refused where it is read like the one it
    was written over. A record with nothing over a refused name is returned
    as it is.
    """
    if not refused:
        return record

    def _references(payload: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(payload, dict):
            if payload.get("t") in ("ref", "index"):
                found.add(str(payload.get("v", "")).lower())
            for key in ("args", "elements"):
                for item in payload.get(key) or ():
                    found |= _references(item)
        elif isinstance(payload, list):
            for item in payload:
                found |= _references(item)
        return found

    def _over(parameter: dict[str, Any]) -> dict[str, Any]:
        kind, payload = parameter.get("kind"), parameter.get("payload")
        names: set[str] = set()
        if kind == "ref":
            names = {str(payload).lower()}
        elif kind in ("expr", "array"):
            names = _references(payload)
        hit = sorted(n for n in names if n in refused)
        if not hit:
            return parameter
        reason = "; ".join(f"use-imported {n} is deferred: {refused[n]}" for n in hit)
        return {**parameter, "kind": "skip", "payload": reason}

    return {
        **record,
        "module_parameters": [_over(p) for p in record.get("module_parameters", ())],
        "local_parameters": [_over(p) for p in record.get("local_parameters", ())],
    }


def _constants_over_resolved(
    record: dict[str, Any], use: dict[str, Any] | None, kind_map: dict[str, str]
) -> dict[str, Any]:
    """The constants record with every module parameter the frontend skipped
    over an unknown name classified again, now that the translate stage has
    resolved the unit's use-imported constants.

    FATES's ``gsmin0 = 101325.0_r8/(rgas_J_K_kmol * 293.15)*umol_per_kmol/rsmax0``
    reads two constants ``use FatesConstantsMod`` imports. A tree whose
    constants modules are named on the translate stage alone gives the
    frontend no way to know them, so the parameter was a ``# SKIPPED`` line
    and the first body to read ``GSMIN0`` raised ``NameError``. The names
    resolved here (with their declared kinds) are the ones the use-constants
    file defines and the constants file star-imports; the parameters are
    taken in declaration order, so one written over a re-classified one
    follows it. A name still unknown keeps the skip and its reason.
    """
    if not use:
        return record
    from recast.fortran.constants import Kinds, classify_init

    resolved: dict[str, str | None] = {}
    for entry in use.get("resolved") or ():
        if not entry.get("requested"):
            continue
        kind = entry.get("kind_dtype") or ("int" if entry.get("dtype") == "int" else None)
        resolved[str(entry["name"]).lower()] = kind
    parameters = list(record.get("module_parameters", ()))
    if not resolved or not any(
        p.get("kind") == "skip" and str(p.get("payload", "")).startswith("unknown name")
        for p in parameters
    ):
        return record
    known = {str(p["name"]).lower() for p in parameters if p.get("kind") != "skip"}
    known |= set(resolved)
    dtypes: dict[str, str | None] = {**resolved}
    dtypes.update({str(p["name"]).lower(): p.get("dtype") for p in parameters})
    kinds_map = {str(k).lower(): v for k, v in kind_map.items()}
    out: list[dict[str, Any]] = []
    for parameter in parameters:
        name = str(parameter["name"]).lower()
        if (
            parameter.get("kind") == "skip"
            and str(parameter.get("payload", "")).startswith("unknown name")
            and parameter.get("init_expr")
            and parameter.get("base_type") in ("REAL", "INTEGER", "DOUBLE")
        ):
            info: dict[str, Any] = {}
            kind, payload = classify_init(
                str(parameter["init_expr"]),
                known,
                kinds=Kinds(kinds_map, dtypes, name, parameter.get("dtype")),
                info=info,
            )
            if kind != "skip":
                parameter = {**parameter, "kind": kind, "payload": payload}
                if info.get("storage"):
                    parameter["storage"] = info["storage"]
                known.add(name)
        out.append(parameter)
    return {**record, "module_parameters": out}


def _scaffolding_names() -> set[str]:
    """Every emitted name that is machinery rather than data.

    The runtime's definitions are read out of the runtime module itself
    rather than kept as a list, so a shim added there is scaffolding here
    without anyone remembering to say so twice.
    """
    import ast

    from recast.transform.numpy import runtime
    from recast.transform.numpy.vocabulary import (
        ELEMENTAL_ARRAY,
        ELEMENTAL_SCALAR,
        REDUCTIONS,
    )

    names = {"np", "math", "os", "_ext", "_RUNTIME", "_SIGNATURES", "range", "SystemExit"}
    # The emitter's own temporaries. ``_out`` holds a multi-output call's
    # tuple for one statement and is immediately unpacked -- the dataflow is
    # to the names it is unpacked *into*, and counting it made every such
    # block read and write a variable the Fortran has no counterpart for.
    # ``_g``/``_be``/``_lc``/``_le`` are the ``except ... as`` bindings of the
    # goto, block-exit and named-loop catchers; the exception classes are
    # already scaffolding because they are defined in the runtime, but the
    # names they are caught under are not defined anywhere a reader could
    # find them.
    # ``_aif`` holds an arithmetic IF's expression for its three-way test.
    # ``_rd``/``_rdv`` hold a READ's implied-DO values for the stores after
    # the statement (``_read_implied_do``): the dataflow is to the elements.
    names |= {"_out", "_g", "_be", "_lc", "_le", "_aif", "_rd", "_rdv"}
    # The backend spells some intrinsics as bare Python builtins -- abs, int,
    # max, len. They are its vocabulary, so it declares them; a verifier that
    # skipped builtin-looking names on its own would drop real dataflow on a
    # Fortran variable that happens to be called `sum`.
    for table in (ELEMENTAL_SCALAR, ELEMENTAL_ARRAY, REDUCTIONS):
        names |= {spelling for spelling in table.values() if "." not in spelling}
    for node in ast.parse(runtime.emit()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


class NumpyTranslation(Transform):
    """Rule-driven Fortran to NumPy, refusing what it cannot prove out."""

    name = "recast.translate.fortran-to-numpy"
    requires = ("interface", "constants", "effects")
    deterministic = True

    def __init__(self, *, deterministic: bool | None = None) -> None:
        """``deterministic=False`` is how a caller takes responsibility for a
        behaviour hook.

        The flag is read at plan time, off the plugin the recipe names, to
        decide whether the run needs a hard gate. A transform that claimed
        determinism and then consulted a model would slip past that rule, so
        this one refuses a ``deferred_handler`` unless it was constructed
        having said otherwise -- and the thing that constructs it that way is
        a Transform somebody wrote, registered, and declared
        ``deterministic = False`` on. See ``recast.transform.numpy.agentic``.
        """
        if deterministic is not None:
            self.deterministic = deterministic

    def applicable(self, unit: Unit, facts: Facts) -> bool:
        """A module or program this frontend could parse.

        Deliberately not "and it has procedures". A module of nothing but
        kind parameters is what half the libraries in the corpus put their
        working precision in, and skipping it emitted no file -- so every
        sibling that ``use``s it failed to import, which took whole cases
        down. The pipeline has no such condition: pointed at such a file it
        writes the module out, empty of subprograms and importable, and its
        parameters ride in the constants module beside it.
        """
        return (
            unit.kind in ("module", "program")
            and "parse_error" not in unit.attrs
            and bool(facts.interface)
        )

    def apply(self, unit: Unit, facts: Facts, config: dict[str, Any]) -> Candidate:
        _require_backend()
        from recast.fortran.interface import subprogram_key
        from recast.transform.numpy.constants import constants_module, use_constants_module
        from recast.transform.numpy.modules import Modules
        from recast.transform.numpy.subprograms import Subprograms
        from recast.transform.profiles import DEFAULT, PROFILES

        source = self._verified_source(unit, facts, config)
        # The operator's list wins where there is one; otherwise the frontend
        # resolved the unit's own ``use`` statements against the tree. A tree
        # nobody has mapped by hand is the common case, and its
        # translation refusing every sibling call was the corpus's largest
        # single finding.
        declared = config.get("companions")
        if declared is None:
            declared = facts.provenance.get("companions", [])
        records, remotes, companion_globals, companion_imports = companion_tables(declared)
        scopes = companion_scopes(declared)
        use = config.get("use_constants")
        # The map the generated module resolves use-imported names through is
        # derived from what resolve() was actually asked for -- the pipeline
        # wrote the same map to use_params.json.
        use_parameters = (
            {e["name"]: e["name"].upper() for e in use["resolved"] if e["requested"]} if use else {}
        )
        use_parameter_types = (
            {e["name"]: e["dtype"] for e in use["resolved"] if e["requested"] and e.get("dtype")}
            if use
            else {}
        )
        # The use-imported names the fold could not spell (a kind past
        # double, an initializer the compiler folded at a width this target
        # cannot): bound as refused in the table, refused where read, and a
        # module parameter of this unit written over one is refused with
        # them -- rendered, it would be arithmetic over ``None`` the moment
        # the constants file imported.
        use_parameter_refusals = dict(use.get("refused") or {}) if use else {}
        constants_record = _constants_over_refused(
            _constants_over_resolved(facts.constants, use, facts.interface.get("kind_map") or {}),
            use_parameter_refusals,
        )

        assembler = Subprograms(
            record=facts.interface,
            constants=constants_record,
            profile=PROFILES[config.get("profile", DEFAULT)],
            companions=records,
            use_parameters=use_parameters,
            use_parameter_types=use_parameter_types,
            use_parameter_refusals=use_parameter_refusals,
            companion_globals=companion_globals,
            companion_scopes=scopes,
            externals=facts.provenance.get("externals", {}),
            stub_procedures=frozenset(facts.interface.get("stub_procedures") or ()),
            stub_noops=frozenset(facts.interface.get("stub_noop_procedures") or ()),
            stub_loggers={
                str(k): (str(v[0]), str(v[1]))
                for k, v in (facts.interface.get("stub_log_procedures") or {}).items()
            },
            mpi_ranks=int(config.get("mpi_ranks") or 0),
            remotes=remotes,
            function_stubs=config.get("function_stubs", {}),
            statement_stubs=config.get("statement_stubs", {}),
            intrinsics=config.get("intrinsic_overrides", {}),
            runtime_imports=tuple(config.get("runtime_imports", ())),
            call_transforms=config.get("call_transforms", {}),
            function_transforms=config.get("function_transforms", {}),
            handle_producers=frozenset(config.get("handle_producers", ())),
            type_bound_procedures=frozenset(config.get("type_bound_procedures", ())),
            patches=config.get("patches", {}),
            poison_undefined=bool(config.get("poison_undefined", False)),
            poison_integers=bool(config.get("poison_integers", False)),
            lane_nests=bool(config.get("lane_nests", True)),
            log_writes=bool(config.get("log_writes", False)),
            compiled_externals=bool(config.get("compiled_externals", False)),
            vectorized_loops=dict(config.get("vectorized_loops") or {}),
            sequence_views=bool(config.get("sequence_views", False)),
            deferred_handler=self._handler(config),
        )
        module = facts.interface["module"]
        stem = config.get("constants_stem", f"{module}_constants")
        use_stem = config.get("use_constants_stem", f"{module}_use_constants")
        renderer = Modules(
            subprograms=assembler,
            constants_stem=stem,
            use_constants_stem=use_stem,
            externals_module=config.get("externals_module"),
            companion_imports=companion_imports,
            keep_unbound_stub_imports=bool(config.get("keep_unbound_stub_imports", False)),
        )

        text, report = renderer.render(source)
        # The module's own parameters may be spelled over the names its
        # use-constants file defines (the frontend classified them as known),
        # so the constants file imports that file first.
        extern = [(e["stem"], e["count"]) for e in config.get("extern_constants", [])]
        if use:
            extern.append((use_stem, sum(1 for e in use["resolved"] if e["requested"])))
        files: dict[Path, bytes] = {
            Path(f"{module}_numpy.py"): text.encode(),
            Path(f"{stem}.py"): constants_module(constants_record, extern=tuple(extern)).encode(),
        }
        if use:
            files[Path(f"{use_stem}.py")] = use_constants_module(
                use["resolved"], use["module_name"], refused=use_parameter_refusals
            ).encode()

        # Every import the header makes has to be answered by a file this
        # candidate carries: the gate stages a candidate's own files and
        # nothing else. The companions' translations go in first, so a
        # sibling that spells a file this module already carries loses to
        # the unit's own.
        bundled = self._bundle(declared, companion_imports, text, config)
        if bundled:
            files = {**bundled, **files}

        # Emitted name -> source name, per subprogram: the record the
        # read/write cross-check needs to undo the constant renames.
        # Producing it is part of this Transform's obligation, not an
        # internal detail (see ``names.as_protocol_table``).
        renames = {
            subprogram_key(record): assembler.floors(
                subprogram_key(record)
            ).names.as_protocol_table()
            for record in facts.interface["subprograms"]
        }
        # What this candidate computes with recast's own reference
        # implementation where the source called a library, and which
        # subprograms' numbers pass through it (#109). A reference that
        # builds from the same tree stands the same procedure in on its
        # side and the gate says so; one that replays a recording ran the
        # library, and the gate needs this to say which points were never
        # going to be the library's bits.
        stood_in = references.stood_in(
            [facts.interface, *records], facts.provenance.get("externals", {})
        )
        reaches = references.reaching([facts.interface, *records], set(stood_in))
        return Candidate(
            unit=unit.uid,
            transform=self.name,
            files=files,
            deferred=[
                f"{entry['subprogram']}/{entry['block']}: {entry['reason']}"
                for entry in report
                if entry["status"] == "agent_queue"
            ],
            notes={
                "blocks": report,
                # Stable, source-free coverage protocol for an outer
                # acceptance controller.  ``blocks`` remains the diagnostic
                # ledger; callers should not have to reverse-engineer that
                # transform-specific shape merely to prove which requested
                # subprograms this Candidate attempted.
                "coverage": {
                    "subprograms": sorted(
                        subprogram_key(record) for record in facts.interface["subprograms"]
                    )
                },
                "profile": assembler.profile.name,
                # Which siblings' translations ride along, for whoever reads
                # the candidate; the unit's own files are unaffected.
                **(
                    {
                        "bundled": sorted(
                            {
                                p.stem[: -len("_numpy")]
                                for p in bundled
                                if p.name.endswith("_numpy.py")
                            }
                        )
                    }
                    if bundled
                    else {}
                ),
                "source_digest": facts.provenance.get("digest"),
                # Type-bound calls on ``class(...)`` objects, resolved to the
                # declared type's implementation where the dynamic type
                # could have chosen an extension's: ``{subprogram:
                # {"obj%method": "module.procedure (...)"}}``, so the gate's
                # verdict is read against the choice this translation made.
                **({"dispatch": dispatch} if (dispatch := _dispatch_choices(report)) else {}),
                "companions": [c["alias"] for c in config.get("companions", [])],
                "renames": renames,
                "rwset": self._rwset_protocol(
                    unit, facts, report, renames, f"{module}_numpy.py", assembler
                ),
                **(
                    {
                        "references": {
                            "stood_in": {
                                name: sorted(s for s, via in reaches.items() if via == name)
                                for name in stood_in
                            }
                        }
                    }
                    if stood_in
                    else {}
                ),
            },
        )

    def _bundle(
        self,
        companions: list[dict[str, Any]],
        imports: tuple[str, ...],
        emitted: str,
        config: dict[str, Any],
    ) -> dict[Path, bytes]:
        """The companions' own translations, to carry in this candidate.

        The emitted header imports ``<sibling>_numpy`` for every companion the
        unit ``use``s, and ``differential.bitexact`` stages a candidate's own
        files and nothing else -- so a candidate that names a file it does not
        carry raises ``ModuleNotFoundError`` before a single number is
        compared. That is what a whole corpus case's siblings did: a kinds-only
        ``use types`` and a ``call stop_error`` are enough, and neither is a
        tree, an extension or a table away from being translatable. So the
        translation of each companion rides along, produced by this same
        Transform from the source the frontend resolved the ``use`` to.

        Two companions are left alone, and each for a reason:

        * one the operator declared with a ``module_py`` of its own, which
          says the sibling's translation is already deployed under that name
          -- the pipeline's arrangement, and not ours to overwrite;
        * one whose source this root does not hold, or which does not
          translate. Bundling is not the place to decide what that means: the
          import it would have answered is left unanswered and the gate fails
          the unit on it, saying which module was missing.

        ``bundle_companions: false`` turns it off for a caller that bundles on
        its own terms -- ``translate.tree``, which resolves the companions'
        use-constants and writes stand-ins beside them.
        """
        from recast.registry import REGISTRY

        if not companions or not config.get("bundle_companions", True):
            return {}
        # Only what the header ended up importing: a ``use`` that brought
        # nothing but a kind parameter binds no alias, its import is dropped,
        # and translating that sibling would put a file in the candidate
        # nothing reads.
        wanted = {
            module
            for module, line in zip(map(_module_of, companions), imports, strict=True)
            if f"\n{line}\n" in emitted
        }
        root = Path(config.get("root", ".")).resolve()
        seen: set[str] = set(config.get("_bundled") or ())
        files: dict[Path, bytes] = {}
        frontend: Any = None
        units: dict[str, Unit] = {}
        for companion in companions:
            module = _module_of(companion)
            if not module or module not in wanted or module in seen:
                continue
            if companion.get("module_py"):
                continue
            if not companion.get("source"):
                continue
            seen.add(module)
            if frontend is None:
                frontend = REGISTRY.get("frontend", config.get("frontend", "fortran"))()
                units = {u.uid: u for u in frontend.discover(root)}
            sibling = units.get(f"fortran:{module}")
            if sibling is None:
                continue
            own = {
                key: value
                for key, value in config.items()
                if key
                not in (
                    "companions",
                    "use_constants",
                    "constants_stem",
                    "use_constants_stem",
                    "extern_constants",
                )
            }
            try:
                inner = self.apply(
                    sibling, frontend.analyze(sibling, root), {**own, "_bundled": seen}
                )
            except Exception:  # noqa: S112 -- the gate reports the import left unanswered
                continue
            for path, blob in inner.files.items():
                files.setdefault(path, blob)
        return files

    def _rwset_protocol(
        self,
        unit: Unit,
        facts: Facts,
        report: list[dict[str, Any]],
        renames: dict[str, dict[str, str]],
        emitted_file: str,
        assembler: Any,
    ) -> dict[str, Any]:
        """What ``static.rwset`` needs to cross-check this candidate.

        Blocks pair the source's read/write sets (from ``Facts.effects``,
        which the frontend computed per block) with the emitted line spans
        this Transform produced for them. Deferred blocks are left out: a
        ``raise NotImplementedError`` is not a translation, and the gate's
        job is to judge translations. A block deferred *in place* -- one
        statement refused inside a translated construct -- is a translation
        and stays in, marked ``in_place`` so the gate knows to check it.
        """
        from recast.fortran.interface import emit_name
        from recast.transform.numpy.vocabulary import RESERVED, pysafe

        blocks = []
        for entry in report:
            if entry["status"] == "agent_queue" and not entry.get("in_place"):
                continue
            effects = facts.effects.get(f"{unit.uid}/{entry.get('key', entry['subprogram'])}", {})
            sets = next((b for b in effects.get("blocks", []) if b["id"] == entry["block"]), None)
            if sets is None:
                raise ConfigError(
                    f"Facts.effects carries no read/write sets for "
                    f"{entry['subprogram']}/{entry['block']}; the frontend and this "
                    "transform chunked the source differently, which the gate "
                    "cannot paper over"
                )
            blocks.append(
                {
                    "subprogram": entry["subprogram"],
                    "block": entry["block"],
                    "reads": sets["reads"],
                    "writes": sets["writes"],
                    "lines": entry["py_lines"],
                    # The source lines the block came from: the stable half
                    # of a waiver key (``sub/L<lo>-L<hi>``), since block
                    # numbers shift whenever the chunking does.
                    "source": list(entry["src_span"]),
                    # Names read only as arguments of a call a framework
                    # stub replaced: the source counts them, the stub drops
                    # them, and the gate is told which they were.
                    "dropped_reads": entry.get("dropped_reads") or [],
                    # Deferred in place: the span is a translation around
                    # a refused statement, checked although it is queued.
                    "in_place": bool(entry.get("in_place")),
                }
            )
        names: dict[str, str] = {}
        for table in renames.values():
            names.update(table)
        # A SAVEd local is emitted as module state ``<sub>__<local>``; on the
        # source side it is the local.
        names.update(getattr(assembler, "saved_names", {}))
        # ``use, intrinsic :: iso_fortran_env, only: stdout => output_unit``
        # reads ``stdout`` on the source side and ``_iso_fortran_env.
        # output_unit`` on this one. The alias rule below undoes exactly that
        # shape for a companion; an intrinsic namespace is the same shape and
        # is invisible here otherwise, because no import line announces it.
        for local, spelling in assembler.use_bindings.items():
            alias, _, attribute = spelling.partition(".")
            if alias in assembler.intrinsic_aliases and attribute:
                names.setdefault(attribute, local)
        return {
            "file": emitted_file,
            "blocks": blocks,
            "names": names,
            "procedures": sorted(
                {pysafe(record["name"]) for record in facts.interface["subprograms"]}
                # ...under the name the file defines them by as well: two hosts'
                # ``func`` come out as ``host__func``, and the bare name alone
                # left every call to one counted as a read of the callee.
                | {pysafe(emit_name(record)) for record in facts.interface["subprograms"]}
                # A procedure this module declares through an INTERFACE block
                # and defines nowhere binds like a module procedure and is
                # called by its own name; the reference build stubs it.
                | {
                    pysafe(declared["name"])
                    for declared in (facts.interface.get("interfaces") or {}).values()
                    if declared.get("kind") in ("subroutine", "function")
                }
                # The siblings' procedures too: `_wv.wv_sat_svp_water(t)` is a
                # call, and without these the alias rule would read it as data.
                # Under the spelling the sibling's file defines them by as
                # well: FATES's bound ``copy`` is ``_fatesc.copy_``, and the
                # bare name alone read the suffixed one back as data.
                | {remote.name for remote in assembler.remotes.values()}
                | {pysafe(remote.name) for remote in assembler.remotes.values()}
                # ... and the stubbed modules' (the frontend's list): a call to
                # a stand-in function is a call, not a read of its name.
                | {pysafe(name) for name in facts.interface.get("stub_procedures") or ()}
                # ... and a library procedure called bare, with no interface
                # anywhere (ELM's ``call dgbsv``), which recast's reference
                # implementation stands in for under that name.
                | set(
                    references.supported(
                        name
                        for record in facts.interface["subprograms"]
                        for name in record.get("external_calls") or ()
                    )
                )
            ),
            "aliases": sorted(
                {remote.alias for remote in assembler.remotes.values()}
                | set(assembler.intrinsic_aliases)
                # A stub module's alias too: ``_pftconmod.pftcon`` is a read
                # of ``pftcon``, and without the alias the check read ``_pftconmod``.
                | {line.rsplit(" as ", 1)[-1] for line in assembler.stub_imports}
                # ...and a companion reached only for its globals, whose alias
                # the emitter binds through ``companion_globals``.
                | {spelling.split(".")[0] for spelling in assembler.companion_globals.values()}
            ),
            "reserved": sorted(RESERVED),
            "scaffolding": sorted(
                _scaffolding_names()
                | {f"_make_{t}" for t in assembler.record.get("types", {})}
                | {
                    f"_make_{t}"
                    for companion in assembler.companions
                    for t in companion.get("types", {})
                }
            ),
        }

    def _handler(self, config: dict[str, Any]) -> Any:
        """The behaviour hook, if this instance is allowed to have one."""
        handler = config.get("deferred_handler")
        if handler is None:
            return None
        if self.deterministic:
            raise ConfigError(
                f"{self.name!r} was given a 'deferred_handler' while declaring "
                "deterministic = True. A handler runs during the translation and its "
                "answers vary, so the transform the recipe names has to be one that "
                "says so -- construct this with NumpyTranslation(deterministic=False) "
                "from a Transform of your own that declares it, or precompute the "
                "sites into config['patches'] instead."
            )
        if not callable(handler):
            raise ConfigError(
                f"'deferred_handler' is {type(handler).__name__}, not callable. A "
                "behaviour hook cannot come from a JSON config; it is supplied by a "
                "Transform in Python."
            )
        return handler

    @staticmethod
    def _verified_source(unit: Unit, facts: Facts, config: dict[str, Any]) -> Path:
        from recast.fortran._parse import digest

        root = Path(config.get("root", "."))
        named = facts.provenance.get("source") or (unit.sources[0] if unit.sources else None)
        if named is None:
            raise ConfigError(f"unit {unit.uid!r} carries no source path to translate")
        source = root / named
        if not source.is_file():
            raise ConfigError(f"unit {unit.uid!r} names {source}, which is not a file")
        analyzed = facts.provenance.get("digest")
        if analyzed and digest(source) != analyzed:
            raise ConfigError(
                f"{source} changed since analysis: its Facts describe digest "
                f"{analyzed[:12]}..., so this translation would carry provenance "
                "that quietly lies. Re-run analysis."
            )
        return source


def factory(**config: Any) -> NumpyTranslation:
    """The entry-point hook. Configuration arrives per-``apply``, not here:
    the tables are per-module, and a Transform instance is per-run."""
    del config
    return NumpyTranslation()


def _dispatch_choices(report: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """The block report's ``dispatch`` entries, gathered per subprogram."""
    choices: dict[str, dict[str, str]] = {}
    for entry in report:
        for call, target in (entry.get("dispatch") or {}).items():
            choices.setdefault(str(entry["subprogram"]), {})[call] = target
    return choices
