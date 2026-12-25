"""The module-state mirror: what the f2py reference exposes so the gate can
copy a sibling module's initialised storage into the candidate's stand-ins.

Neither f2py oracle exposes the variables of a sibling module: the plain one
hands f2py only the generated wrappers, the flat one hides every sibling in
a static library on purpose (``recast.oracle.flat``). A kernel that reads
tables an init routine of *another* module filled -- ``setcoef`` reading
``rrlw_wvn%totplnk`` after ``rrtmg_lw_ini`` -- therefore had no way to be
compared: the candidate's stand-in had no buffer, and if it had one nothing
could fill it with the reference's values.

Two additions to the wrapper file answer that, both generated from facts
the frontend already recorded:

* a **getter** per carried variable of every companion module without
  subprograms (``recast.fortran.state`` says which, at what shape) --
  ``use <module>, only: <var>``, an ``intent(out)`` dummy of the folded
  literal shape, ``out = var``;
* a **setup wrapper** for every ``setup`` entry that names a ``module``
  other than the unit's own: the routine's interface is read from the tree
  and wrapped like any unit subprogram, and the routine's file and ``use``
  closure are compiled into the reference.

The handle carries ``module_state`` (module -> variable -> getter) and
``setup_wrappers`` (``"module.name"`` -> wrapper) for ``differential.bitexact``
to read. Nothing here knows a model: a subprogram-less module is storage,
and storage is read back after initialisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from recast.errors import ConfigError
from recast.fortran.state import MIRRORED_DTYPES, Storage, file_kinds, storage_of, use_closure
from recast.model import Facts

__all__ = ["MirrorPlan", "mirror_plan", "pinned_state", "setup_modules"]

FORTRAN_TYPES = {
    "float64": "real(8)",
    "float32": "real(4)",
    "int32": "integer",
    "int64": "integer(8)",
    "bool": "logical",
}


@dataclass
class MirrorPlan:
    wrapper_text: str = ""
    wrapper_names: list[str] = field(default_factory=list)
    module_state: dict[str, dict[str, str]] = field(default_factory=dict)
    """module -> variable -> getter wrapper name."""
    setup_wrappers: dict[str, str] = field(default_factory=dict)
    """``"module.name"`` -> wrapper name."""
    state_setters: dict[str, str] = field(default_factory=dict)
    """``"module.variable"`` -> setter wrapper name, one per pinned variable
    of a ``setup`` entry's ``state``."""
    sources: list[Path] = field(default_factory=list)
    """Files to compile into the reference beyond the unit's own closure:
    every setup module and what it uses, dependencies first."""
    skipped: dict[str, str] = field(default_factory=dict)
    """``module.variable`` -> why no getter was written."""


def setup_modules(config: dict[str, Any], own_module: str) -> list[tuple[str, str]]:
    """``(module, subprogram)`` for every ``setup`` entry naming another module."""
    found: list[tuple[str, str]] = []
    for call in config.get("setup") or []:
        if not isinstance(call, dict):
            raise ConfigError("config['setup'] entries must be objects")
        module = str(call.get("module") or "").lower()
        name = str(call.get("subprogram") or "").lower()
        if module and module != own_module.lower() and name:
            found.append((module, name))
    return found


def pinned_state(config: dict[str, Any]) -> list[tuple[str, str, Any]]:
    """``(module, variable, value)`` for every variable a ``setup`` entry's
    ``state`` pins: ``{"module": "hydro_parameters", "state": {"gamma": 1.4}}``
    sets the variable to the value on both sides before the draw."""
    found: list[tuple[str, str, Any]] = []
    for call in config.get("setup") or []:
        if not isinstance(call, dict):
            raise ConfigError("config['setup'] entries must be objects")
        state = call.get("state")
        if state is None:
            continue
        module = str(call.get("module") or "").lower()
        if not module or not isinstance(state, dict):
            raise ConfigError("a setup entry's `state` needs a `module` and an object of values")
        for variable, value in state.items():
            found.append((module, str(variable).lower(), value))
    return found


def setup_sources(config: dict[str, Any], own_module: str, root: Path) -> list[Path]:
    """The files a reference must compile for the setup routines of other
    modules and the modules whose state is pinned: each module and its
    ``use`` closure, dependencies first, without duplicates."""
    from recast.fortran.state import _module_index

    index = _module_index(root)
    ordered: list[Path] = []
    named = [(m, n) for m, n in setup_modules(config, own_module)]
    named += [(m, "") for m, _v, _x in pinned_state(config) if m != own_module.lower()]
    for module, _name in named:
        path = index.get(module)
        if path is None:
            raise ConfigError(f"setup names module {module!r}, which no file under {root} defines")
        for dep in [*use_closure(path, root), path]:
            if dep.resolve() not in {p.resolve() for p in ordered}:
                ordered.append(dep)
    return ordered


FORTRAN_NAME_LIMIT = 63
"""The longest name gfortran accepts (Fortran 2003, 6.3.1.1)."""


def wrapper_name(prefix: str, module: str, variable: str) -> str:
    """``<prefix><module>__<variable>``, shortened deterministically when
    that exceeds the standard's name length (MFC's
    ``m_global_parameters_common.collision_temporal_resolution``): the
    head of the spelling plus a hash of the whole, still one name per
    variable and the same name on every build."""
    import hashlib

    name = f"{prefix}{module}__{variable}"
    if len(name) <= FORTRAN_NAME_LIMIT:
        return name
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"{name[: FORTRAN_NAME_LIMIT - 9]}_{digest}"


def _getter_lines(module: str, storage: Storage, prefix: str) -> tuple[list[str], dict[str, str]]:
    lines: list[str] = []
    getters: dict[str, str] = {}
    for var in storage.variables:
        if var.dtype not in MIRRORED_DTYPES:
            continue
        wrapper = wrapper_name(prefix, module, var.name)
        spelled = FORTRAN_TYPES[var.dtype]
        dims = f"({', '.join(str(n) for n in var.shape)})" if var.shape else ""
        lines += [
            f"subroutine {wrapper}(out)",
            f"  use {module}, only: {var.name}",
            "  implicit none",
            f"  {spelled}, intent(out) :: out{dims}",
            f"  out = {var.name}",
            f"end subroutine {wrapper}",
            "",
        ]
        getters[var.name] = wrapper
    return lines, getters


def _setter_lines(
    module: str, storage: Storage, pins: list[tuple[str, Any]]
) -> tuple[list[str], dict[str, str]]:
    """A setter per pinned variable: ``use <module>, only: <var>``, an
    ``intent(in)`` dummy at the declared shape, ``var = val``."""
    lines: list[str] = []
    setters: dict[str, str] = {}
    carried = storage.carried()
    for variable, _value in pins:
        var = carried.get(variable)
        if var is None:
            why = storage.skipped.get(variable, "no such variable")
            raise ConfigError(f"setup pins {module}.{variable}, which cannot be set: {why}")
        if var.dtype not in MIRRORED_DTYPES:
            raise ConfigError(f"setup pins {module}.{variable} of dtype {var.dtype}")
        wrapper = wrapper_name("set__", module, variable)
        spelled = FORTRAN_TYPES[var.dtype]
        dims = f"({', '.join(str(n) for n in var.shape)})" if var.shape else ""
        lines += [
            f"subroutine {wrapper}(val)",
            f"  use {module}, only: {variable}",
            "  implicit none",
            f"  {spelled}, intent(in) :: val{dims}",
            f"  {variable} = val",
            f"end subroutine {wrapper}",
            "",
        ]
        setters[f"{module}.{variable}"] = wrapper
    return lines, setters


def mirror_plan(
    facts: Facts,
    config: dict[str, Any],
    root: Path,
    *,
    companions: list[dict[str, Any]] | None = None,
) -> MirrorPlan:
    """The wrapper text, names and sources the mirror adds to a reference build.

    ``companions`` defaults to ``facts.provenance["companions"]``: the flat
    oracle hands its base facts with no companions (the library holds them)
    and passes the unit's own list through here instead.
    """
    from recast.fortran import interface
    from recast.oracle.f2py import wrappers_for

    plan = MirrorPlan()
    own = str(facts.interface.get("module", "")).lower()
    kinds = {str(k).lower(): str(v) for k, v in (config.get("kind_assumptions") or {}).items()}
    pieces: list[str] = []

    listed = facts.provenance.get("companions") if companions is None else companions
    # Every companion, and the unit's own module: a module with subprograms
    # is bundled as its translation on the candidate side, and that
    # translation holds the module's plain variables as storage too (a
    # namelist scalar, a table its init routine fills) -- what the
    # reference's init wrote there is copied the same way.
    modules = [str(c.get("module", "")).lower() for c in listed or []]
    if own and own not in modules:
        modules.append(own)
    for module in modules:
        if not module:
            continue
        try:
            storage = storage_of(module, root, kind_assumptions=kinds)
        except Exception as error:  # an unreadable sibling: no getters, said so
            plan.skipped[module] = f"{type(error).__name__}: {error}"[:200]
            continue
        if storage is None:
            continue
        lines, getters = _getter_lines(module, storage, "mirror__")
        for name, why in storage.skipped.items():
            plan.skipped[f"{module}.{name}"] = why
        if getters:
            pieces += lines
            plan.module_state[module] = getters
            plan.wrapper_names += list(getters.values())

    pins: dict[str, list[tuple[str, Any]]] = {}
    for module, variable, value in pinned_state(config):
        pins.setdefault(module, []).append((variable, value))
    for module, wanted in sorted(pins.items()):
        try:
            storage = storage_of(module, root, kind_assumptions=kinds, include_initialised=True)
        except Exception as error:
            raise ConfigError(f"setup pins {module}, which does not read: {error}") from error
        if storage is None:
            raise ConfigError(f"setup pins module {module!r}, which no file under {root} defines")
        lines, setters = _setter_lines(module, storage, wanted)
        pieces += lines
        plan.state_setters.update(setters)
        plan.wrapper_names += list(setters.values())

    if own:
        from recast.fortran.state import _module_index

        index = _module_index(root)
        for module, name in setup_modules(config, own):
            path = index.get(module)
            if path is None:
                raise ConfigError(
                    f"setup names module {module!r}, which no file under {root} defines"
                )
            # The routine's dummies are declared in kinds the tree defines
            # (``real(kind=rb)`` with ``rb => kind_rb`` from a kinds module):
            # read the record under the kind table its file sees.
            record = interface.extract(
                path, kind_assumptions=file_kinds(path, root, kinds), scope=module
            )
            if not any(s["name"] == name for s in record.get("subprograms", ())):
                raise ConfigError(f"setup names {module}.{name}, which {path.name} does not define")
            text, names = wrappers_for(record, [name], prefix=f"setup__{module}__")
            # The shared header line of the generated wrapper is already
            # in the main wrapper text; keep the subroutine alone.
            pieces += [ln for ln in text.splitlines() if not ln.startswith("! Machine-generated")]
            plan.setup_wrappers[f"{module}.{name}"] = names[0]
            plan.wrapper_names += names
        plan.sources = setup_sources(config, own, root)

    plan.wrapper_text = "\n".join(pieces) + ("\n" if pieces else "")
    return plan
