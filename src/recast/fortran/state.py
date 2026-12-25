"""The storage a module without subprograms declares, at its declared shapes.

A Fortran module with no ``contains`` is storage and nothing else: every
variable it declares is a SAVE'd object of a declared type and shape whose
value is whatever the program's initialisation put there -- a DATA statement,
an initialiser, or an init routine of another module writing through ``use``.
The translation of a unit that ``use``s such a module needs a buffer per
variable at the declared shape, and the differential gate needs the same
values in that buffer on both sides before the first draw. This module
answers the first question once, for both sides: what the variables are,
how large, what type, what a DATA statement put in them, and which of them
are the same storage under EQUIVALENCE. The NumPy stand-in renders the
answer; the f2py oracle writes a getter per variable from the same answer,
so the two sides agree on shape and type by construction.

An extent is folded from the module's own parameters and from every
parameter its ``use`` closure in the tree defines; an extent that does not
fold (an allocatable, ``dimension(n)`` over a run-time ``n``) leaves the
variable *skipped*, by name and reason, for the stand-in to keep refusing.
A DATA statement is folded when its objects are whole variables and its
values literals or named constants; anything else skips the variables it
names, and a variable with an initialiser on its declaration is left to the
constants resolver, which already renders those.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from recast.fortran._parse import f03, parse, walk
from recast.fortran.tree import MODULE_DEFINITION, sources

__all__ = ["StateVariable", "Storage", "file_kinds", "module_storage", "storage_of", "use_closure"]

USE_LINE = re.compile(r"^\s*use\b\s*(?:,\s*\w+\s*)?(?:::)?\s*(\w+)", re.IGNORECASE | re.MULTILINE)
INTRINSIC_MODULES = frozenset({"iso_fortran_env", "iso_c_binding", "ieee_arithmetic"})
EXTENT_TOKENS = re.compile(r"[A-Za-z_]\w*|\d+|[()+\-*/ ]")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")

MIRRORED_DTYPES = frozenset({"float64", "float32", "int32", "int64", "bool"})
"""What a getter can hand across f2py and a buffer can hold exactly."""


@dataclass(frozen=True)
class StateVariable:
    """One module variable at its declared layout."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    """Extents per axis, ``ub - lb + 1``; ``()`` for a scalar."""
    lower: tuple[int, ...]
    """Declared lower bound per axis."""
    values: tuple[Any, ...] | None = None
    """What a module-level DATA statement put there, column-major and
    complete; ``None`` for zero storage."""
    buffer: str | None = None
    """The EQUIVALENCE buffer this variable is a view on, or ``None``."""
    offset: int = 0
    """Element offset of this variable inside ``buffer``."""

    @property
    def size(self) -> int:
        n = 1
        for extent in self.shape:
            n *= extent
        return n


@dataclass
class Storage:
    module: str
    source: Path
    variables: list[StateVariable] = field(default_factory=list)
    buffers: dict[str, int] = field(default_factory=dict)
    """EQUIVALENCE buffer name -> its length in elements."""
    skipped: dict[str, str] = field(default_factory=dict)
    """Variable -> why it is not carried."""
    allocatables: dict[str, str] = field(default_factory=dict)
    """Allocatable array -> its dtype: no storage until the run allocates it,
    so not a buffer here (it is also in ``skipped``, for the mirror), but a
    name a stand-in holds unallocated for a recording to bind."""

    def carried(self) -> dict[str, StateVariable]:
        return {v.name: v for v in self.variables}


# --- the tree ----------------------------------------------------------------


def _module_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sources(root):
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for match in MODULE_DEFINITION.finditer(text):
            index.setdefault(match.group(1).lower(), path)
    return index


def use_closure(path: Path, root: Path) -> list[Path]:
    """The files defining what ``path`` uses, transitively, dependencies
    first; ``path`` itself is not included."""
    index = _module_index(root)
    ordered: list[Path] = []
    placed: set[str] = set()

    def place(name: str, stack: frozenset[str]) -> None:
        source = index.get(name)
        if source is None or name in placed or name in stack or name in INTRINSIC_MODULES:
            return
        for dep in USE_LINE.findall(source.read_text(errors="replace")):
            place(dep.lower(), stack | {name})
        placed.add(name)
        if source.resolve() != path.resolve() and source not in ordered:
            ordered.append(source)

    for dep in USE_LINE.findall(path.read_text(errors="replace")):
        place(dep.lower(), frozenset())
    return ordered


# --- folding -----------------------------------------------------------------


def _integer_value(name: str, files: list[Path], kinds: dict[str, str] | None) -> int | None:
    import functools

    from recast.fortran.expr import render
    from recast.fortran.tree import _evaluate
    from recast.fortran.use import UnresolvedConstant, resolve

    value = _evaluate(
        name, files, functools.partial(resolve, kind_assumptions=kinds), render, UnresolvedConstant
    )
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _fold_extent(text: str, env: dict[str, int | None]) -> int | None:
    """An integer from a declared bound: literals, the names ``env``
    values, and ``+ - * /`` with Fortran's truncating division."""
    text = text.strip()
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if "".join(EXTENT_TOKENS.findall(text)) != text:
        return None
    spelled = text
    for name in sorted(set(IDENTIFIER.findall(text)), key=len, reverse=True):
        value = env.get(name.lower())
        if value is None:
            return None
        spelled = re.sub(rf"\b{re.escape(name)}\b", f"({value})", spelled)
    spelled = spelled.replace("/", "//")
    if not re.fullmatch(r"[\d\s()+\-*/]+", spelled):
        return None
    try:
        folded = eval(spelled, {"__builtins__": {}}, {})  # noqa: S307 -- digits and operators only
    except Exception:
        return None
    return int(folded) if isinstance(folded, int) else None


def _literal(node: Any, env: dict[str, int | None], files: list[Path], kinds: Any) -> Any:
    """A DATA value: a literal, a signed literal, a logical, or a named
    integer constant. ``None`` for anything else."""
    if isinstance(node, f03.Int_Literal_Constant | f03.Signed_Int_Literal_Constant):
        return int(str(node.children[0]))
    if isinstance(node, f03.Real_Literal_Constant | f03.Signed_Real_Literal_Constant):
        text = str(node.children[0]).lower().replace("d", "e")
        if text.startswith(("+", "-")) or text[0].isdigit() or text[0] == ".":
            try:
                return float(text)
            except ValueError:
                return None
        return None
    if isinstance(node, f03.Logical_Literal_Constant):
        return str(node.children[0]).upper() == ".TRUE."
    if isinstance(node, f03.Level_2_Unary_Expr | f03.Level_2_Expr | f03.Add_Operand):
        # ``-1.0`` reaches here as a unary expression on some fparser builds.
        text = str(node).replace(" ", "")
        if re.fullmatch(r"[+-](?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?(?:_\w+)?", text):
            return float(text.split("_")[0].lower().replace("d", "e"))
        if re.fullmatch(r"[+-]\d+(?:_\w+)?", text):
            return int(text.split("_")[0])
        return None
    if isinstance(node, f03.Name):
        name = str(node).lower()
        if name in env and env[name] is not None:
            return env[name]
        return _integer_value(name, files, kinds)
    return None


def _data_values(
    mod_spec: Any,
    layout: dict[str, StateVariable],
    env: dict[str, int | None],
    files: list[Path],
    kinds: Any,
) -> tuple[dict[str, tuple[Any, ...]], dict[str, str]]:
    """Whole-variable DATA statements of the module folded to column-major
    value tuples; the variables of a statement this cannot fold, with why."""
    found: dict[str, tuple[Any, ...]] = {}
    refused: dict[str, str] = {}
    for statement in walk(mod_spec, f03.Data_Stmt):
        for group in walk(statement, f03.Data_Stmt_Set):
            objects, value_list = group.children
            names: list[str] = []
            reason: str | None = None
            for obj in getattr(objects, "children", None) or [objects]:
                if isinstance(obj, f03.Name):
                    names.append(str(obj).lower())
                else:
                    reason = f"DATA object {type(obj).__name__} is not a whole variable"
                    for inner in walk(obj, f03.Name):
                        names.append(str(inner).lower())
                        break
            values: list[Any] = []
            for item in getattr(value_list, "children", None) or [value_list]:
                if reason:
                    break
                repeat = 1
                node = item
                if isinstance(item, f03.Data_Stmt_Value):
                    count, node = item.children
                    if count is not None:
                        folded = _literal(count, env, files, kinds)
                        if not isinstance(folded, int):
                            reason = f"DATA repeat count {count} does not fold"
                            break
                        repeat = folded
                value = _literal(node, env, files, kinds)
                if value is None:
                    reason = f"DATA value {node} is not a literal or named constant"
                    break
                values.extend([value] * repeat)
            if reason is None:
                expected = sum(layout[n].size if n in layout else 1 for n in names)
                if any(n not in layout for n in names):
                    reason = "DATA names a variable whose shape does not fold"
                elif expected != len(values):
                    reason = f"DATA has {len(values)} values for {expected} elements"
            if reason is not None:
                for n in names:
                    refused[n] = reason
                continue
            at = 0
            for n in names:
                size = layout[n].size
                found[n] = tuple(values[at : at + size])
                at += size
    return found, refused


def _equivalence_sets(mod_spec: Any) -> list[list[tuple[str, list[str]]]]:
    """Each EQUIVALENCE set as ``[(name, [subscript texts]), ...]``."""
    out: list[list[tuple[str, list[str]]]] = []
    for statement in walk(mod_spec, f03.Equivalence_Stmt):
        for group in walk(statement, f03.Equivalence_Set):
            members: list[tuple[str, list[str]]] = []
            for obj in walk(group, f03.Part_Ref | f03.Name):
                if isinstance(obj, f03.Part_Ref):
                    name = str(obj.children[0]).lower()
                    subs = [str(s) for s in (obj.children[1].children or [])]
                    members.append((name, subs))
                elif isinstance(obj, f03.Name) and not any(
                    str(obj).lower() == m[0] for m in members
                ):
                    # A bare name in an equivalence set is its first element.
                    if not any(
                        obj is inner
                        for m in walk(group, f03.Part_Ref)
                        for inner in walk(m, f03.Name)
                    ):
                        members.append((str(obj).lower(), []))
            if len(members) >= 2:
                out.append(members)
    return out


def _linear_offset(
    var: StateVariable, subscripts: list[str], env: dict[str, int | None]
) -> int | None:
    """Column-major element offset of ``var(subscripts)`` from its first element."""
    if not subscripts:
        return 0
    if len(subscripts) != len(var.shape):
        return None
    offset = 0
    stride = 1
    for text, extent, lower in zip(subscripts, var.shape, var.lower, strict=True):
        index = _fold_extent(text, env)
        if index is None:
            return None
        offset += (index - lower) * stride
        stride *= extent
    return offset


# --- the layout --------------------------------------------------------------


def file_kinds(
    path: Path, root: Path, kind_assumptions: dict[str, str] | None = None
) -> dict[str, str]:
    """The kind table ``path`` sees: the assumed kinds, what its ``use``
    closure in the tree defines, and its own renames of those (``rb =>
    kind_rb``) -- read the way the constants resolver reads them."""
    from recast.fortran.use import _index

    kinds = {k.lower(): v for k, v in (kind_assumptions or {}).items()}
    files = [path, *use_closure(path, root)]
    try:
        _table, _origin, kinds_of, _declared = _index(files, kinds)
    except Exception:
        return kinds
    return {**kinds, **kinds_of.get(path, {})}


def module_storage(
    path: Path,
    root: Path,
    module: str | None = None,
    kind_assumptions: dict[str, str] | None = None,
    *,
    include_initialised: bool = False,
) -> Storage:
    """The storage layout of the module ``path`` defines (the first, or the
    one named).

    A module *with* subprograms is storage too -- its plain variables that
    the run sets (a namelist scalar, a table an init routine fills) -- but
    only what it exports is reachable from outside: a private variable is
    left out, said so in ``skipped``. ``include_initialised`` keeps the
    variables a declaration initialises (a namelist default) beside the
    zero ones, for a caller that writes rather than mirrors them.
    """
    from recast.fortran import interface

    kinds = {k.lower(): v for k, v in (kind_assumptions or {}).items()}
    record = interface.extract(path, kind_assumptions=kinds, scope=module) if module else None
    if record is None:
        record = interface.extract(path, kind_assumptions=kinds)
    name = str(record["module"]).lower()
    storage = Storage(module=name, source=path)
    public = {str(n).lower() for n in record.get("public") or ()}
    private = {str(n).lower() for n in record.get("private") or ()}
    default_private = bool(record.get("default_private"))
    files = [path, *use_closure(path, root)]
    # The kind table this file sees: its own kind parameters, the tree's, and
    # its renames of them (``rb => kind_rb``), so a ``real(kind=rb)`` here is
    # the width it is there.
    kind_map = {**record.get("kind_map", {}), **file_kinds(path, root, kinds)}

    env: dict[str, int | None] = {}

    def value_of(identifier: str) -> int | None:
        key = identifier.lower()
        if key not in env:
            env[key] = _integer_value(key, files, kinds)
        return env[key]

    layout: dict[str, StateVariable] = {}
    for entry in record.get("module_state", ()):
        var = str(entry["name"]).lower()
        if entry.get("init_expr") and not include_initialised:
            # Left to the constants resolver, which renders initialised
            # variables beside the parameters.
            continue
        if var in private or (default_private and var not in public):
            storage.skipped[var] = "private to its module"
            continue
        dtype = interface.dtype_of(entry.get("fortran_type"), entry.get("kind"), kind_map)
        if dtype not in MIRRORED_DTYPES and dtype != "str":
            storage.skipped[var] = f"dtype {dtype}"
            continue
        if entry.get("pointer"):
            storage.skipped[var] = "pointer"
            continue
        dims = entry.get("dims") or []
        shape: list[int] = []
        lower: list[int] = []
        reason: str | None = None
        for dim in dims:
            if dim.get("ub") is None:
                reason = "allocatable or assumed shape"
                break
            for token in IDENTIFIER.findall(f"{dim.get('lb') or '1'} {dim['ub']}"):
                value_of(token)
            lb = _fold_extent(str(dim.get("lb") or "1"), env)
            ub = _fold_extent(str(dim["ub"]), env)
            if lb is None or ub is None:
                reason = f"extent {dim.get('lb') or '1'}:{dim['ub']} does not fold"
                break
            shape.append(max(ub - lb + 1, 0))
            lower.append(lb)
        if reason is not None:
            storage.skipped[var] = reason
            if entry.get("allocatable") and dims and dtype != "str":
                storage.allocatables[var] = dtype
            continue
        layout[var] = StateVariable(var, dtype, tuple(shape), tuple(lower))

    mod_spec = _specification(path, name)
    if mod_spec is not None:
        data, refused = _data_values(mod_spec, layout, env, files, kinds)
        for var, why in refused.items():
            if var in layout:
                del layout[var]
                storage.skipped[var] = why
        for var, values in data.items():
            if var in layout:
                layout[var] = StateVariable(
                    var, layout[var].dtype, layout[var].shape, layout[var].lower, values
                )
        _apply_equivalence(_equivalence_sets(mod_spec), layout, env, storage)

    storage.variables = list(layout.values())
    return storage


def _specification(path: Path, module: str) -> Any:
    ast = parse(path)
    for mod in walk(ast, f03.Module):
        stmt = walk(mod, f03.Module_Stmt)
        if stmt and str(stmt[0].children[1]).lower() == module:
            return next((c for c in mod.children if isinstance(c, f03.Specification_Part)), None)
    return None


def _apply_equivalence(
    sets: list[list[tuple[str, list[str]]]],
    layout: dict[str, StateVariable],
    env: dict[str, int | None],
    storage: Storage,
) -> None:
    """Fold EQUIVALENCE sets into shared buffers: every member a view at an
    offset, so a write through one name is read through the other.

    A set whose member is not carried, whose members differ in dtype, or
    whose anchor subscripts do not fold takes its members out of the
    layout: sharing storage between two buffers cannot be spelled, and a
    stand-in that carried them as separate arrays would answer a read
    through the alias with zeros (RRTMG's ``ka``/``absa``).
    """
    # Union-find over names, with each member's offset relative to its root.
    parent: dict[str, str] = {}
    relative: dict[str, int] = {}

    def find(name: str) -> tuple[str, int]:
        if parent.get(name, name) == name:
            return name, 0
        root, shift = find(parent[name])
        parent[name] = root
        relative[name] = relative[name] + shift
        return root, relative[name]

    dropped: dict[str, str] = {}
    for members in sets:
        names = [m[0] for m in members]
        why: str | None = None
        if any(n not in layout for n in names):
            missing = [n for n in names if n not in layout]
            why = f"equivalenced with {', '.join(missing)}, which is not carried"
        elif len({layout[n].dtype for n in names}) != 1:
            why = "equivalence over different types"
        offsets: list[int] = []
        if why is None:
            for name, subs in members:
                at = _linear_offset(layout[name], subs, env)
                if at is None:
                    why = f"equivalence subscripts of {name} do not fold"
                    break
                offsets.append(at)
        if why is not None:
            for n in names:
                dropped[n] = why
            continue
        anchor, anchor_at = members[0][0], offsets[0]
        root_a, shift_a = find(anchor)
        for (name, _subs), at in zip(members[1:], offsets[1:], strict=True):
            root_b, shift_b = find(name)
            if root_a == root_b:
                continue
            # name's element `at` sits where anchor's element `anchor_at` sits:
            # start(name) - start(anchor) = anchor_at - at.
            parent[root_b] = root_a
            relative[root_b] = shift_a + (anchor_at - at) - shift_b
    for name, why in dropped.items():
        if name in layout:
            del layout[name]
            storage.skipped[name] = why
    groups: dict[str, list[tuple[str, int]]] = {}
    for name in list(layout):
        if name in parent or name in set(parent.values()):
            root, shift = find(name)
            groups.setdefault(root, []).append((name, shift))
    for root, views in groups.items():
        if len(views) < 2:
            continue
        base = min(shift for _n, shift in views)
        buffer = f"_equivalence_{root}"
        length = 0
        for name, shift in views:
            var = layout[name]
            offset = shift - base
            length = max(length, offset + var.size)
            layout[name] = StateVariable(
                var.name, var.dtype, var.shape, var.lower, var.values, buffer, offset
            )
        storage.buffers[buffer] = length


def storage_of(
    module: str,
    root: Path,
    kind_assumptions: dict[str, str] | None = None,
    *,
    include_initialised: bool = False,
) -> Storage | None:
    """The storage of the named module, or ``None`` when the tree does not
    define it."""
    path = _module_index(root).get(module.lower())
    if path is None:
        return None
    return module_storage(
        path,
        root,
        module=module.lower(),
        kind_assumptions=kind_assumptions,
        include_initialised=include_initialised,
    )
