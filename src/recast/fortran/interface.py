"""Interface extraction: signatures, dtypes, dims, module state, call graph.

Migrated from the source pipeline's ``pipeline/extract_interface.py``. The
analysis is unchanged; what changed is that the kind table is an argument
rather than a module global the command line reached in and mutated. A frontend
that answers differently depending on which CLI ran last is not cacheable, and
the ``Frontend`` contract requires ``analyze`` to be deterministic.

Nothing here writes. It reports what the source says, including where the
source is silent -- an argument whose intent is undeclared comes back as
``UNKNOWN`` rather than as a guess, because roughly a third of one corpus's dummy
arguments have no usable declared intent and pretending otherwise is how a
translation gets a plausible wrong answer.

The two exceptions are not guesses but readings of the body, and each says so
in ``intent_inferred``: a dummy the body only ever assigns to is ``OUT``, and
one it only ever reads -- never assigned, never a DO variable, never handed to
anything that could write it -- is ``IN``. Both are what the code does, not
what it probably meant, and a body that does anything else leaves the argument
``UNKNOWN``.

``intent_overrides`` is the one way a fact the source does not state may enter,
and it is deliberately narrow: it may fill an ``UNKNOWN`` in, never contradict a
declared intent, and the record keeps both what the source said and the fact
that a human supplied the rest. Someone reading the Facts can always tell the
two apart, which is the whole difference between an override and a guess.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from recast.errors import RecastError
from recast.fortran._parse import digest, f03, f08, parse, walk

INTENTS = frozenset({"IN", "OUT", "INOUT"})


class IntentConflict(RecastError):
    """An override contradicts an intent the source declares.

    Raised rather than resolved. If the two disagree, one of them is wrong, and
    which one is not a question analysis can answer -- silently preferring
    either would produce Facts nobody can check against the file.
    """


class UnknownOverride(RecastError):
    """An override names an argument its subprogram does not have.

    Almost always a typo, and a typo that is ignored is an override the
    operator believes is in force and is not.
    """


KIND_FN_RE = re.compile(
    r"selected_real_kind\s*\(\s*(?:p\s*=\s*)?(\d+)\s*(?:,\s*(?:r\s*=\s*)?(\d+))?", re.I
)
INT_KIND_FN_RE = re.compile(r"selected_int_kind\s*\(\s*(\d+)", re.I)
KIND_OF_RE = re.compile(r"^kind\(([^)]*)\)$", re.I)
INT_LITERAL_RE = re.compile(r"^[-+]?\d+$")
REAL_LITERAL_RE = re.compile(r"^[-+]?(\d+\.\d*|\.\d+|\d+)([de][-+]?\d+)?$")

EXTENDED_REAL_KINDS = frozenset({"float80", "float128"})
"""The dtypes a real kind wider than double resolves to: gfortran's kind 10
(``selected_real_kind(18)``) and kind 16 (``selected_real_kind(30)``). They
are names for a fact, not widths any target here computes in: an entity of
one is refused where it is used, never computed at double."""


UNCOMPUTED_REAL_KINDS = frozenset({"float80"})
"""The extended kinds no target here computes in: gfortran's kind 10, the x87
80-bit format. Kind 16 is IEEE binary128, which the NumPy translation carries
(numpy-quaddtype, the gfortran runtime's own intrinsics)."""


def wider_than_double(dtype: Any) -> bool:
    """Whether a dtype names a real kind past double precision."""
    return str(dtype) in EXTENDED_REAL_KINDS


ISO_FORTRAN_ENV_KINDS = {
    "real32": "float32",
    "real64": "float64",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
}
"""The named constants of the intrinsic ``iso_fortran_env`` module, which is
how most of the Fortran written since 2008 spells a kind. ``real128`` is
deliberately absent: numpy has no portable 128-bit float, so a translation
that took one for float64 would be the silent precision loss ``dtype_of``
exists to refuse.

A file that declares its own parameter of one of these names shadows the
intrinsic, so this table is consulted only after the file's own parameters
have been resolved."""


def node_span(node: Any) -> tuple[int | None, int | None]:
    """``(first_line, last_line)`` of a node, via its statement items."""
    lines: list[int] = []
    for n in walk(node):
        item = getattr(n, "item", None)
        if item is not None and getattr(item, "span", None):
            lines.extend(item.span)
    return (min(lines), max(lines)) if lines else (None, None)


def stmt_line(node: Any) -> int | None:
    return node_span(node)[0]


def names_in(node: Any) -> list[str]:
    """All identifier strings appearing under ``node`` (lowercased)."""
    return [str(n).lower() for n in walk(node, f03.Name)]


def dims_of(spec_node: Any) -> list[dict[str, Any]] | None:
    """Array-spec node -> ``[{"lb", "ub"}, ...]``.

    ``ub`` of ``None`` means deferred or assumed -- an allocatable, or a dummy
    declared ``(:)``. The distinction matters downstream: a deferred bound has
    to be recovered at call time, an explicit one can be emitted.
    """
    if spec_node is None:
        return None
    dims: list[dict[str, Any]] = []
    if isinstance(spec_node, f03.Assumed_Size_Spec):
        # ``x(*)`` and ``x(3,*)``. Taken here rather than in the loop below,
        # because fparser gives this node children -- the leading explicit
        # dimensions, and the last dimension's lower bound -- and descending
        # into them reads the assumed-size dimension as a pair of ``None``s
        # and reports a rank the declaration does not have. The ``*`` itself
        # is not a child: it is the node.
        leading, lower = spec_node.children
        if leading is not None:
            dims.extend(dims_of(leading) or [])
        # Marked, because an assumed-size ``ub`` of None is otherwise
        # indistinguishable from an assumed-shape one, and only the first
        # means the caller owns storage the callee cannot size.
        dims.append(
            {"lb": str(lower) if lower is not None else "1", "ub": None, "assumed_size": True}
        )
        return dims
    children = getattr(spec_node, "children", None)
    if children is None:
        children = [spec_node]
    for d in children:
        if isinstance(d, f03.Explicit_Shape_Spec):
            lb, ub = d.children
            dims.append({"lb": str(lb) if lb is not None else "1", "ub": str(ub)})
        elif isinstance(d, f03.Assumed_Shape_Spec):
            # ``tk(bounds%begc:, -nlevsno+1:)``: the shape is the caller's,
            # the lower bound is this declaration's, and a subscript shifts
            # by it.
            lower = d.children[0] if getattr(d, "children", None) else None
            dims.append({"lb": str(lower) if lower is not None else "1", "ub": None})
        elif isinstance(d, f03.Deferred_Shape_Spec):
            dims.append({"lb": "1", "ub": None})
        elif isinstance(d, f03.Assumed_Size_Spec):
            dims.extend(dims_of(d) or [])
        else:
            dims.append({"lb": "1", "ub": str(d)})
    return dims


INTRINSIC_KIND_MODULES = frozenset({"iso_fortran_env", "iso_c_binding"})
"""The intrinsic modules whose named constants are kinds."""

INTRINSIC_KINDS: dict[str, str] = {
    **ISO_FORTRAN_ENV_KINDS,
    "c_float": "float32",
    "c_double": "float64",
    "c_long_double": "float64",
    "c_int": "int32",
    "c_short": "int16",
    "c_long": "int64",
    "c_long_long": "int64",
    "c_size_t": "int64",
    "c_int32_t": "int32",
    "c_int64_t": "int64",
}
"""What a USE of an intrinsic kind module can bring in: ``iso_fortran_env``'s
names above, and ``iso_c_binding``'s C kinds. ``real128`` stays out for the
reason ``ISO_FORTRAN_ENV_KINDS`` gives."""


def kind_aliases_from_use(ast: Any, kind_dtypes: dict[str, str]) -> dict[str, str]:
    """Kind names made available by USE: the operator's table (``use
    kinds_mod, only: r8 => wp_r8``, or the bare names) and the standard
    intrinsic modules -- ``wp => real64``, ``only: real64``, or a bare ``use
    iso_fortran_env``, which brings every name in (the pipeline's #26)."""
    aliases: dict[str, str] = {}
    for use in walk(ast, f03.Use_Stmt):
        module = str(use.children[2]).lower() if len(use.children) > 2 else ""
        intrinsic = module in INTRINSIC_KIND_MODULES
        table = dict(kind_dtypes)
        if intrinsic:
            table.update(INTRINSIC_KINDS)
        for rename in walk(use, f03.Rename):
            local = str(rename.children[1]).lower()
            remote = str(rename.children[2]).lower()
            if remote in table:
                aliases[local] = table[remote]
        only = use.children[4] if len(use.children) > 4 else None
        if only is not None:
            for nm in walk(only, f03.Name):
                n = str(nm).lower()
                if n in table:
                    aliases.setdefault(n, table[n])
        elif intrinsic:
            for n, dtype in INTRINSIC_KINDS.items():
                aliases.setdefault(n, dtype)
        else:
            for nm in walk(use, f03.Name):
                n = str(nm).lower()
                if n in kind_dtypes:
                    aliases[n] = kind_dtypes[n]
    return aliases


def _kind_dtype(init: str, resolved: dict[str, str]) -> str | None:
    """One kind parameter's initializer -> a dtype, or ``None`` if it is not
    one this reads. ``init`` is already lowercased and stripped of spaces.

    Four spellings of the same fact, and the aliasing between them. Fortran
    lets a kind be named (``selected_real_kind(12)``), imported from
    ``iso_fortran_env`` (``real64``), taken from a literal (``kind(0.d0)``),
    or written as the bare kind number -- and one kind parameter is often
    just a shorter name for another, which is why ``resolved`` is consulted
    first and why the caller iterates.
    """
    if init in resolved:  # wp = slsqp_rk
        return resolved[init]
    m = KIND_FN_RE.search(init)
    if m:
        # gfortran's choice: single holds 6 digits and a range of 37,
        # double 15 and 307; ``selected_real_kind(15, 307)`` (CARMA, COSP)
        # names the range too and picks the same double. Past double it
        # picks the x87 extended kind (18 digits, 4931) and then the
        # binary128 one -- both wider than any real this engine computes
        # in, and named as such rather than folded to a double: a
        # ``real(qp)`` typed float64 would compute the double where the
        # Fortran carries thirty digits, and no gate would say so.
        precision = int(m.group(1))
        range_ = int(m.group(2)) if m.group(2) else None
        if precision <= 6 and (range_ or 0) <= 37:
            return "float32"
        if precision <= 15 and (range_ or 0) <= 307:
            return "float64"
        if precision <= 18 and (range_ or 0) <= 4931:
            return "float80"
        return "float128"
    m = INT_KIND_FN_RE.search(init)
    if m:
        # selected_int_kind(r) is decimal *range*; 9 is the most a 32-bit
        # integer holds.
        return "int64" if int(m.group(1)) > 9 else "int32"
    if init in ISO_FORTRAN_ENV_KINDS:
        return ISO_FORTRAN_ENV_KINDS[init]
    m = KIND_OF_RE.match(init)
    if m:
        literal = m.group(1)
        if INT_LITERAL_RE.match(literal):
            return "int32"  # kind(1) -- default integer
        if REAL_LITERAL_RE.match(literal):
            # kind(0.d0) is double, kind(1.0) is default real.
            return "float64" if "d" in literal else "float32"
        return None
    if init == "8":
        return "float64"
    if init == "4":
        return "float32"
    return None


def resolve_kind_map(
    module_params: list[dict[str, Any]], supplied: dict[str, str] | None = None
) -> dict[str, str]:
    """Map kind-parameter names (``r8``) to numpy dtype strings.

    Passes over the parameters until one changes nothing, because a kind
    parameter may be spelled in terms of another declared after it
    (``slsqp_rk = real64`` then ``wp = slsqp_rk``) and a single pass would
    leave the second unresolved -- which reaches the f2py wrapper as a dummy
    argument whose type it cannot spell, and the whole subprogram drops out
    of the bit-exact gate over a name.

    ``supplied`` are the kinds the module sees from outside -- its USEs and
    the operator's assumptions -- behind its own: Duo's timer declares
    ``trk = rk`` with ``rk`` from ``use accuracy``, and read against its own
    parameters alone ``real(trk)`` stayed ``UNKNOWN_REAL_KIND(trk)``.
    """
    resolved: dict[str, str] = {}
    pending = {
        p["name"]: (p.get("init_expr") or "").lower().replace(" ", "") for p in module_params
    }
    while pending:
        progressed = False
        for name, init in list(pending.items()):
            dtype = _kind_dtype(init, {**(supplied or {}), **resolved})
            if dtype is None:
                continue
            resolved[name] = dtype
            del pending[name]
            progressed = True
        if not progressed:
            break
    return resolved


def local_kind_aliases(decls: list[dict[str, Any]], kind_map: dict[str, str]) -> dict[str, str]:
    """The kind parameters a scope declares for itself, as ``{name: dtype}``.

    ``integer, parameter :: rk = r4`` names, for one routine, a kind the
    module (or the extension's assumptions) already placed; ``rk =
    selected_real_kind(12)`` places one outright. Read the same way the
    module's are (``resolve_kind_map``), against the enclosing map first, so
    a routine-local alias of a known kind is as known as the kind itself.
    Only a parameter whose initializer reads as a kind is taken, and one
    that is a bare number (``rk = 8``) only where a declaration of the scope
    spells it as a kind: ``n_max = 4`` beside ``real(rk)`` is a count, and
    stays one.
    """
    used_as_kind = {str(d["kind"]).lower() for d in decls if d.get("kind")}
    resolved: dict[str, str] = {}
    pending: dict[str, str] = {}
    for d in decls:
        if str(d.get("base_type") or "").upper() != "INTEGER" or "PARAMETER" not in d["attrs"]:
            continue
        for e in d["entities"]:
            init = e.get("init_expr")
            if not init or e.get("array_spec") or e.get("dims"):
                continue
            compact = str(init).lower().replace(" ", "")
            if compact.isdigit() and e["name"] not in used_as_kind:
                continue
            pending[e["name"]] = compact
    while pending:
        progressed = False
        for name, init in list(pending.items()):
            dtype = _kind_dtype(init, {**kind_map, **resolved})
            if dtype is None:
                continue
            resolved[name] = dtype
            del pending[name]
            progressed = True
        if not progressed:
            break
    return resolved


def dtype_of(base_type: str | None, kind: str | None, kind_map: dict[str, str]) -> str:
    """Fortran type + kind -> dtype name, or an ``UNKNOWN`` marker.

    Unresolved kinds come back as ``UNKNOWN_REAL_KIND(k)`` rather than
    defaulting to float64. A silently wrong precision is the one failure this
    stage can cause that no downstream gate would catch as a *type* error --
    it shows up much later as a tolerance failure nobody can explain.

    The kind map is read by base type: a name in it that resolved to an
    integer width is not an answer for a ``real``, and vice versa. Mixing them
    would let one bad parameter turn a float64 argument into an int64 one,
    which is the same silent corruption in a different direction.
    """
    bt = (base_type or "").upper()
    k = (kind or "").lower()
    if bt == "REAL":
        if kind_map.get(k, "").startswith("float"):
            return kind_map[k]
        if k in ("4", "8", ""):
            # The bare kind numbers are the language's own spelling of the
            # two widths (``real(4)`` / ``real(8)``), not a parameter of any
            # module: ``real(4)`` left as an unknown kind made every default-
            # real actual a wildcard between a ``_r4`` and a ``_r8`` specific.
            return "float64" if k == "8" else "float32"
        return f"UNKNOWN_REAL_KIND({k})"
    if bt == "INTEGER":
        if kind_map.get(k, "").startswith("int"):
            return kind_map[k]
        if k == "8":
            return "int64"
        # An unresolved integer kind still reports the default rather than an
        # UNKNOWN marker: this is where the pipeline stood, every integer in
        # the corpus so far is a 32-bit one, and turning the default into a
        # refusal is a change to make against evidence, not in passing.
        return "int32"  # gfortran default integer
    if bt == "LOGICAL":
        return "bool"
    if bt == "CHARACTER":
        return "str"
    if bt == "DOUBLE COMPLEX":
        return "complex128"
    if bt == "COMPLEX":
        # A complex is two reals of one kind, and its dtype follows that
        # kind: ``complex(kind = core_rknd)`` is two float64s. No kind is
        # the default complex, which is single like the default real.
        if kind_map.get(k, "") == "float64" or k == "8":
            return "complex128"
        if kind_map.get(k, "") == "float32" or k in ("4", ""):
            return "complex64"
        return f"UNKNOWN_COMPLEX_KIND({k})"
    if bt.startswith("DOUBLE"):
        # DOUBLE PRECISION is float64; DOUBLE COMPLEX was handled above and
        # reads as complex128, so what reaches here is a real double.
        return "float64"
    return f"UNKNOWN({bt})"


def parse_decl_stmt(decl: Any) -> dict[str, Any]:
    """Decompose a ``Type_Declaration_Stmt``.

    Returns base type, kind, collapsed ``INTENT``, attributes, and one entity
    record per declared name.
    """
    type_spec, attr_list, _entity_list = decl.children

    base_type: str | None = None
    kind: str | None = None
    if isinstance(type_spec, f03.Intrinsic_Type_Spec):
        base_type = str(type_spec.children[0])
        sel = type_spec.children[1]
        if sel is not None:
            for nm in walk(sel, (f03.Name, f03.Int_Literal_Constant)):
                kind = str(nm)
                break
            # character(len=*) -> kind stays None; the length is recorded apart
            if base_type.upper() == "CHARACTER":
                kind = None
    else:  # derived types etc.
        base_type = str(type_spec)

    intent: str | None = None
    attrs: list[str] = []
    attr_dims: list[dict[str, Any]] | None = None
    if attr_list is not None:
        for a in attr_list.children:
            if isinstance(a, f03.Intent_Attr_Spec):
                intent = str(a.children[1]).upper()
                attrs.append("INTENT")
            elif isinstance(a, f03.Dimension_Attr_Spec):
                attrs.append("DIMENSION:" + str(a.children[1]))
                # a DIMENSION attribute applies to every entity without its own
                attr_dims = dims_of(a.children[1])
            else:
                attrs.append(str(a).upper())

    entities: list[dict[str, Any]] = []
    for ent in walk(decl, f03.Entity_Decl):
        name_node, array_spec, char_len, init = ent.children
        entities.append(
            {
                "name": str(name_node).lower(),
                "array_spec": str(array_spec) if array_spec is not None else None,
                "dims": dims_of(array_spec) if array_spec is not None else attr_dims,
                "char_len": str(char_len) if char_len is not None else None,
                "init_expr": str(init.children[1]) if init is not None else None,
            }
        )

    return {
        "base_type": base_type,
        "kind": kind,
        "intent": intent,
        "attrs": attrs,
        "entities": entities,
        "char_len_spec": character_length_spec(base_type, type_spec),
        "line": stmt_line(decl),
    }


def character_length_spec(base_type: str | None, type_spec: Any) -> str | None:
    """The length a CHARACTER type spec declares, as source text, or ``None``.

    Shared by variable declarations and derived-type components: a
    ``character(len=8) :: nm`` component holds eight characters exactly as
    a variable does, and a length recorded for one but not the other left
    ``t%nm = 'ab'`` unfitted (FNP-D0021).
    """
    if not base_type or base_type.upper() != "CHARACTER":
        return None
    m = re.search(r"len\s*=\s*([^),]+)", str(type_spec), re.I)
    # ``character*8`` and ``character*(n)``, F77's spellings of the same
    # length; a ``character`` with no selector at all is length 1. Left
    # unrecorded, both read as "length unknown", and an assignment could
    # not be fitted to a length nobody knew.
    star = re.fullmatch(r"CHARACTER\s*\*\s*\(?\s*([^()]+?)\s*\)?", str(type_spec).strip(), re.I)
    if m:
        return m.group(1).strip()
    if star:
        return star.group(1).strip()
    if isinstance(type_spec, f03.Intrinsic_Type_Spec) and type_spec.children[1] is None:
        return "1"
    return None


def collect_decls(spec_part: Any) -> list[dict[str, Any]]:
    """Type declarations that belong to THIS scope: the direct children of
    the specification part.

    A declaration inside an ``interface`` block declares a dummy argument of
    somebody *else's* procedure. Walking the subtree picked those up too, and
    a module of nothing but abstract interfaces reported two dozen variables
    named ``x`` and ``f`` as its state, several of them twice -- and then
    subtracted a host's ``me`` from an internal function's host variables
    because a module "state" of that name existed. The pipeline's fix for
    its #7, relayed.
    """
    parts = spec_part if isinstance(spec_part, (list, tuple)) else [spec_part]
    return [
        parse_decl_stmt(child)
        for part in parts
        if part is not None
        for child in (part.children or [])
        if isinstance(child, f03.Type_Declaration_Stmt)
    ]


def dimension_stmt_shapes(spec_part: Any) -> dict[str, dict[str, Any]]:
    """``dimension a(10), b(0:n,3)`` -> ``{name: {"dims", "array_spec"}}``.

    The F77 standalone form, which says the shape of a name declared -- or
    not declared -- somewhere else. Nothing here read it, so such a name
    stayed a scalar, and a scalar with subscripts on the left of an ``=`` is
    exactly the shape of an old-style statement function: ``pm(i,i) = ...``
    became ``def pm(i, i)``, a duplicate-argument ``SyntaxError`` that takes
    the whole translated module down at import.
    """
    shapes: dict[str, dict[str, Any]] = {}
    for stmt in walk(spec_part, f03.Dimension_Stmt):
        # ``Dimension_Stmt.children`` is a one-tuple holding a list of plain
        # ``(Name, Array_Spec)`` pairs -- ordinary tuples, not nodes, so there
        # is no ``.children`` to descend into on the pair itself.
        for group in stmt.children:
            for entry in group or ():
                if not isinstance(entry, tuple) or len(entry) != 2:
                    continue
                name_node, spec_node = entry
                if spec_node is None:
                    continue
                shapes[str(name_node).lower()] = {
                    "dims": dims_of(spec_node),
                    "array_spec": str(spec_node),
                }
    return shapes


def procedure_declarations(spec_part: Any) -> dict[str, str | None]:
    """``procedure(func) :: fcn`` -> ``{"fcn": "func"}``.

    A dummy procedure is declared by a PROCEDURE statement rather than a type
    declaration, so nothing in ``collect_decls`` sees it and the argument was
    left with no type, no intent and no hint that it is callable at all. The
    value is the interface the declaration names -- an abstract interface of
    this file, usually -- or ``None`` for the typed forms (``procedure(real)``,
    ``procedure()``), which say the result type but not the argument list and
    so cannot be called from a translation.
    """
    declared: dict[str, str | None] = {}
    if spec_part is None:
        return declared
    for stmt in walk(spec_part, f03.Procedure_Declaration_Stmt):
        spec, _attrs, decl_list = (list(stmt.children) + [None] * 3)[:3]
        interface = str(spec).lower() if isinstance(spec, f03.Name) else None
        entities = getattr(decl_list, "children", None) or ([decl_list] if decl_list else [])
        for entity in entities:
            # ``fcn`` is a bare Name; ``fcn => null()`` is a Proc_Decl whose
            # first child is the name. Walking every Name below the list would
            # also collect the initializer's.
            head = entity.children[0] if isinstance(entity, f03.Proc_Decl) else entity
            if isinstance(head, f03.Name):
                declared[str(head).lower()] = interface
    return declared


def procedure_pointers(spec_part: Any) -> dict[str, str | None]:
    """``procedure(func), pointer :: fcn`` -> ``{"fcn": None}``, the intent
    the declaration states (``"IN"``, ...) or ``None``.

    A dummy procedure *pointer* is not the procedure it is associated with
    but the association: the body may pointer-assign it, and the actual
    (a pointer too) is left associated with what the body chose (F2018
    15.5.2.9). Only the declaration's own POINTER counts here."""
    pointers: dict[str, str | None] = {}
    if spec_part is None:
        return pointers
    for stmt in walk(spec_part, f03.Procedure_Declaration_Stmt):
        _spec, attrs, decl_list = (list(stmt.children) + [None] * 3)[:3]
        specs = list(getattr(attrs, "children", None) or ())
        if not any(str(s.children[0]).upper() == "POINTER" for s in specs):
            continue
        intent = next(
            (str(s.children[1]).upper() for s in specs if str(s.children[0]).upper() == "INTENT"),
            None,
        )
        entities = getattr(decl_list, "children", None) or ([decl_list] if decl_list else [])
        for entity in entities:
            head = entity.children[0] if isinstance(entity, f03.Proc_Decl) else entity
            if isinstance(head, f03.Name):
                pointers[str(head).lower()] = intent
    return pointers


def _pointer_assigned(execution: Any, name: str) -> bool:
    """Whether a statement of ``execution`` pointer-assigns (``name => p``)
    or nullifies ``name`` itself (not a component of it)."""
    for stmt in walk(execution or [], f03.Pointer_Assignment_Stmt):
        target = stmt.children[0]
        if isinstance(target, f03.Name) and str(target).lower() == name:
            return True
    for stmt in walk(execution or [], f03.Nullify_Stmt):
        if any(
            isinstance(item, f03.Name) and str(item).lower() == name
            for item in getattr(stmt.children[1], "children", None) or [stmt.children[1]]
        ):
            return True
    return False


def apply_dimension_stmts(
    entities: dict[str, dict[str, Any]], shapes: dict[str, dict[str, Any]]
) -> None:
    """Give a DIMENSION statement's shape to the entity it names.

    A shape only ever *fills in*: an entity that carries its own array spec
    keeps it, because a type declaration and a DIMENSION statement for the
    same name is a conflict the compiler rejects and not something to
    silently resolve. A name that appears in no type declaration at all --
    legal under implicit typing, which is how the F77 sources write it --
    gets a minimal record, so the later passes see an array rather than
    nothing.
    """
    for name, shape in shapes.items():
        entity = entities.get(name)
        if entity is None:
            entities[name] = {
                "fortran_type": None,
                "kind": None,
                "dtype": "UNDECLARED",
                "intent": None,
                "optional": False,
                "parameter": False,
                "array_spec": shape["array_spec"],
                "dims": shape["dims"],
                "char_len": None,
                "init_expr": None,
                "line": None,
            }
            continue
        if not entity.get("dims"):
            entity["dims"] = shape["dims"]
            entity["array_spec"] = entity.get("array_spec") or shape["array_spec"]


def opened_files(execution: Any, arg_names: list[str]) -> dict[str, str]:
    """Dummy arguments an OPEN in this body names as its ``FILE=``, and what
    the connection asks of the file: ``"existing"`` where any OPEN of it says
    ``STATUS='OLD'``, ``"created"`` otherwise.

    Which dummy is a path is not something a type can say -- ``character(len=*)
    :: filename`` and ``character(len=*) :: msg`` are declared identically, and
    only the body tells them apart. A consumer that has to *supply* one needs
    the distinction: a path the subprogram creates is a scratch name any caller
    may choose, and the file left at it is the subprogram's whole output where
    it has no output argument at all (``saveppm``); a path it opens
    ``STATUS='OLD'`` is a file that has to already hold something the caller
    did not write, which is not a value anything can draw.

    A dummy the ``FILE=`` names whole -- bare, or under a TRIM, which changes
    nothing about which file is meant -- is the path itself. One the
    ``FILE=`` only *uses* (``trim(name)//'.dat'``, ``prefix//name``, or a
    local the body first builds from it) is ``"built"``: the file lands at a
    name nobody handing the dummy a value chooses, so neither side of a
    comparison can be told where to look, and a drawn value would leave
    files named by the draw wherever the reference ran. That reading wins
    over ``"created"`` and loses to ``"existing"``.
    """
    if execution is None:
        return {}
    dummies = {name.lower() for name in arg_names}
    made_from = _locals_built_from(execution, dummies)
    found: dict[str, str] = {}
    for stmt in walk(execution, f03.Open_Stmt):
        specifiers = stmt.children[1]
        named = None
        built = False
        status = "unknown"
        for spec in specifiers.children if hasattr(specifiers, "children") else [specifiers]:
            keyword, value = spec.children
            key = str(keyword).upper() if keyword is not None else None
            if key == "FILE":
                named, built = _file_dummy(value, dummies, made_from)
            elif key == "STATUS":
                status = str(value).strip().strip("'\"").lower()
        if named is None:
            continue
        if status == "old" or found.get(named) == "existing":
            found[named] = "existing"
        elif built or found.get(named) == "built":
            found[named] = "built"
        else:
            found.setdefault(named, "created")
    return found


def _locals_built_from(execution: Any, dummies: set[str]) -> dict[str, str]:
    """Local names the body assigns from a dummy's value, to that dummy:
    ``fname = 'out_' // tag`` makes ``fname`` a name built from ``tag``, and
    so does a further ``path = trim(fname)``. Substring assignments into a
    name count as building it too."""
    built: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for assignment in walk(execution, f03.Assignment_Stmt):
            target, _, expression = assignment.children
            base = target
            while base is not None and not isinstance(base, f03.Name):
                base = next(iter(getattr(base, "children", None) or ()), None)
            if base is None:
                continue
            written = str(base).lower()
            if written in dummies or written in built:
                continue
            for name in walk(expression, f03.Name):
                source = str(name).lower()
                origin = source if source in dummies else built.get(source)
                if origin is not None:
                    built[written] = origin
                    changed = True
                    break
    return built


def _file_dummy(
    value: Any, dummies: set[str], made_from: dict[str, str]
) -> tuple[str | None, bool]:
    """The dummy a ``FILE=`` specifier names, and whether the name is only
    built from it: ``(name, False)`` for ``name`` or ``trim(name)``,
    ``(name, True)`` for any other expression a dummy appears in -- or a
    local built from one -- and ``(None, False)`` where none does."""
    text = str(value).strip().lower()
    if text in dummies:
        return text, False
    if isinstance(value, (f03.Intrinsic_Function_Reference, f03.Part_Ref)):
        head, arguments = value.children
        if str(head).lower() == "trim" and arguments is not None:
            items = list(getattr(arguments, "children", None) or [arguments])
            if len(items) == 1 and str(items[0]).strip().lower() in dummies:
                return str(items[0]).strip().lower(), False
    names = [str(name).lower() for name in walk(value, f03.Name)]
    if not names and isinstance(value, f03.Name):
        names = [text]
    for name in names:
        if name in dummies:
            return name, True
        if name in made_from:
            return made_from[name], True
    return None, False


def file_units(execution: Any) -> list[str]:
    """Local names an OPEN in this body connects to a named file.

    A WRITE to one of these puts records in a file the translation itself
    created, and for a subprogram whose only product is that file --
    ``saveppm`` takes an image and returns nothing -- the records *are* the
    translation. A WRITE to any other unit goes to a stream someone else
    connected: standard output, or a unit number the caller opened. Those are
    logs, and dropping them is the reading the emitter has always taken.
    """
    if execution is None:
        return []
    found: set[str] = set()
    for stmt in walk(execution, f03.Open_Stmt):
        specifiers = stmt.children[1]
        named = None
        has_file = False
        for at, spec in enumerate(
            specifiers.children if hasattr(specifiers, "children") else [specifiers]
        ):
            keyword, value = spec.children
            key = str(keyword).upper() if keyword is not None else None
            if key == "FILE":
                has_file = True
            elif key in ("UNIT", "NEWUNIT") or (key is None and at == 0):
                text = str(value).strip().lower()
                named = text if re.fullmatch(r"[a-z_]\w*", text) else None
        if has_file and named is not None:
            found.add(named)
    return sorted(found)


def output_writes(execution: Any, text_names: set[str]) -> bool:
    """Whether this body writes a record to a unit: a PRINT, or a WRITE whose
    unit is ``*``, a number or a variable that is not CHARACTER. A WRITE to a
    CHARACTER variable (``write(line_num, '(i6)') line``) is an internal
    write, a conversion that leaves no record anywhere, and does not count.

    A subroutine of a stubbed module that does nothing else (CISM's
    ``write_log``: its dummies all intent(in), its module's state only read)
    still puts a line in the program's log, which is benchmark output."""
    if execution is None:
        return False
    if any(True for _ in walk(execution, f03.Print_Stmt)):
        return True
    for stmt in walk(execution, f03.Write_Stmt):
        specifiers = stmt.children[0]
        for at, spec in enumerate(
            specifiers.children if hasattr(specifiers, "children") else [specifiers]
        ):
            keyword, value = spec.children if hasattr(spec, "children") else (None, spec)
            key = str(keyword).upper() if keyword is not None else None
            if key == "UNIT" or (key is None and at == 0):
                text = str(value).strip().lower()
                name = re.match(r"[a-z_]\w*", text)
                if name is None or name.group(0) not in text_names:
                    return True
                break
    return False


SHAPE_GUARD = re.compile(
    r"\Asize\(\s*(?P<arg>\w+)\s*(?:,\s*(?P<axis>\d+)\s*)?\)\s*/=\s*(?P<extent>.+)\Z",
    re.I | re.S,
)
"""``if (size(c,1) /= 5) call stop_error(...)``: the subject and the extent."""

SIZE_TERM = re.compile(r"size\(\s*(\w+)\s*(?:,\s*(\d+)\s*)?\)", re.I)

ARITHMETIC_ONLY = re.compile(r"\A[\d\s+\-*/()]*\Z")


def shape_guards(execution: Any, arg_names: list[str]) -> list[dict[str, Any]]:
    """What a body's own entry checks say the shapes of its dummies must be.

    ``if (size(c,1) /= 5) call stop_error("size(c,1) /= 5")`` is not a
    diagnostic aside: it is the declaration the language had no way to make.
    ``c(0:,:)`` is assumed-shape, so the interface says nothing about either
    extent, and the two lines under it say the first is five and the second
    is one less than the length of ``xi``. A consumer that has to *supply* a
    shape -- a differential harness drawing arguments -- has no other source
    for that, and every shape it invents is one this subprogram stops on
    before computing anything.

    Only the ``/=`` form, and only over dummy arguments: a guard that stops
    unless two things are equal is a statement that they are equal, where
    ``<``/``>`` bounds a range with no single answer in it, and an extent
    written in terms of a local says nothing a caller can act on. The extent
    is returned as text over ``size(name, axis)`` terms and integer
    arithmetic, which is as far as this can go without evaluating anything.
    """
    if execution is None:
        return []
    dummies = {name.lower() for name in arg_names}
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for statement in (*walk(execution, f03.If_Stmt), *walk(execution, f03.If_Then_Stmt)):
        condition = statement.children[0]
        match = SHAPE_GUARD.fullmatch(" ".join(str(condition).split()))
        if match is None:
            continue
        subject = match.group("arg").lower()
        axis = int(match.group("axis") or 1) - 1
        if subject not in dummies or axis < 0 or (subject, axis) in seen:
            continue
        extent = match.group("extent").strip()
        terms = SIZE_TERM.findall(extent)
        if any(term[0].lower() not in dummies for term in terms):
            continue
        spelled = SIZE_TERM.sub(
            lambda m: f"size({m.group(1).lower()},{int(m.group(2) or 1) - 1})", extent
        )
        if not ARITHMETIC_ONLY.fullmatch(SIZE_TERM.sub("0", spelled)):
            continue
        seen.add((subject, axis))
        found.append({"arg": subject, "axis": axis, "extent": spelled})
    return found


VALUE_GUARD_TERM = re.compile(
    r"\A(?P<arg>\w+)\s*(?:\(\s*\d+\s*\))?\s*(?P<op><=?|>=?)\s*(?P<bound>[+-]?\d+)\Z"
)
"""One side of ``if (bctype(1) < 1 .or. bctype(1) > 2) call stop_error(...)``."""


def value_guards(execution: Any, args: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What a body's own entry checks say the *values* of its dummies must be.

    ``if (bctype(1) < 1 .or. bctype(1) > 2) call stop_error("bctype /= 1 or 2")``
    is the counterpart of ``shape_guards``: not a diagnostic aside but the
    declaration the language had no way to make. ``bctype`` is a plain
    ``integer`` dummy, so nothing in the interface says it is a mode selector
    with two modes, and a harness drawing an integer from its own default
    range hits one of them once in sixteen tries -- which is how ``spline3pars``
    came out with no draw either side would take.

    Only integer dummies, and only a guard that bounds one from both sides:
    the pair reads as "this argument lies in [low, high]", which is a range a
    caller can act on, where a one-sided bound leaves the other end wherever
    the default had it and says nothing about the mode. The bounds are integer
    literals, so this evaluates nothing.

    And only the one-line ``if (...) call ...`` / ``stop`` form, where the
    body *refuses* the value. ``if (k < 1 .or. k > 4) k = 1`` is the opposite
    statement -- the subprogram takes any ``k`` and clamps it -- and reading
    it as a range would quietly narrow every draw to the branch that does
    nothing, which is a coverage loss no verdict would mention.
    """
    if execution is None:
        return []
    integers = {
        str(arg["name"]).lower() for arg in args if str(arg.get("dtype")) in ("int32", "int64")
    }
    refusals = (f03.Call_Stmt, f03.Stop_Stmt, f08.Error_Stop_Stmt, f03.Return_Stmt)
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for statement in walk(execution, f03.If_Stmt):
        if not isinstance(statement.children[1], refusals):
            continue
        text = " ".join(str(statement.children[0]).split())
        parts = re.split(r"\.or\.", text, flags=re.I)
        if len(parts) != 2:
            continue
        bounds: dict[str, int] = {}
        subject = ""
        for part in parts:
            match = VALUE_GUARD_TERM.fullmatch(part.strip())
            if match is None:
                break
            name = match.group("arg").lower()
            if subject and name != subject:
                break
            subject = name
            operator, bound = match.group("op"), int(match.group("bound"))
            if operator.startswith("<"):
                bounds["low"] = bound + (1 if operator == "<=" else 0)
            else:
                bounds["high"] = bound - (1 if operator == ">=" else 0)
        if subject not in integers or subject in seen or len(bounds) != 2:
            continue
        if bounds["low"] > bounds["high"]:
            continue
        seen.add(subject)
        found.append({"arg": subject, "low": bounds["low"], "high": bounds["high"]})
    return found


def sub_name_of(sub: Any) -> str:
    """Lowercased name of a subprogram node."""
    stmt = walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0]
    return str(stmt.children[1]).lower()


def normalize_overrides(table: dict[str, Any] | None) -> dict[str, dict[str, str]]:
    """``{subprogram: {arg: INTENT}}``, lowercased, validated, metadata dropped.

    Keys beginning with ``_`` are notes about the table rather than entries in
    it -- the hand-maintained file this feature replaces carried its reasoning
    under ``_provenance``, and that is worth keeping next to the values it
    explains rather than in a sibling document nobody reads.
    """
    out: dict[str, dict[str, str]] = {}
    for sub_name, args in (table or {}).items():
        if sub_name.startswith("_"):
            continue
        if not isinstance(args, dict):
            raise UnknownOverride(
                f"intent overrides for {sub_name!r} must be a mapping of arg -> intent"
            )
        entries = {}
        for arg, intent in args.items():
            if str(intent).upper() not in INTENTS:
                raise UnknownOverride(
                    f"intent override {sub_name}.{arg} = {intent!r}; "
                    f"expected one of {sorted(INTENTS)}"
                )
            entries[arg.lower()] = str(intent).upper()
        out[sub_name.lower()] = entries
    return out


def apply_intent_override(arg: dict[str, Any], sub_name: str, override: str | None) -> None:
    """Fill an ``UNKNOWN`` intent in from an override, in place.

    An override may only supply what the source omitted. Contradicting a
    declared intent raises: the source and the operator disagree, and analysis
    is not the place that gets to decide which of them is right.

    When an override is applied the record grows two keys, so that a reader can
    still see what the file itself said:

    * ``intent_declared`` -- ``UNKNOWN``, what the source states
    * ``intent_override`` -- ``True``, meaning this value did not come from the
      source. Where it *did* come from is recorded once, in
      ``Facts.provenance``, rather than repeated on every argument.
    """
    if override is None:
        return
    declared = arg["intent"]
    if declared != "UNKNOWN":
        if declared != override:
            raise IntentConflict(
                f"{sub_name}.{arg['name']} is declared intent({declared.lower()}) "
                f"but an override says {override}; fix one of them"
            )
        return
    arg["intent"] = override
    arg["intent_declared"] = "UNKNOWN"
    arg["intent_override"] = True


_INT_LITERAL = re.compile(r"^[+-]?\d+(?:_\w+)?$")


def _fold_local_parameter_bounds(
    args: list[dict[str, Any]],
    result_dims: list[dict[str, Any]] | None,
    local_parameters: list[dict[str, Any]],
) -> dict[str, str]:
    """A dummy's bound that names a *local* integer parameter of the
    subprogram, folded to the parameter's literal value.

    CLUBB's ``w_term_ma_zt_lhs`` declares ``integer, parameter :: t_above =
    1, t_below = 2`` and then ``weights_zt2zm(ngrdcol, nzm, t_above:t_below)``.
    The name is the subprogram's own and reaches no consumer of the record:
    an f2py wrapper that spells it does not compile, and a sampler that
    reads it has no table for it. The value does reach every consumer, and
    it is the same array. Only a bare name with a literal integer
    initializer folds; an expression stays as written and is the wrapper's
    to refuse. Returns ``{"arg.bound": "name -> value"}`` for the record.
    """
    values: dict[str, str] = {}
    for parameter in local_parameters:
        init = str(parameter.get("init_expr") or "").strip()
        if parameter.get("dims") or not _INT_LITERAL.match(init):
            continue
        if str(parameter.get("dtype", "")).startswith("int"):
            values[str(parameter["name"]).lower()] = init.split("_")[0]
    folded: dict[str, str] = {}
    if not values:
        return folded
    targets: list[tuple[str, list[dict[str, Any]]]] = [
        (a["name"], a.get("dims") or []) for a in args
    ]
    if result_dims:
        targets.append(("<result>", result_dims))
    for owner, dims in targets:
        for axis, dim in enumerate(dims):
            for key in ("lb", "ub"):
                bound = dim.get(key)
                if bound is None:
                    continue
                text = str(bound).strip().lower()
                if text in values:
                    dim[key] = values[text]
                    folded[f"{owner}[{axis}].{key}"] = f"{text} -> {values[text]}"
                    continue
                # ``-nd:nd``: the parameter inside a signed bound. Substituted
                # and, when what is left is one integer, folded; a bound that
                # still names a parameter after that is recorded as unfolded,
                # so the wrapper's failure on it has a name (#32 row 6).
                named = [n for n in values if re.search(rf"\b{n}\b", text)]
                if not named:
                    continue
                substituted = text
                for n in named:
                    substituted = re.sub(rf"\b{n}\b", values[n], substituted)
                compact = substituted.replace(" ", "")
                if re.fullmatch(r"[+-]?\d+", compact):
                    dim[key] = compact.lstrip("+")
                    folded[f"{owner}[{axis}].{key}"] = f"{text} -> {dim[key]}"
                else:
                    folded[f"{owner}[{axis}].{key}"] = f"unfolded: {text}"
    return folded


_CONTROL_TRANSFERS = (
    f03.Return_Stmt,
    f03.Goto_Stmt,
    f03.Computed_Goto_Stmt,
    f03.Stop_Stmt,
    f08.Error_Stop_Stmt,
)
"""A statement that can leave a setter before its last assignment runs."""

_CONSTANT_LITERAL = re.compile(
    r"(?:[+-]?\d+(?:_\w+)?|\.true\.|\.false\.|"
    r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[ed][+-]?\d+)?(?:_\w+)?)",
    re.I,
)


def _constant_write(asgn: Any, rhs: Any) -> str | None:
    """The right-hand side of ``state = constant``, or ``None``.

    Constant means a bare name or a literal; the statement has to stand
    directly in the execution part -- not under an IF, a CASE, a loop or a
    WHERE, where whether it runs is the run's business. What the name
    denotes (a module parameter, or something else) is for ``extract`` to
    decide, which sees the module's parameters.
    """
    if not isinstance(getattr(asgn, "parent", None), f03.Execution_Part):
        return None
    if isinstance(rhs, f03.Name):
        return str(rhs).lower()
    literals = (f03.Int_Literal_Constant, f03.Real_Literal_Constant, f03.Logical_Literal_Constant)
    if isinstance(rhs, literals):
        return str(rhs).lower()
    return None


def extract_subprogram(
    sub: Any,
    kind_map: dict[str, str],
    module_state_names: set[str],
    module_sub_names: set[str],
    intent_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """One subroutine or function: args, locals, calls, module-state effects.

    ``intent_overrides`` maps this subprogram's argument names to ``IN``,
    ``OUT`` or ``INOUT``. See ``apply_intent_override``.
    """
    # An interface body (``Function_Body``) has the same shape as a
    # subprogram and arrives here from ``_interfaces``; a function's body
    # under ``isinstance(sub, Function_Subprogram)`` alone was read as a
    # subroutine, and ``walk`` found no ``Subroutine_Stmt`` to index.
    is_function = isinstance(sub, (f03.Function_Subprogram, f03.Function_Body))
    stmt_cls = f03.Function_Stmt if is_function else f03.Subroutine_Stmt
    stmt = walk(sub, stmt_cls)[0]

    prefix, name_node, dummy_args, suffix = (list(stmt.children) + [None] * 4)[:4]
    name = str(name_node).lower()

    prefixes: list[str] = []
    result_name = name
    if prefix is not None:
        prefixes = [str(p).upper() for p in walk(prefix, f03.Prefix_Spec)]
    if is_function and suffix is not None:
        res = walk(suffix, f03.Name)
        if res:
            result_name = str(res[0]).lower()

    arg_names = [str(a).lower() for a in walk(dummy_args, f03.Name)] if dummy_args else []
    kind = "function" if is_function else "subroutine"
    return _record_of(
        sub,
        name,
        kind,
        arg_names,
        result_name,
        prefixes,
        kind_map,
        module_state_names,
        module_sub_names,
        intent_overrides,
        prefix=prefix,
    )


def extract_program(
    prog: Any,
    name: str,
    kind_map: dict[str, str],
    module_state_names: set[str],
    module_sub_names: set[str],
) -> dict[str, Any]:
    """A main program's body as a subprogram record of kind ``program``: no
    dummies, no result, its declarations as locals, its calls as calls. The
    body has the shape of a subroutine's -- a specification part and an
    execution part -- and is read by the same code."""
    return _record_of(
        prog, name, "program", [], name, [], kind_map, module_state_names, module_sub_names, None
    )


def _record_of(
    sub: Any,
    name: str,
    kind: str,
    arg_names: list[str],
    result_name: str,
    prefixes: list[str],
    kind_map: dict[str, str],
    module_state_names: set[str],
    module_sub_names: set[str],
    intent_overrides: dict[str, str] | None,
    prefix: Any = None,
) -> dict[str, Any]:
    """The record of one scope with a subprogram's shape -- a subroutine, a
    function, an interface body, a program -- once its header is read."""
    is_function = kind == "function"

    # Every specification part, not the first: statement functions between
    # declaration blocks make fparser split one into several. ``walk`` takes
    # a list, so the readers below need no change.
    spec = [c for c in sub.children if isinstance(c, f03.Specification_Part)] or None
    decls = collect_decls(spec) if spec is not None else []

    # ``integer, parameter :: rk = r4`` inside the routine: a kind alias of
    # this scope, resolved before the declarations that spell ``real(rk)``
    # are typed. Left unresolved they came back ``UNKNOWN_REAL_KIND(rk)``,
    # and every consumer downstream read that as a double -- for a routine
    # whose alias names the single kind, a silent widening (#97).
    local_kinds = local_kind_aliases(decls, kind_map)
    scope_kinds = {**kind_map, **local_kinds}

    ent_info: dict[str, dict[str, Any]] = {}
    local_parameters: list[dict[str, Any]] = []
    for d in decls:
        for e in d["entities"]:
            info = {
                "fortran_type": d["base_type"],
                "kind": d["kind"],
                "dtype": dtype_of(d["base_type"], d["kind"], scope_kinds),
                "intent": d["intent"],
                "optional": "OPTIONAL" in d["attrs"],
                "parameter": "PARAMETER" in d["attrs"],
                "allocatable": "ALLOCATABLE" in d["attrs"],
                "array_spec": e["array_spec"]
                or next(
                    (a.split(":", 1)[1] for a in d["attrs"] if a.startswith("DIMENSION:")), None
                ),
                "dims": e["dims"],
                "char_len": e["char_len"] or d["char_len_spec"],
                "init_expr": e["init_expr"],
                "line": d["line"],
                "save": "SAVE" in d["attrs"],
            }
            ent_info[e["name"]] = info
            if info["parameter"]:
                local_parameters.append(
                    {
                        "name": e["name"],
                        "dtype": info["dtype"],
                        "kind": info["kind"],
                        "dims": info.get("dims"),
                        "init_expr": e["init_expr"],
                        "line": d["line"],
                    }
                )
    # A standalone `dimension x(n)` says the shape of a name a type
    # declaration may not have mentioned at all. Applied after the loop
    # above, so an entity's own array spec still wins, and re-synced into
    # the parameter records the loop already appended.
    if spec is not None:
        apply_dimension_stmts(ent_info, dimension_stmt_shapes(spec))
        for parameter in local_parameters:
            parameter["dims"] = ent_info[parameter["name"]].get("dims")

    # separate-form `PARAMETER (NAME=expr, ...)` statements (F77 style)
    if spec is not None:
        for pstmt in walk(spec, f03.Parameter_Stmt):
            for pdef in walk(pstmt, f03.Named_Constant_Def):
                pname = str(pdef.children[0]).lower()
                declared = ent_info.get(pname)
                if declared is not None:
                    declared["parameter"] = True
                    declared["init_expr"] = str(pdef.children[1])
                    local_parameters.append(
                        {
                            "name": pname,
                            "dtype": declared["dtype"],
                            "dims": declared.get("dims"),
                            "init_expr": declared["init_expr"],
                            "line": declared["line"],
                        }
                    )

    # A procedure dummy is a callable, never an array, and reads like a
    # scalar declaration. Four spellings say so, and the fourth says it only
    # through use: F77 had no PROCEDURE, so `real(8) :: rad` for a dummy that
    # the body then calls as `rad(v)` is one. Without this the reference
    # falls through to the subscript rule and `f(a)` is emitted `f[a - 1]`.
    procedure_names: set[str] = set()
    if spec is not None:
        for pstmt in walk(spec, f03.Procedure_Declaration_Stmt):
            procedure_names.update(str(n).lower() for n in walk(pstmt.children[-1], f03.Name))
        for estmt in walk(spec, f03.External_Stmt):
            procedure_names.update(str(n).lower() for n in walk(estmt.children[-1], f03.Name))
    for d in decls:
        if "EXTERNAL" in d["attrs"]:
            procedure_names.update(e["name"] for e in d["entities"])
    execution = [c for c in sub.children if isinstance(c, f03.Execution_Part)] or None
    if execution is not None:
        for ref in walk(
            execution, (f03.Part_Ref, f03.Function_Reference, f03.Structure_Constructor)
        ):
            referenced = str(ref.children[0]).lower()
            found = ent_info.get(referenced)
            if (
                referenced in arg_names
                and found is not None
                and not found.get("dims")
                and found.get("dtype") != "str"
                and ref.children[1] is not None
            ):
                procedure_names.add(referenced)
    for procedure_name in procedure_names:
        info = ent_info.setdefault(
            procedure_name,
            {
                "fortran_type": None,
                "kind": None,
                "dtype": "UNDECLARED",
                "intent": None,
                "optional": False,
                "parameter": False,
                "array_spec": None,
                "dims": None,
                "char_len": None,
                "init_expr": None,
                "line": None,
            },
        )
        info["procedure"] = True
        info["fortran_type"] = "PROCEDURE"
        info["dtype"] = "PROCEDURE"
    dummy_procedures = procedure_declarations(spec)
    dummy_pointers = procedure_pointers(spec)

    paths = opened_files(execution, arg_names)
    args: list[dict[str, Any]] = []
    for pos, an in enumerate(arg_names):
        info = ent_info.get(an, {})
        arg = {
            "name": an,
            "position": pos,
            "fortran_type": info.get("fortran_type"),
            "kind": info.get("kind"),
            "dtype": info.get("dtype", "UNDECLARED"),
            "intent": info.get("intent") or "UNKNOWN",
            "optional": info.get("optional", False),
            "array_spec": info.get("array_spec"),
            "dims": info.get("dims"),
            "char_len": info.get("char_len"),
            "line": info.get("line"),
            # An ALLOCATABLE dummy is not the caller's storage: intent(out)
            # deallocates it on entry and the callee decides its extent, so
            # every consumer that reasons about who owns an out array has to
            # be able to tell it from an assumed-shape one, which is spelled
            # the same way here (deferred upper bounds).
            **({"allocatable": True} if info.get("allocatable") else {}),
            **({"procedure": True} if info.get("procedure") else {}),
            # A character dummy an OPEN in this body names as its FILE=, and
            # what that OPEN asks of the file (see ``opened_files``).
            **({"path": paths[an]} if an in paths else {}),
        }
        # A dummy procedure is not data: it carries the interface it was
        # declared with instead of a dtype, and every consumer that asks
        # "what does calling this mean" reads that name. ``procedure`` is its
        # dtype because every consumer of the record already switches on
        # that field, and a name declared PROCEDURE is passed in and never
        # assigned -- which is intent(in), stated by the declaration itself.
        # A dummy procedure POINTER is the exception: the body may
        # pointer-assign it, and one that does (``fcn => poten_morse``) with
        # no INTENT stated leaves the caller's pointer associated with its
        # choice -- an output, INOUT as the other inferred writes are.
        if an in dummy_procedures:
            arg["procedure"] = True
            arg["interface"] = dummy_procedures[an]
            arg["dtype"] = "PROCEDURE"
            arg["intent"] = "IN"
            if an in dummy_pointers:
                arg["pointer"] = True
                if dummy_pointers[an]:
                    arg["intent"] = dummy_pointers[an]
                elif _pointer_assigned(execution, an):
                    arg["intent"] = "INOUT"
                    arg["intent_inferred"] = "written"
        apply_intent_override(arg, name, (intent_overrides or {}).get(an))
        args.append(arg)

    unknown = sorted(set(intent_overrides or {}) - set(arg_names))
    if unknown:
        raise UnknownOverride(
            f"intent overrides for {name!r} name arguments it does not have: {unknown}"
        )

    result_dtype: str | None = None
    result_dims: list[dict[str, Any]] | None = None
    result_kind: str | None = None
    result_char_len: str | None = None
    if is_function:
        if result_name in ent_info:
            result_dtype = ent_info[result_name]["dtype"]
            result_dims = ent_info[result_name].get("dims")
            result_kind = ent_info[result_name].get("kind")
            result_char_len = ent_info[result_name].get("char_len")
        elif prefix is not None:  # type in the prefix: `real(r8) function f(...)`
            for t in walk(prefix, f03.Intrinsic_Type_Spec):
                k = None
                for nm in walk(t.children[1] or [], (f03.Name, f03.Int_Literal_Constant)):
                    k = str(nm)
                    break
                result_dtype = dtype_of(str(t.children[0]), k, scope_kinds)
                result_kind = k

    # A local keeps its value between calls where the scope SAVEs it: a
    # ``save a, b`` statement names it, a bare ``save`` names every local,
    # the ``save`` attribute, or an initializer (``integer :: n = 0`` is
    # implicitly saved). ``k``, ``recon``, ``scon`` of a routine whose
    # initialising call sets them are what its later calls read.
    save_all = False
    if spec is not None:
        for sstmt in walk(spec, f03.Save_Stmt):
            if sstmt.children[1] is None:
                save_all = True
            else:
                for nm in walk(sstmt.children[1], f03.Name):
                    if str(nm).lower() in ent_info:
                        ent_info[str(nm).lower()]["save"] = True
    # The internal procedures' bodies too: a host's local they store to by
    # host association is changed by the host's call as surely as by its own
    # statements.
    #
    # A parenthesized name is a function reference where it is a procedure
    # of the module or of the subprogram, or a name the scope declares
    # without dimensions (an F77 ``integer incf``): anything else is an
    # array element, whose subscripts are not stored to.
    functions = (
        set(module_sub_names)
        | {sub_name_of(f) for f in walk(sub, f03.Function_Subprogram)}
        | {n for n, i in ent_info.items() if not i.get("dims")}
    )
    data_named: set[str] = set()
    for part in sub.children:
        if isinstance(part, (f03.Specification_Part, f03.Execution_Part)):
            for objects in walk(part, f03.Data_Stmt_Object_List):
                data_named.update(str(r.children[0]).lower() for r in walk(objects, f03.Part_Ref))
                data_named.update(
                    str(item).lower() for item in objects.children if isinstance(item, f03.Name)
                )
    written, stored_through = _stored_names(
        [c for c in sub.children if not isinstance(c, f03.Specification_Part)], functions
    )
    locals_ = [
        {
            "name": n,
            "dtype": i["dtype"],
            # the KIND as spelled (``integer(kind=im) :: x``), None for the
            # default: a bit intrinsic's width is the declared kind's
            "kind": i.get("kind"),
            "array_spec": i["array_spec"],
            "dims": i.get("dims"),
            # ``character(len=80) :: line``: the length an A edit descriptor
            # reads, which is a fact about the local and not only about a dummy.
            "char_len": i.get("char_len"),
            # ``real(r8) :: x = -2._r8``: the declaration's value, which the
            # prologue emits instead of its UB-guard zero.
            "init_expr": i.get("init_expr"),
            # Whether the body may change it: a bound expression over a local
            # that moves is read once, where the array comes into being.
            "written": n in written,
            **(
                {"saved": True, "allocatable": bool(i.get("allocatable"))}
                if (save_all or i.get("save") or i.get("init_expr") is not None)
                and not i.get("procedure")
                else {}
            ),
            # Initialized by a DATA statement, which SAVEs it (F2018 8.6.7).
            **({"data": True} if n in data_named else {}),
        }
        for n, i in ent_info.items()
        if n not in arg_names and n != result_name and not i["parameter"]
    ]

    # Every execution part, for the same reason as ``spec`` above.
    exec_part = [c for c in sub.children if isinstance(c, f03.Execution_Part)] or None

    present_args: list[str] = []
    calls: list[str] = []
    outside: set[str] = set()
    state_read: set[str] = set()
    state_written: set[str] = set()
    # ``state = constant`` as a direct statement of the body, and the number
    # of assignments each state variable gets: the raw material of a
    # module's ``constant_state`` (see ``extract``).
    constant_candidates: dict[str, str | None] = {}
    assigned: dict[str, int] = {}
    other_written: set[str] = set()
    if exec_part is not None:
        for ref in walk(exec_part, (f03.Part_Ref, f03.Intrinsic_Function_Reference)):
            fn = str(ref.children[0]).lower()
            if fn == "present":
                for nm in walk(ref.children[1], f03.Name):
                    present_args.append(str(nm).lower())
            elif fn in module_sub_names:
                calls.append(fn)
        for call in walk(exec_part, f03.Call_Stmt):
            cn = str(call.children[0]).lower()
            if cn in module_sub_names:
                calls.append(cn)
            elif "%" not in cn:
                outside.add(cn)
        # An arg-less function reference is a bare Name in the expression, not a
        # Part_Ref, so the two forms have to be caught separately.
        used = set(names_in(exec_part))
        calls.extend(sorted((used & module_sub_names) - {name} - set(calls)))

        occurrences = Counter(n for n in names_in(exec_part) if n in module_state_names)
        top_level_assigned: dict[str, int] = {}
        for asgn in walk(exec_part, f03.Assignment_Stmt):
            lhs, _, rhs = asgn.children
            state_written |= set(names_in(lhs)) & module_state_names
            state_read |= set(names_in(rhs)) & module_state_names
            if isinstance(lhs, f03.Name) and str(lhs).lower() in module_state_names:
                target = str(lhs).lower()
                assigned[target] = assigned.get(target, 0) + 1
                if isinstance(getattr(asgn, "parent", None), f03.Execution_Part):
                    top_level_assigned[target] = top_level_assigned.get(target, 0) + 1
                value = _constant_write(asgn, rhs)
                # A name this subprogram declares -- a dummy, a local -- is
                # the caller's value, not a constant.
                if value is not None and (value in arg_names or value in ent_info):
                    value = None
                constant_candidates[target] = value
        # deallocate(X) is a write: Fortran sets the allocation status to
        # unallocated, and the translator maps that to ``X = None``
        for dealloc in walk(exec_part, f03.Deallocate_Stmt):
            state_written |= set(names_in(dealloc)) & module_state_names
            other_written |= set(names_in(dealloc)) & module_state_names
        # So is allocate(X): the name goes from unallocated to an array.
        for allocate in walk(exec_part, f03.Allocate_Stmt):
            for item in walk(allocate, f03.Allocation):
                target = str(item.children[0]).lower()
                if target in module_state_names:
                    state_written.add(target)
                    other_written.add(target)
        # Module state passed as a call actual may be written through an
        # intent(out) or intent(inout) dummy, and the callee's intents are
        # not in view here. Counted as written, which costs a name on the
        # ``global`` list if it turns out to be read-only and loses the
        # write to a local if it is not.
        for call in walk(exec_part, f03.Call_Stmt):
            if call.children[1] is not None:
                state_written |= set(names_in(call.children[1])) & module_state_names
                other_written |= set(names_in(call.children[1])) & module_state_names
        # A store to an ASSOCIATE name is a store to its selector's variable:
        # ``associate (t => g); t = t + 1`` writes the module's ``g``, which
        # the translation spells ``g`` and has to name on the ``global``
        # line, or the store makes it a function local.
        state_written |= stored_through & module_state_names
        other_written |= stored_through & module_state_names
        # So may module state passed to a function of this module: one that
        # writes a dummy hands it back beside its result, and the reference
        # rebinds the actual -- ``rr = rann(kk)``, ``n = int(1 + s*rann(kk))``
        # with ``kk`` the module's. Uncounted, the rebinding made ``kk`` a
        # local of the caller, unbound at its first read.
        for ref in walk(exec_part, (f03.Part_Ref, f03.Function_Reference)):
            if str(ref.children[0]).lower() in module_sub_names and ref.children[1] is not None:
                state_written |= set(names_in(ref.children[1])) & module_state_names
                other_written |= set(names_in(ref.children[1])) & module_state_names
        # reads in non-assignment contexts (if conditions, call arguments)
        state_read |= (used & module_state_names) - state_written
        # Overwritten: every occurrence is the target of a top-level
        # whole-variable assignment, so the body sets it unconditionally and
        # reads it nowhere -- not in a condition, not on a right-hand side,
        # not as a call actual. What the flat plan may call internal (#60).
        overwritten = sorted(
            name for name, count in occurrences.items() if top_level_assigned.get(name) == count
        )

        # Set first: the first top-level statement that names it assigns it
        # whole, from a right-hand side that does not read it -- the body
        # sets it before any read of its own (``is1b = is1%beg`` ahead of the
        # loops over is1b). A GOTO may jump over that assignment: nothing
        # after one counts. An ASSOCIATE block is unconditional, so its
        # statements are top level too, after its selectors (MARBL's ciso
        # compute sets c14_lambda_inv_sec inside one, then reads it).
        def top_level(statements: Any) -> Any:
            for stmt in statements:
                if isinstance(stmt, f03.Associate_Construct):
                    for inner in stmt.children:
                        if isinstance(inner, f03.Associate_Construct):
                            yield from top_level([inner])
                        elif not isinstance(inner, f03.End_Associate_Stmt):
                            yield inner
                else:
                    yield stmt

        # ``set_first_after``: the module procedures each such write follows
        # (called, or referenced as functions, in the statements before it or
        # on its right-hand side): only they can read the value the body found
        # (CISM's glissade_velo_higher_solve calls scale_input, then sets vol0,
        # then calls the load_vector_* that read it).
        set_first: list[str] = []
        set_first_after: dict[str, list[str]] = {}
        mentioned: set[str] = set()
        reached_before: set[str] = set()
        for stmt in top_level(c for part in exec_part for c in part.children):
            if walk(stmt, (f03.Goto_Stmt, f03.Computed_Goto_Stmt, f03.Arithmetic_If_Stmt)):
                break
            names = set(names_in(stmt)) & module_state_names
            reached_here = {
                str(node.children[0]).lower()
                for node in walk(stmt, (f03.Call_Stmt, f03.Part_Ref, f03.Function_Reference))
            } | set(names_in(stmt))
            reached_here &= module_sub_names
            if isinstance(stmt, f03.Assignment_Stmt) and isinstance(stmt.children[0], f03.Name):
                target = str(stmt.children[0]).lower()
                if target in names - mentioned and target not in set(names_in(stmt.children[2])):
                    set_first.append(target)
                    set_first_after[target] = sorted(reached_before | reached_here)
            mentioned |= names
            reached_before |= reached_here
        set_first.sort()
    else:
        overwritten = []
        set_first = []
        set_first_after = {}

    folded = _fold_local_parameter_bounds(args, result_dims, local_parameters)

    # Names this body reaches that this module does not define: a companion's
    # procedure, an intrinsic, a use-imported array read like a call. Written
    # generously on purpose -- every consumer intersects it with a set of its
    # own (which procedures a build leaves undefined, say), and a name missing
    # here is a reach nobody can see, while a name too many costs an
    # intersection that comes back empty.
    reached = {
        str(ref.children[0]).lower()
        for ref in walk(exec_part, f03.Part_Ref)
        if exec_part is not None
    }
    outside |= {
        candidate
        for candidate in reached
        if candidate not in module_sub_names
        and candidate not in ent_info
        and candidate not in arg_names
        and candidate != name
    }

    return {
        "name": name,
        "kind": kind,
        "prefixes": prefixes,
        "result": result_name if is_function else None,
        "result_dtype": result_dtype,
        "result_dims": result_dims,
        # the result's KIND as spelled (``integer(kind=im) :: temper``), None
        # for the default: a wrapper declares the result the original's way
        "result_kind": result_kind,
        # a CHARACTER result's length as declared (``character(len=256),
        # dimension(100) :: cosp_simulator``), None for any other
        "result_char_len": result_char_len,
        "line_span": list(node_span(sub)),
        # The first line of the execution part, where a statement placed
        # before it runs on entry (the recorder writes SAVEd locals there),
        # and the last line of the specification part it must follow.
        "exec_line": node_span(exec_part[0])[0] if exec_part else None,
        "spec_end": max((node_span(s)[1] or 0 for s in spec), default=0) if spec else 0,
        "args": args,
        # This scope's own USE statements (its specification part, not an
        # internal procedure's): a name they bind is this scope's, whatever
        # another scope of the module binds it to (RRTMG's taumol: each
        # internal taugbN uses its own rrlw_kgNN's ``absa``).
        "use_statements": [
            str(u) for s in spec or () for u in s.children if isinstance(u, f03.Use_Stmt)
        ],
        "folded_bounds": folded,
        "local_parameters": local_parameters,
        "locals": locals_,
        # The kind aliases this scope declares itself (``rk = r4``), for the
        # consumers that resolve a kind by name at a use site.
        "kind_map": local_kinds,
        "present_calls": sorted(set(present_args)),
        "calls": sorted({c for c in calls if c != name}),
        # What the body reaches outside this module (see above).
        "external_calls": sorted(outside - {name}),
        "module_state_read": sorted(state_read),
        "module_state_written": sorted(state_written),
        # Written unconditionally and never read here (see above).
        "module_state_overwritten": overwritten,
        # Written at the top level before any read here (see above).
        "module_state_set_first": set_first,
        # ... and the module procedures reached before each such write.
        "module_state_set_first_after": set_first_after,
        # ``{state: constant}`` for each state variable this body writes
        # exactly once, as ``state = constant`` at the top level of the body
        # (see ``_constant_write``), and never any other way.
        "module_state_constant_writes": {
            n: v
            for n, v in sorted(constant_candidates.items())
            if v is not None and assigned[n] == 1 and n not in other_written
        },
        # Unit variables an OPEN here connects to a file (see ``file_units``).
        "file_units": file_units(exec_part),
        # A record this body writes to a unit (see ``output_writes``).
        "output_writes": output_writes(
            exec_part,
            {str(a["name"]).lower() for a in args if a.get("dtype") == "str"}
            | {str(v["name"]).lower() for v in locals_ if v.get("dtype") == "str"},
        ),
        # What this body's own checks say its dummies' shapes must be
        # (see ``shape_guards``).
        "shape_guards": shape_guards(exec_part, arg_names),
        # ... and their values (see ``value_guards``).
        "value_guards": value_guards(exec_part, args),
    }


BARE_MODULE_SUFFIX = "_mod"
"""What a file of bare external subprograms is named as a unit: its stem
plus this, see ``bare_module_name``."""


def bare_module_name(path: Path) -> str:
    """The synthetic module a file of bare external subprograms is read as.

    A file whose program units are external subprograms -- no module, no
    program; F77-style libraries, a preprocessed ``#include`` of type
    macros above each routine -- has no name of its own in Fortran. The
    frontend gives it one, ``<stem>_mod``, and records its subprograms as
    the public procedures of that module: the recipe then translates it,
    emits ``<stem>_mod_numpy.py``, resolves calls into it from other files
    as companion calls, and the reference build compiles the file as it is
    and reaches its procedures as the externals they are. The suffix keeps
    the module apart from the procedure most such files define under their
    own stem (``dcosti.f90`` defines ``dcosti``). The file itself is never
    rewritten: the module is a view the frontend takes of it.
    """
    return f"{path.stem.lower().replace('_cpp', '')}{BARE_MODULE_SUFFIX}"


def scopes_in(ast: Any, path: Path) -> list[tuple[str, str, Any]]:
    """``(name, kind, node)`` for every program unit a file defines, in source
    order: each ``module`` (kind ``module``), ``submodule`` (``submodule``)
    and ``program`` (``program``). A file of bare subprograms has none and
    is one scope of kind ``file``, the whole tree, under the synthetic
    module name ``bare_module_name`` gives it.

    One file, several units: the synthetic slicing corpus puts a module and
    the program that uses it in one file, and a test tree puts two modules
    in one. Reading only the first left the rest unreachable -- a ``use``
    of the second module resolved to the file and came back with the
    first's record."""
    out: list[tuple[str, str, Any]] = []
    for mod in walk(ast, f03.Module):
        out.append((str(walk(mod, f03.Module_Stmt)[0].children[1]).lower(), "module", mod))
    for sub in walk(ast, f08.Submodule):
        out.append((str(walk(sub, f08.Submodule_Stmt)[0].children[1]).lower(), "submodule", sub))
    for prog in walk(ast, f03.Main_Program):
        stmts = walk(prog, f03.Program_Stmt)
        name = path.stem.lower().replace("_cpp", "")
        if stmts and stmts[0].children[1] is not None:
            name = str(stmts[0].children[1]).lower()
        out.append((name, "program", prog))
    if not out:
        out.append((bare_module_name(path), "file", ast))
    return out


def _scope_of(ast: Any, path: Path, name: str | None = None) -> tuple[str, Any, Any]:
    """``(module_name, specification_part, subprogram_scope)`` for one program
    unit of a source file: the one called ``name``, or the first when none
    is named (a file with one module, which is nearly every file).

    Handles the three shapes this frontend meets: a module, a main program, and
    a file of bare subprograms. The last two take their name from the file stem
    (``bare_module_name`` for the bare file) so that every Unit still has a
    stable ``uid``.
    """
    scopes = scopes_in(ast, path)
    chosen = scopes[0]
    if name is not None:
        chosen = next((sc for sc in scopes if sc[0] == name.lower()), None) or chosen
    scope_name, kind, node = chosen
    if kind == "file":
        return scope_name, None, ast
    spec = next((c for c in node.children if isinstance(c, f03.Specification_Part)), None)
    return scope_name, spec, node


def _only_names(statement: str) -> set[str]:
    """The local names a ``use ..., only:`` statement brings in."""
    match = re.search(r"only\s*:\s*(.*)$", statement, re.I | re.S)
    if not match:
        return set()
    return {
        item.split("=>", 1)[0].strip().lower() for item in match.group(1).split(",") if item.strip()
    }


def _component_allocate_bounds(scope: Any, visible: set[str]) -> dict[str, Any]:
    """Component -> the bounds an ``allocate (obj%comp(lb:ub, ...))`` in this
    module gave it, when a lower bound is not one.

    The same fact ``_module_allocate_bounds`` records for module state, for
    the components of a derived type: ``allocate (this%slatop(0:mxpft))`` in
    a type's init routine sets a lower bound the component's ``(:)`` does not
    carry, and every ``pftcon%slatop(itype)`` elsewhere then lands a slot off
    under the blanket one-based shift. A bound is usable only when a literal
    or a name every reader of the type can see; a lower bound that is an
    expression or a local of the allocating routine, or two allocations that
    disagree, leaves the component unrecorded and the declaration wins.
    Keyed by component name alone: which type ``this`` is would need the
    declaration table, and a module whose types share a component name with
    different bounds has not been seen.
    """
    found: dict[str, Any] = {}
    if scope is None:
        return found
    for allocation in walk(scope, f03.Allocation):
        target, shape = allocation.children[0], allocation.children[1]
        if not isinstance(target, f03.Data_Ref) or len(target.children) != 2:
            continue
        component = target.children[1]
        if isinstance(component, f03.Part_Ref):
            component = component.children[0]
        if not isinstance(component, f03.Name):
            continue
        name = str(component).lower()
        bounds: list[dict[str, str]] = []
        rebased = False
        unusable = False
        for spec in walk(shape, f03.Allocate_Shape_Spec):
            low, high = spec.children
            text = "1" if low is None else str(low).split("_")[0]
            # A literal, or a name every reader of the type can see, is a
            # bound every reference can shift by. A local of the allocating
            # routine (``begp``) is neither: that axis keeps the unit origin,
            # which is what every reference assumed before -- per axis,
            # because ``(begp:endp, 0:nlevmlcan)`` re-bases its second axis
            # whatever its first one is called.
            tokens = [t.lower() for t in re.findall(r"[A-Za-z_]\w*", text)]
            if text != "1" and any(t not in visible for t in tokens):
                text = "1"
            if text != "1":
                rebased = True
            bounds.append({"lb": text, "ub": str(high)})
        if not rebased:
            continue
        previous = found.get(name)
        if previous is not None and previous != bounds:
            unusable = True
        found[name] = CONFLICTING_BOUNDS if unusable else bounds
    return {k: v for k, v in found.items() if v != CONFLICTING_BOUNDS}


def _derived_types(
    mod_spec: Any, kind_map: dict[str, str], scope: Any = None, visible: set[str] | None = None
) -> dict[str, Any]:
    """``{type_name: {component: {dtype, dims, allocatable, pointer}}}``,
    plus ``allocated_dims`` on a component whose ALLOCATE re-bases it and
    ``init`` on one the type initializes by default."""
    types: dict[str, Any] = {}
    if mod_spec is None:
        return types
    allocated = _component_allocate_bounds(scope, visible or set())
    for td in walk(mod_spec, f03.Derived_Type_Def):
        tname = None
        for st in walk(td, f03.Derived_Type_Stmt):
            tname = str(st.children[1]).lower()
        comps: dict[str, Any] = {}
        for decl in walk(td, f03.Data_Component_Def_Stmt):
            tspec = decl.children[0]
            base = (
                str(tspec.children[0]) if isinstance(tspec, f03.Intrinsic_Type_Spec) else str(tspec)
            )
            kind = None
            if isinstance(tspec, f03.Intrinsic_Type_Spec) and tspec.children[1] is not None:
                for nm in walk(tspec.children[1], (f03.Name, f03.Int_Literal_Constant)):
                    kind = str(nm)
                    break
            attr_list = decl.children[1]
            attrs = [str(a).upper() for a in (attr_list.children if attr_list else [])]
            # ``real, dimension(4) :: edge`` says the same as ``real :: edge(4)``,
            # and a component that carries its shape on the attribute rather
            # than on the entity was reported as a scalar -- not a refusal, a
            # wrong answer, and one every reader of the record inherits.
            attr_dims = None
            for spec in walk(attr_list, f03.Dimension_Component_Attr_Spec):
                attr_dims = dims_of(spec.children[1])
            for ent in walk(decl, f03.Component_Decl):
                cname = str(ent.children[0]).lower()
                comps[cname] = {
                    "dtype": dtype_of(base, kind, kind_map),
                    # As spelled: an INTEGER kind nothing resolved still types
                    # as ``int32``, and a kind inquiry has to tell the two.
                    "kind": kind,
                    # The entity's own shape wins where it has one: Fortran
                    # lets ``dimension(4) :: a, b(7)`` give ``b`` a different
                    # one from the attribute's.
                    "dims": dims_of(ent.children[1]) or attr_dims,
                    "allocatable": "ALLOCATABLE" in attrs,
                    "pointer": "POINTER" in attrs,
                }
                length = ent.children[2]
                length_spec = character_length_spec(base, tspec)
                if length is not None or length_spec is not None:
                    comps[cname]["char_len"] = str(length) if length is not None else length_spec
                initialization = ent.children[3]
                if initialization is not None:
                    # The default initialization every object of the type
                    # starts with (``real(r8) :: tol = 1.0d-6``), as source
                    # text like a module variable's; ``=> null()`` is a
                    # pointer's. Without it the factory started ``tol`` at
                    # 0.0, where Fortran starts it at 1.0e-6 (FNP-D0030).
                    operator, value = initialization.children
                    comps[cname]["init"] = "null()" if operator == "=>" else str(value)
                if cname in allocated:
                    comps[cname]["allocated_dims"] = allocated[cname]
        if tname:
            types[tname] = comps
    return types


def _type_bindings(mod_spec: Any, mod_name: str) -> dict[str, Any]:
    """``{type_name: {"module", "extends", "bindings"}}`` for every derived
    type with a CONTAINS part, and for every ``extends`` type without one.

    A binding is what ``obj%name(...)`` means on an object of the type: a
    *specific* binding names the module procedure that runs and which of
    its dummies the object is passed as (``pass`` -- the first dummy unless
    ``pass(name)`` says otherwise -- or ``nopass``); a *generic* binding
    names the specific bindings the actuals choose between; a ``deferred``
    binding names an abstract interface and no procedure at all, so a call
    through it cannot be resolved without the dynamic type. The ``module``
    is where the procedures live, which is what a caller in another module
    needs in order to reach them; ``extends`` is the parent a binding may be
    inherited from. Finalizers and operator generics are not calls anyone
    spells and are left out.
    """
    table: dict[str, Any] = {}
    if mod_spec is None:
        return table
    for td in walk(mod_spec, f03.Derived_Type_Def):
        head = td.children[0]
        tname = str(head.children[1]).lower()
        parent = None
        for spec in walk(head, f03.Type_Attr_Spec):
            if str(spec.children[0]).upper() == "EXTENDS":
                parent = str(spec.children[1]).lower()
        bindings: dict[str, Any] = {}
        for part in walk(td, f03.Type_Bound_Procedure_Part):
            for statement in part.children:
                if isinstance(statement, f03.Specific_Binding):
                    interface_name, attrs, _, binding, procedure = statement.children
                    entry: dict[str, Any] = {
                        "procedure": str(procedure or binding).lower(),
                        "nopass": False,
                        "pass": None,
                    }
                    for attr in walk(attrs, (f03.Binding_Attr, f03.Binding_PASS_Arg_Name)):
                        spelled = str(attr).upper()
                        if spelled == "NOPASS":
                            entry["nopass"] = True
                        elif spelled == "DEFERRED":
                            entry["deferred"] = True
                        elif spelled.startswith("PASS"):
                            entry["pass"] = str(attr.children[1]).lower()
                    if interface_name is not None:
                        entry["deferred"] = True
                        entry["interface"] = str(interface_name).lower()
                        entry.pop("procedure")
                    bindings[str(binding).lower()] = entry
                elif isinstance(statement, f03.Generic_Binding):
                    generic = statement.children[1]
                    if not isinstance(generic, f03.Name):
                        continue  # ``assignment(=)`` / ``operator(+)``
                    bindings[str(generic).lower()] = {
                        "generic": [str(n).lower() for n in walk(statement.children[2], f03.Name)]
                    }
        if bindings or parent:
            table[tname] = {"module": mod_name, "extends": parent, "bindings": bindings}
    return table


def _public_types(mod_spec: Any, is_public: Callable[[str], bool]) -> list[str]:
    """The derived types the module exports, by name.

    ``type, public :: t`` and ``type, private :: t`` decide on the type
    statement itself; a type declaring neither follows the module's default
    and its ``public``/``private`` lists, the same way a subprogram does.
    """
    if mod_spec is None:
        return []
    exported: list[str] = []
    for statement in walk(mod_spec, f03.Derived_Type_Stmt):
        name = str(statement.children[1]).lower()
        attributes = [str(a).upper() for a in walk(statement.children[0], f03.Access_Spec)]
        if "PUBLIC" in attributes:
            exported.append(name)
        elif "PRIVATE" not in attributes and is_public(name):
            exported.append(name)
    return sorted(set(exported))


def _interfaces(
    mod_spec: Any,
    kind_map: dict[str, str],
    state_names: set[str],
    sub_names: set[str],
    subs: list[Any] | None = None,
) -> dict[str, Any]:
    """``{name: subprogram record}`` for the bodies of interface blocks.

    ``mod_spec`` is the module's specification part; ``subs`` are the
    subprogram nodes whose own specification parts are searched as well.

    An explicit interface for a procedure the module does not define -- the
    shape a procedure dummy has to have (``external :: func`` in a solver,
    ``interface / subroutine func(...)`` above it) -- and an ``abstract
    interface``, which says what calling a ``procedure(func) :: fcn`` dummy
    means: which arguments it takes, and which of them it writes. Without it
    a translation can only refuse the call, because it has no way to know
    that ``call fcn(n, x, fvec, iflag)`` writes ``fvec``. It is what a call
    through that dummy is bound against, and the record has the same shape
    as a subprogram's so the call renderer needs no second path.
    """
    interfaces: dict[str, Any] = {}
    blocks = list(walk(mod_spec, f03.Interface_Block)) if mod_spec is not None else []
    # A subprogram may declare an interface in its own specification part --
    # ``polyroots`` declares LAPACK's ``dgeev`` right where it calls it. The
    # declaration is as real as one at module level: it is what the compiler
    # checked the call against, what the reference build has to stub because
    # nothing defines it, and what the translation binds the call to. Left
    # uncollected, the call was refused as an unknown external and the build
    # linked against nothing of the name.
    for sub in subs or ():
        spec = next((c for c in sub.children if isinstance(c, f03.Specification_Part)), None)
        if spec is not None:
            blocks.extend(walk(spec, f03.Interface_Block))
    for ib in blocks:
        # ``interface gen`` names a generic: its specifics are procedures, see
        # _generics. ``abstract interface`` is spelled with the same slot.
        if any(
            st.children[0] is not None and str(st.children[0]).upper() != "ABSTRACT"
            for st in walk(ib, f03.Interface_Stmt)
        ):
            continue
        abstract = any(
            str(st.children[0]).upper() == "ABSTRACT" for st in walk(ib, f03.Interface_Stmt)
        )
        for body in walk(ib, (f03.Subroutine_Body, f03.Function_Body)):
            record = extract_subprogram(body, kind_map, state_names, sub_names)
            if not abstract:
                _bind_c(body, record)
            # The module's own declaration first; a subprogram's is not
            # allowed to redefine what the module already said.
            interfaces.setdefault(record["name"], record)
    return interfaces


_BIND_C = re.compile(r"\bBIND\s*\(\s*C\s*(?:,\s*NAME\s*=\s*(['\"])(.*?)\1\s*)?\)", re.I)


def _bind_c(body: Any, record: dict[str, Any]) -> None:
    """``record["bind_c"]``: the binding label of an interface body declared
    ``BIND(C)`` -- a C routine's symbol (``NAME=``, else the lowercase name,
    F2018 18.10.2) -- and ``value: True`` on each dummy with the VALUE
    attribute. Such a procedure has no Fortran body anywhere: what a call
    means is the interface alone."""
    stmt = next(iter(walk(body, (f03.Subroutine_Stmt, f03.Function_Stmt))), None)
    match = _BIND_C.search(str(stmt)) if stmt is not None else None
    if match is None:
        return
    record["bind_c"] = match.group(2).strip() if match.group(2) else str(record["name"]).lower()
    valued: set[str] = set()
    for decl in walk(body, f03.Type_Declaration_Stmt):
        attrs = decl.children[1]
        if attrs is None or not any(str(a).upper() == "VALUE" for a in attrs.children):
            continue
        valued |= {str(e.children[0]).lower() for e in walk(decl.children[2], f03.Entity_Decl)}
    for stmt in walk(body, f03.Value_Stmt):
        valued |= {str(n).lower() for n in walk(stmt, f03.Name)}
    for argument in record.get("args") or ():
        if str(argument["name"]).lower() in valued:
            argument["value"] = True


def _generics(mod_spec: Any) -> dict[str, list[str]]:
    """``{generic_name: [specific names]}`` from interface blocks.

    A named interface names its specifics one of two ways: a ``MODULE
    PROCEDURE``/``PROCEDURE`` statement that references them (fftpack's
    ``interface dct_t1 / procedure :: dcost``), or interface bodies that
    spell them out in full -- ``interface fftshift`` over the
    ``fftshift_crk``/``fftshift_rrk`` module functions, whose bodies stand
    for the specifics with no ``MODULE PROCEDURE`` line. Both make the
    specifics reachable only through the generic (they are otherwise
    private), so both belong here."""
    generics: dict[str, list[str]] = {}
    if mod_spec is None:
        return generics
    for ib in walk(mod_spec, f03.Interface_Block):
        gname = None
        for st in walk(ib, f03.Interface_Stmt):
            if st.children[0] is not None:
                gname = str(st.children[0]).lower()
        # ``interface`` (unnamed, explicit interfaces for external procedures)
        # and ``abstract interface`` are not generics: neither renames a
        # specific behind a public generic name.
        if gname is None or gname == "abstract":
            continue
        specs = [str(n).lower() for ps in walk(ib, f03.Procedure_Stmt) for n in walk(ps, f03.Name)]
        specs += [sub_name_of(body) for body in walk(ib, (f03.Subroutine_Body, f03.Function_Body))]
        if specs:
            generics[gname] = specs
    return generics


def submodule_parent(ast: Any) -> str | None:
    """The parent module of a ``submodule (parent[:ancestor]) name`` file,
    or ``None`` for anything else. The ancestor, when spelled, is a
    submodule of the same parent and is not what a synthetic USE names."""
    submodules = walk(ast, f08.Submodule)
    if not submodules:
        return None
    statement = walk(submodules[0], f08.Submodule_Stmt)[0]
    return str(walk(statement.children[0], f03.Name)[0]).lower()


_RECORDS: dict[tuple[Any, ...], dict[str, Any]] = {}


def extract(
    path: Path,
    *,
    kind_assumptions: dict[str, str] | None = None,
    intent_overrides: dict[str, Any] | None = None,
    buffer_out_arrays: str = "unsizable",
    scope: str | None = None,
    external_intents: dict[str, list[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    """Full interface record for one program unit of a Fortran source file:
    ``_extract`` below, cached on the file's content digest and every
    argument. The record is a pure function of those, and a run asks for
    the same file's record from several places -- the frontend for the unit
    and each companion, the flat planner for every type's module and every
    module whose state a call reaches, the constants lookup for every
    parameter's module -- so one extraction per revision is what a run pays.
    Callers share the returned record and do not write to it.
    """
    key = (
        str(path),
        digest(path),
        tuple(sorted((k.lower(), v) for k, v in (kind_assumptions or {}).items())),
        json.dumps(intent_overrides or {}, sort_keys=True, default=str),
        buffer_out_arrays,
        scope,
        json.dumps(external_intents or {}, sort_keys=True),
    )
    record = _RECORDS.get(key)
    if record is None:
        record = _RECORDS[key] = _extract(
            path,
            kind_assumptions=kind_assumptions,
            intent_overrides=intent_overrides,
            buffer_out_arrays=buffer_out_arrays,
            scope=scope,
            external_intents=external_intents,
        )
    return record


def _extract(
    path: Path,
    *,
    kind_assumptions: dict[str, str] | None = None,
    intent_overrides: dict[str, Any] | None = None,
    buffer_out_arrays: str = "unsizable",
    scope: str | None = None,
    external_intents: dict[str, list[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    """Full interface record for one program unit of a Fortran source file:
    the module, submodule or program called ``scope``, or the file's first
    when none is named. A ``program``'s body is recorded as a subprogram
    of kind ``program``, named after it, with no dummies.

    ``kind_assumptions`` names kind parameters this file use-imports from a
    module that is not being parsed (``{"r8": "float64"}``). The command-line
    ancestor of this function mutated a module global to do the same thing,
    which made the answer depend on invocation order.

    ``intent_overrides`` is ``{subprogram: {arg: "IN"|"OUT"|"INOUT"}}`` for
    dummy arguments the source declares no intent for. Subprograms this file
    does not define are ignored -- one table may cover a whole source tree --
    but an argument a named subprogram does not have is an error.

    ``external_intents`` maps procedures this file reaches by use association
    to their dummies as ``(name, intent)`` pairs, in position order, as the
    sibling's own record has them. A dummy of this file handed whole to one
    of their OUT/INOUT dummies is written, and one handed only to their IN
    dummies is read -- the rule a callee of this file settles already. A
    subprogram of this file of the same name wins.
    """
    ast = parse(path)
    overrides = normalize_overrides(intent_overrides)
    kind_dtypes = {k.lower(): v for k, v in (kind_assumptions or {}).items()}

    mod_name, mod_spec, sub_scope = _scope_of(ast, path, scope)

    module_parameters: list[dict[str, Any]] = []
    module_state: list[dict[str, Any]] = []
    if mod_spec is not None:
        # An interface body's dummies are declared inside the module's
        # specification part, and they are the interface's, not the module's:
        # ``subroutine func(p, x, val)`` in an ``interface`` block declares no
        # module variable ``x``, and a subprogram whose own dummy is ``x``
        # shadows nothing.
        within_interfaces = [node_span(ib) for ib in walk(mod_spec, f03.Interface_Block)]
        for d in collect_decls(mod_spec):
            if any(lo <= d["line"] <= hi for lo, hi in within_interfaces):
                continue
            for e in d["entities"]:
                rec = {
                    "name": e["name"],
                    "fortran_type": d["base_type"],
                    "kind": d["kind"],
                    "dims": e["dims"],
                    "init_expr": e["init_expr"],
                    "line": d["line"],
                    # A pointer array is tested with ``associated``, an
                    # allocatable with ``allocated``: an adapter that guards
                    # a module array before reading it has to know which
                    # (ELM's ``elm_varsur`` arrays are pointers).
                    "pointer": "POINTER" in d["attrs"],
                    # An allocatable scalar or array starts unallocated; an
                    # explicit-shape one is static storage from the start.
                    "allocatable": "ALLOCATABLE" in d["attrs"],
                }
                # The length a module CHARACTER variable is fitted to, as a
                # subprogram's own is (FNP-D0021); only CHARACTER carries one.
                if e["char_len"] or d["char_len_spec"]:
                    rec["char_len"] = e["char_len"] or d["char_len_spec"]
                if "PARAMETER" in d["attrs"]:
                    module_parameters.append(rec)
                else:
                    module_state.append(rec)

    if mod_spec is not None:
        by_name = {rec["name"]: rec for rec in module_parameters + module_state}
        shapes = dimension_stmt_shapes(mod_spec)
        apply_dimension_stmts(by_name, shapes)
        # A module-level DIMENSION for a name no declaration mentioned is
        # state, not a parameter: a PARAMETER has to be declared to have a
        # value, and this name has none.
        for added in shapes:
            if added not in {rec["name"] for rec in module_parameters + module_state}:
                record = by_name[added]
                record["name"] = added
                module_state.append(record)

    use_aliases = kind_aliases_from_use(ast, kind_dtypes)
    kind_map = resolve_kind_map(module_parameters, {**kind_dtypes, **use_aliases})
    for k, v in use_aliases.items():
        kind_map.setdefault(k, v)
    # A bare ``use kinds_mod`` names nothing, so the alias pass above sees no
    # local name to bind: every public entity of that module is visible here
    # under its own name. Supplied kinds therefore also stand under their own
    # names, behind anything this file declares itself.
    for k, v in kind_dtypes.items():
        kind_map.setdefault(k, v)
    for rec in module_parameters + module_state:
        rec["dtype"] = dtype_of(rec["fortran_type"], rec["kind"], kind_map)

    state_names = {s["name"] for s in module_state}
    visible = state_names | {p["name"] for p in module_parameters}
    allocated_bounds, allocate_conflicts = _module_allocate_bounds(sub_scope, state_names, visible)

    # Accessibility. A common convention is a bare `private` up top and an
    # explicit public list -- and a wrapper that `use`s a private symbol does
    # not compile, so who is public is a fact consumers genuinely need.
    public_names: list[str] = []
    private_names: list[str] = []
    default_private = False
    if mod_spec is not None:
        for acc in walk(mod_spec, f03.Access_Stmt):
            spec = str(acc.children[0]).upper()
            names = [str(n).lower() for n in walk(acc, f03.Name)]
            if spec == "PUBLIC":
                public_names.extend(names)
            elif names:
                private_names.extend(names)
            else:
                default_private = True
        # The attribute form: ``logical, public :: carbon_only`` (ELM's
        # elm_varctl, a bare ``private`` up top and every flag exported on
        # its own declaration), ``type, public :: t``. Under a default
        # private these are as public as a ``public ::`` line, and a state
        # variable counted private here is one no adapter sets.
        for declaration in walk(mod_spec, f03.Type_Declaration_Stmt):
            specs = {str(a).upper() for a in walk(declaration, f03.Access_Spec)}
            names = [str(e.children[0]).lower() for e in walk(declaration, f03.Entity_Decl)]
            if "PUBLIC" in specs:
                public_names.extend(names)
            elif "PRIVATE" in specs:
                private_names.extend(names)
        for derived in walk(mod_spec, f03.Derived_Type_Def):
            head = derived.children[0]
            specs = {str(a).upper() for a in walk(head, f03.Access_Spec)}
            if "PUBLIC" in specs:
                public_names.append(str(head.children[1]).lower())
            elif "PRIVATE" in specs:
                private_names.append(str(head.children[1]).lower())

    def is_public(name: str) -> bool:
        if default_private:
            return name in public_names
        return name not in private_names

    subs = walk(sub_scope, (f03.Subroutine_Subprogram, f03.Function_Subprogram))
    sub_names = {
        str(walk(s, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() for s in subs
    }
    subprograms = [
        extract_subprogram(s, kind_map, state_names, sub_names, overrides.get(sub_name_of(s)))
        for s in subs
    ]
    # Twice: a dummy's intent inferred in the first pass is what decides,
    # in the second, whether its callers' actuals were written or only read.
    for _ in range(2):
        _infer_write_only_intents(subs, subprograms)
        _infer_read_only_intents(subs, subprograms, sub_names, set(state_names), external_intents)
    _infer_domains(subs, subprograms)
    _infer_character_literals(subs, subprograms)
    _infer_handed_paths(subs, subprograms)
    # After the inference, not before: an intent this pass just gave a
    # dummy is one this rule has to see.
    _mark_buffer_out_arrays(subprograms, every=buffer_out_arrays == "all")
    buffer_convention = buffer_out_arrays
    # A component's allocate bound may spell a use-imported name -- CLM's
    # ``(begc:endc, -nlevsno+1:nlevgrnd)`` -- which every module that reads
    # the component imports the same way; those count as visible for it.
    imported = {n for u in walk(sub_scope, f03.Use_Stmt) for n in _only_names(str(u))}
    _host_associate(subs, subprograms, sub_names, state_names)
    if isinstance(sub_scope, f03.Main_Program):
        # After the passes that walk ``subs`` and ``subprograms`` side by
        # side: the program body has no node in ``subs``.
        subprograms.insert(
            0, extract_program(sub_scope, mod_name, kind_map, state_names, sub_names)
        )
    generics = _generics(mod_spec)
    # A specific of a public generic is reachable through the generic even
    # when the module keeps the specific itself private (CLUBB's banded
    # solvers: ``public :: tridiag_lu_solve`` over three private specifics).
    # It is gate-visible, and ``public_via`` says what to call it through.
    via = {
        specific: generic
        for generic, specifics in generics.items()
        if is_public(generic)
        for specific in specifics
    }
    for record in subprograms:
        # An internal procedure -- one under a subprogram's own CONTAINS --
        # is reachable from its host and from nowhere else: USE cannot name
        # it, so it is never part of the module's interface, however the
        # module's default access reads. Marking RRTMG's ``taugb1..16``
        # public put them on the oracle's ``use ... only:`` line, which
        # gfortran refuses, and the whole module lost its reference.
        record["public"] = is_public(record["name"]) and not record.get("host")
        if not record["public"] and record["name"] in via and not record.get("host"):
            record["public"] = True
            record["public_via"] = via[record["name"]]

    # Private state one public, argument-less setter writes to one constant
    # and nothing else writes: the run holds either the declaration's default
    # or that constant, and which one is whether it called the setter --
    # which an init routine's caller does before any physics runs (ELM's
    # ``root_moist_stress_method = moist_stress_clm_default`` in
    # ``init_root_moist_stress``, called from ``init_hydrology``). The
    # assumption recorded, not guessed: the plan says both adapters call the
    # setter first, as the run did; a recording taken before the run's
    # init would fail its gate with that line to point at. Consumers: the flat plan carries the
    # variable as left to the module and has both adapters call the setter;
    # the NumPy module starts the variable at the constant; and the reads
    # move from ``module_state_read`` to ``constant_state_read`` so a kernel
    # closure does not ask a plan to carry what no ``use`` can reach.
    parameter_names = {str(p["name"]).lower() for p in module_parameters}
    # A NAMELIST group the tree declares over the variable, or a READ that
    # targets it, is a writer nobody here counted: ``module_state_written`` is
    # assignments, allocations, deallocations and call actuals, and a run sets
    # a namelist switch to whatever its input file says. Left out of the test,
    # such a variable looked single-writer and the plan froze it at the
    # setter's constant -- the guess #32 row 8 exists to refuse.
    run_settable: set[str] = set()
    namelist_objects: dict[str, set[str]] = {}
    for statement in walk(sub_scope, f03.Namelist_Stmt):
        # One ``(group, objects)`` pair per group the statement declares.
        for pair in statement.children:
            group, objects = pair
            grouped = {str(n).lower() for n in walk(objects, f03.Name)}
            namelist_objects.setdefault(str(group).lower(), set()).update(grouped)
            run_settable |= grouped
    for read in walk(sub_scope, f03.Read_Stmt):
        if read.children[2] is not None:
            run_settable |= {str(n).lower() for n in walk(read.children[2], f03.Name)}
        for spec in walk(read.children[0], f03.Io_Control_Spec):
            if str(spec.children[0] or "").upper() == "NML":
                run_settable |= namelist_objects.get(str(spec.children[1]).lower(), set())

    nodes = {sub_name_of(s): s for s in subs}
    constant_state: dict[str, dict[str, str]] = {}
    for state_rec in module_state:
        var = str(state_rec["name"]).lower()
        if is_public(var) or state_rec.get("dims"):
            continue
        if var in run_settable:
            continue
        if str(state_rec.get("dtype")) not in ("int32", "int64", "float32", "float64", "bool"):
            continue
        writers = [s for s in subprograms if var in s["module_state_written"]]
        if len(writers) != 1:
            continue
        setter = writers[0]
        if not setter["public"] or setter.get("public_via") or setter["args"]:
            continue
        if setter["kind"] != "subroutine":
            continue
        value = setter["module_state_constant_writes"].get(var)
        if value is None:
            continue
        # And nothing in the setter may skip the assignment. A top-level
        # ``state = constant`` still does not run when something ahead of it
        # returns (``if (method < 0) return``), stops or jumps past it, and
        # then the run holds the declaration's default while the plan says
        # it holds the constant. An IF around *another* variable's write
        # cannot skip this one, so only the transfers disqualify.
        if walk(nodes[setter["name"]], _CONTROL_TRANSFERS):
            continue
        if value not in parameter_names and not _CONSTANT_LITERAL.fullmatch(value):
            continue
        constant_state[var] = {"setter": setter["name"], "value": value}
    for s in subprograms:
        s["constant_state_read"] = [n for n in s["module_state_read"] if n in constant_state]
        s["module_state_read"] = [n for n in s["module_state_read"] if n not in constant_state]

    parent = submodule_parent(sub_scope) if isinstance(sub_scope, f08.Submodule) else None
    use_statements = [str(u) for u in walk(sub_scope, f03.Use_Stmt)]
    if parent:
        # The parent's entities reach a submodule by host association; the
        # translation reaches them as a companion, through this USE (#29).
        use_statements.insert(0, f"USE {parent}")

    return {
        "source_file": str(path),
        "module": mod_name,
        # A file of bare subprograms is named as a synthetic module
        # (``bare_module_name``); consumers that emit `use <module>` need to
        # know the name is the frontend's and the procedures are externals.
        # A submodule is a module scope, reached through its parent's name.
        "is_module": isinstance(sub_scope, f03.Module) or parent is not None,
        **({"submodule_of": parent} if parent else {}),
        "kind_map": kind_map,
        "use_statements": use_statements,
        "module_parameters": module_parameters,
        "module_state": module_state,
        # ``{state: {"setter", "value"}}``, see above.
        "constant_state": constant_state,
        # Module state whose ALLOCATE gave it a lower bound its declaration
        # does not carry. Module-wide because the ALLOCATE is usually in the
        # init routine and the references are everywhere else.
        "module_allocate_bounds": allocated_bounds,
        "module_allocate_conflicts": allocate_conflicts,
        "public": sorted(set(public_names)),
        # The other half of accessibility: a bare ``private`` up top, and the
        # names a ``private ::`` line or attribute keeps in. An adapter that
        # would ``use`` a module variable has to know whether it can.
        "default_private": default_private,
        "private": sorted(set(private_names)),
        "types": _derived_types(mod_spec, kind_map, scope=sub_scope, visible=visible | imported),
        # What ``obj%binding(...)`` means on each type: the procedure behind
        # a specific binding and the dummy the object is passed as, the
        # specifics behind a generic one, the parent a binding may be
        # inherited from (``_type_bindings``). Kept beside ``types`` rather
        # than inside it so a reader that walks a type's components sees
        # components only.
        "type_bindings": _type_bindings(mod_spec, mod_name),
        # Types whose components are private (a ``private`` statement inside
        # the type): ``obj%comp`` compiles only inside the defining module,
        # so no adapter written outside it can set or read one.
        "private_component_types": sorted(
            str(walk(td, f03.Derived_Type_Stmt)[0].children[1]).lower()
            for td in walk(mod_spec, f03.Derived_Type_Def)
            if walk(td, f03.Private_Components_Stmt)
        )
        if mod_spec is not None
        else [],
        # Which of those types the module exports. A reference wrapper that
        # spells a derived-type dummy component by component has to ``use``
        # the type, and ``type, public :: t`` is an attribute of the type
        # statement, not an ``Access_Stmt`` the public list above sees.
        "public_types": _public_types(mod_spec, is_public),
        "generics": generics,
        "interfaces": _interfaces(mod_spec, kind_map, state_names, sub_names, subs=subs),
        "buffer_convention": buffer_convention,
        "subprograms": subprograms,
    }


def companion_externals(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Externals-table entries for every procedure of a sibling module's record.

    A module that calls into an already-translated sibling resolves those
    calls outside its own file, and the read/write analysis needs the same
    fact the pipeline's ``--companions`` flag carried: which names are
    procedures, and which argument positions they write. Deriving the table
    from the sibling's own interface record keeps the intents from being
    transcribed by hand, which is how they would drift.
    """
    table: dict[str, dict[str, Any]] = {}
    for sub in (
        *record["subprograms"],
        # A procedure the sibling declares through an INTERFACE block and does
        # not define -- an interface module over a compiled library. It is a
        # procedure by declaration, and a reader that does not know that takes
        # ``nb = ilaenv(1, ...)`` for an array being subscripted. Its dummies
        # carry no INTENT, so no position is known to be written, which is the
        # same thing the translation can say about the call.
        *(
            declared
            for declared in (record.get("interfaces") or {}).values()
            if declared.get("kind") in ("subroutine", "function")
            and declared["name"] not in {s["name"] for s in record["subprograms"]}
        ),
    ):
        table[sub["name"]] = {
            "kind": sub["kind"],
            "out_positions": [
                at
                for at, argument in enumerate(sub["args"])
                if argument["intent"] in ("OUT", "INOUT")
            ],
            # A buffer OUT is passed in and returned (the caller's storage),
            # so the caller reads the actual as well as writing it -- the
            # same rule the scope applies to its own subprograms (#38).
            "buffer_positions": [
                at for at, argument in enumerate(sub["args"]) if argument.get("buffer")
            ],
            # What the caller reads: IN and INOUT actuals, and a buffer OUT.
            # An INOUT actual is written *and* read; out_positions alone said
            # only the first. This is the superset the lab line spelled as a
            # separate ``inout_positions`` (INOUT, or a buffer OUT the
            # translation passes in and unpacks -- ``dscal(n, alpha, s, 1)``
            # into a sibling BLAS): read_positions already carries both.
            "read_positions": [
                at
                for at, argument in enumerate(sub["args"])
                if argument["intent"] in ("IN", "INOUT", "UNKNOWN") or argument.get("buffer")
            ],
            # So a keyword actual (``rcond = rcond``, CLUBB's band_solve) lands
            # on its own position and not on whichever comes next.
            "arg_names": [str(argument["name"]).lower() for argument in sub["args"]],
            # Handing the caller's own optional to one of these queries its
            # presence -- a read of it, as ``present()`` is.
            "optional_out_positions": [
                at
                for at, argument in enumerate(sub["args"])
                if argument.get("optional") and argument["intent"] == "OUT"
            ],
        }
    # The sibling's generics too: a call spells the generic (CLUBB's
    # ``zt2zm_api`` over grid_class's specifics), and a name the scope does
    # not know as a procedure it counts as a read of data. The entry's
    # writes are the union over the specifics -- which agree, in every
    # generic seen so far, on being functions with no OUT argument.
    for generic, specifics in (record.get("generics") or {}).items():
        known = [(s, table[s]) for s in specifics if s in table]
        if generic in table or not known:
            continue
        # Which specific a call reaches depends on its arity (and ranks the
        # scope does not resolve): the entry carries every specific with its
        # argument count, and the scope picks by the actuals it sees. A
        # union over specifics of different arity marked the wrong
        # positions -- CLUBB's tridiag_solve, zm2zt_api.
        # A specific the module only declares (fftpack's ``dct_t1i`` over the
        # bare ``dcosti``) has its signature in the interface block, not
        # among the definitions.
        by_name = {
            d["name"]: d
            for d in (record.get("interfaces") or {}).values()
            if d.get("kind") in ("subroutine", "function")
        }
        by_name.update({x["name"]: x for x in record["subprograms"]})
        signatures = {s: by_name[s] for s, _ in known}
        arity = {s: len(sig["args"]) for s, sig in signatures.items()}
        required = {
            s: sum(1 for a in sig["args"] if not a.get("optional")) for s, sig in signatures.items()
        }
        table[generic] = {
            "kind": known[0][1]["kind"],
            "out_positions": sorted({at for _, entry in known for at in entry["out_positions"]}),
            "buffer_positions": sorted(
                {at for _, entry in known for at in entry.get("buffer_positions", [])}
            ),
            "specifics": [
                {
                    "name": s,
                    "args": arity[s],
                    "required": required[s],
                    "out_positions": entry["out_positions"],
                    "buffer_positions": entry.get("buffer_positions", []),
                    "read_positions": entry.get("read_positions", []),
                    "arg_names": entry.get("arg_names", []),
                    "optional_out_positions": entry.get("optional_out_positions", []),
                    # Two specifics of one arity (CLUBB's tridiag_solve
                    # with and without its optional rcond) are told apart
                    # by the ranks of their dummies.
                    "ranks": [len(a.get("dims") or []) for a in signatures[s]["args"]],
                }
                for s, entry in known
            ],
        }
    return table


def subprogram_key(record: dict[str, Any]) -> str:
    """The name a subprogram is looked up by: ``host/name`` for an internal
    procedure, because two hosts may each contain a ``func``."""
    host = record.get("host")
    return f"{host}/{record['name']}" if host else record["name"]


def emit_name(record: dict[str, Any]) -> str:
    """The name the translation gives this subprogram.

    The Fortran name, as the pipeline emits it -- an internal procedure comes
    out flat, beside its host, with the host's variables it touches as
    trailing arguments. Only when two internal procedures of different hosts
    share a name is the second form used, ``host__name``, because one flat
    file cannot define ``func`` twice; the pipeline has no rule for that case
    and this is the smallest one that keeps every call resolvable.
    """
    return str(record.get("emit_name") or record["name"])


def _stored_names(parts: list[Any], functions: set[str]) -> tuple[set[str], set[str]]:
    """What a body may store to, for the locals record (``written``), and
    what it stores to through an ASSOCIATE name, for its module state.

    ``recast.fortran.rwset.written_names`` and ``written_through_names``, the
    over-approximation that also decides where an ASSOCIATE name is written
    through; imported here rather than at the top because that module reads
    this one's records. ``functions`` are the names a parenthesized
    reference calls: ``z = incf(cnt)`` changes a SAVEd ``cnt`` through an
    ``intent(inout)`` dummy as surely as a CALL would, and read as neither,
    ``cnt`` was re-initialized at every call.
    """
    from recast.fortran.rwset import written_names, written_through_names

    return written_names(parts, functions), written_through_names(parts, functions)


def _intent_inferable(dtype: Any) -> bool:
    """Every kind of data a dummy can be: numeric, logical, character,
    complex and derived types -- the kinds an intent can be inferred for.

    A REAL whose kind name did not resolve is still a REAL scalar: excluding
    it left exactly the F77 sources this rule exists for -- the ones that
    spell their kind through a module parameter -- without an intent. The
    rule once stopped at numeric and logical, and a CHARACTER or derived-type
    dummy the body assigned stayed UNKNOWN, which the return convention reads
    as "pass it in, never hand it back": ``s = 'hello'`` in a routine with no
    declared intent reached no caller (FNP-D0047). A dummy procedure, or a
    name no declaration typed, is still not data this can reason about.
    """
    return str(dtype) not in ("PROCEDURE", "UNDECLARED", "None") and not str(dtype).startswith(
        "UNKNOWN(PROCEDURE"
    )


JUMPS = (
    f03.Return_Stmt,
    f03.Goto_Stmt,
    f03.Computed_Goto_Stmt,
    f03.Arithmetic_If_Stmt,
)
"""Statements that can leave a body, or skip ahead in it, before a later
statement runs."""


def _internal_unit(write: Any) -> str | None:
    """The variable a WRITE names as its unit, which is the variable it writes
    when that is a CHARACTER one; ``None`` for ``*`` or a number."""
    unit = _unit_of(write)
    return str(unit).lower() if isinstance(unit, f03.Name) else None


def _unit_of(write: Any) -> Any:
    """The unit a WRITE names, as it is spelled."""
    for spec in walk(write.children[0], f03.Io_Control_Spec):
        keyword, value = spec.children
        if keyword is None or str(keyword).upper() == "UNIT":
            return value
    return None


def _definitely_written(node: Any, name: str, dims: list[dict[str, Any]], callees: Any) -> bool:
    """Whether every path through a body stores the whole of ``name`` before
    it can return.

    What ``intent(out)`` needs of a dummy the source left undeclared: the
    return convention discards the caller's value and hands back whatever
    the body left, so a path that leaves the dummy alone hands back the
    prologue's zero where Fortran, passing by reference, left the caller's
    value in place. ``if (x < 0d0) ierr = 1`` is only a conditional write
    (FNP-D0031). Answered for the body's own statements in order: a store
    of the whole dummy at the top level -- an assignment to it, one to its
    elements in DO loops over its declared bounds, a CALL handing it whole
    to an ``intent(out)`` dummy -- settles it, unless a RETURN or a jump in
    that statement or an earlier one can get past it first. Anything
    subtler (both arms of an IF writing it) is not a definite write here,
    and the dummy stays ``intent(inout)``, which is never wrong.
    """
    for exec_part in (c for c in node.children if isinstance(c, f03.Execution_Part)):
        for statement in exec_part.children:
            if _stores_whole(statement, name, dims, callees) and not walk(statement, JUMPS):
                return True
            if walk(statement, JUMPS):
                return False
    return False


def _stores_whole(statement: Any, name: str, dims: list[dict[str, Any]], callees: Any) -> bool:
    """Whether a top-level statement certainly stores the whole of ``name``."""
    if isinstance(statement, f03.Assignment_Stmt):
        target = statement.children[0]
        if isinstance(target, f03.Part_Ref):
            # ``whole(:) = 1.0``: a section spanning the declared bounds.
            return (
                bool(dims)
                and str(target.children[0]).lower() == name
                and _writes_whole_array(target, dims)
            )
        return isinstance(target, f03.Name) and str(target).lower() == name
    if isinstance(statement, f03.Write_Stmt):
        # Counted as a store only where the unit is a CHARACTER dummy, which
        # is the only way a WRITE reaches this question.
        return _internal_unit(statement) == name
    if isinstance(statement, f03.Call_Stmt):
        dummies = callees.get(str(statement.children[0]).lower())
        if dummies is None:
            return False
        arguments = statement.children[1]
        items = (
            list(arguments.children)
            if arguments is not None and type(arguments).__name__.endswith("_List")
            else ([arguments] if arguments is not None else [])
        )
        for position, item in enumerate(items):
            if isinstance(item, f03.Actual_Arg_Spec):
                keyword = str(item.children[0]).lower()
                intent = next((i for d, i in dummies if d == keyword), None)
                item = item.children[1]
            else:
                intent = dummies[position][1] if position < len(dummies) else None
            if isinstance(item, f03.Name) and str(item).lower() == name and intent == "OUT":
                return True
        return False
    if dims and isinstance(
        statement, (f03.Block_Nonlabel_Do_Construct, f03.Block_Label_Do_Construct)
    ):
        return any(
            isinstance(a.children[0], f03.Part_Ref)
            and str(a.children[0].children[0]).lower() == name
            and _writes_whole_array(a.children[0], dims)
            for a in walk(statement, f03.Assignment_Stmt)
        )
    return False


def _infer_domains(subs: list[Any], records: list[dict[str, Any]]) -> None:
    """The values an integer IN scalar may take, where the source says so.

    ``select case (mode)`` over a dummy, listing integer selectors, with a
    ``case default`` that is an ERROR STOP (or a STOP) and nothing else:
    every value outside the selectors ends the program, so the selectors
    are the dummy's domain, and a draw outside them is not an input the
    subprogram takes (MINPACK's ``chkder``, ``mode`` 1 or 2, was declined
    on six draws in eight from the default integer range). Recorded as
    ``domain: [lo, hi]`` when the selectors are one contiguous span; a
    set with holes is left to the operator's ``ranges``.
    """
    by_name = {sub_name_of(s): s for s in subs}
    for record in records:
        node = by_name.get(record["name"])
        if node is None:
            continue
        integer_ins = {
            argument["name"].lower(): argument
            for argument in record["args"]
            if argument.get("intent") == "IN"
            and not argument.get("dims")
            and str(argument.get("dtype", "")).startswith("int")
        }
        if not integer_ins:
            continue
        for construct in walk(node, f03.Case_Construct):
            select = construct.children[0]
            subject = select.children[0] if isinstance(select, f03.Select_Case_Stmt) else None
            if not isinstance(subject, f03.Name) or str(subject).lower() not in integer_ins:
                continue
            values: set[int] = set()
            stops_by_default = False
            arm: Any = None
            arm_body: list[Any] = []
            arms: list[tuple[Any, list[Any]]] = []
            for child in construct.children[1:]:
                if isinstance(child, f03.Case_Stmt):
                    if arm is not None:
                        arms.append((arm, arm_body))
                    arm, arm_body = child, []
                elif isinstance(child, f03.End_Select_Stmt):
                    if arm is not None:
                        arms.append((arm, arm_body))
                elif arm is not None:
                    arm_body.append(child)
            usable = True
            for case_stmt, body in arms:
                selector = case_stmt.children[0].children[0]
                if selector is None:  # case default
                    stops_by_default = len(body) == 1 and isinstance(
                        body[0], (f08.Error_Stop_Stmt, f03.Stop_Stmt)
                    )
                    continue
                for item in selector.children:
                    if isinstance(item, f03.Int_Literal_Constant):
                        values.add(int(str(item.children[0])))
                    elif isinstance(item, f03.Case_Value_Range) and all(
                        isinstance(bound, f03.Int_Literal_Constant) for bound in item.children
                    ):
                        low, high = (int(str(bound.children[0])) for bound in item.children)
                        values.update(range(low, high + 1))
                    else:
                        usable = False
            if not usable or not stops_by_default or not values:
                continue
            low, high = min(values), max(values)
            if high - low + 1 != len(values):
                continue
            integer_ins[str(subject).lower()]["domain"] = [low, high]


_PATH_STRENGTH = {"created": 1, "built": 2, "existing": 3}
"""How a path kind combines with another reading of the same dummy: what a
value handed on has to satisfy is the most demanding of its uses."""


def _infer_handed_paths(subs: list[Any], records: list[dict[str, Any]]) -> None:
    """A character dummy a body hands whole to a sibling that opens a file
    by it is a path of the sibling's kind.

    ``opened_files`` reads one body. A writer that takes ``filename`` and
    calls ``save_it(filename)`` names no OPEN itself, and a draw for it
    would still put a file named by the draw wherever the reference ran.
    So the kind propagates up the calls in this file: an actual that is a
    bare character dummy of the caller takes the callee dummy's ``path``
    (``existing`` over ``built`` over ``created`` where the callers of one
    dummy disagree), to a fixed point.
    """
    by_name = {sub_name_of(s): s for s in subs}
    changed = True
    while changed:
        changed = False
        kinds = {
            str(record["name"]).lower(): [
                (str(a["name"]).lower(), a.get("path")) for a in record.get("args") or []
            ]
            for record in records
        }
        for record in records:
            node = by_name.get(record["name"])
            if node is None:
                continue
            characters = {
                a["name"].lower(): a
                for a in record["args"]
                if a.get("dtype") == "str" and not a.get("dims")
            }
            if not characters:
                continue
            for call in walk(node, f03.Call_Stmt):
                head = call.children[0]
                while head is not None and not isinstance(head, f03.Name):
                    head = next(iter(getattr(head, "children", None) or ()), None)
                dummies = kinds.get(str(head).lower()) if head is not None else None
                if not dummies:
                    continue
                arguments = call.children[1]
                items = (
                    list(arguments.children)
                    if arguments is not None and type(arguments).__name__.endswith("_List")
                    else ([arguments] if arguments is not None else [])
                )
                for position, item in enumerate(items):
                    if isinstance(item, f03.Actual_Arg_Spec):
                        keyword = str(item.children[0]).lower()
                        kind = next((k for d, k in dummies if d == keyword), None)
                        item = item.children[1]
                    else:
                        kind = dummies[position][1] if position < len(dummies) else None
                    if kind is None or not isinstance(item, f03.Name):
                        continue
                    handed = characters.get(str(item).lower())
                    if handed is None:
                        continue
                    if _PATH_STRENGTH.get(kind, 0) > _PATH_STRENGTH.get(handed.get("path"), 0):
                        handed["path"] = kind
                        changed = True


def _character_subject(node: Any) -> str | None:
    """The dummy a character selector names: ``which`` or ``trim(which)``.

    ``select case (trim(sym_group))`` is how a routine that dispatches on a
    name spells it (Duo's symmetry initializer, ARPACK's ``which``), and
    TRIM changes nothing about which values match under Fortran's own
    blank-padded equality.
    """
    if isinstance(node, f03.Name):
        return str(node).lower()
    if isinstance(node, (f03.Intrinsic_Function_Reference, f03.Part_Ref)):
        head, arguments = node.children
        if str(head).lower() == "trim" and arguments is not None:
            items = list(getattr(arguments, "children", None) or [arguments])
            if len(items) == 1 and isinstance(items[0], f03.Name):
                return str(items[0]).lower()
    return None


def _character_literal(node: Any) -> str | None:
    """The text of a character literal, quotes and kind prefix removed."""
    if not isinstance(node, f03.Char_Literal_Constant):
        return None
    text = str(node.children[0])
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        quote = text[0]
        return text[1:-1].replace(quote * 2, quote)
    return None


def _infer_character_literals(subs: list[Any], records: list[dict[str, Any]]) -> None:
    """The literals a character IN scalar dummy is compared against.

    A routine that takes a name -- a mode, a functional, a symmetry group --
    does its work only on the spellings its body lists: ``select case
    (trim(which))`` with ``case ('LM', 'SM')``, or ``if (which == 'LM')``.
    A draw from a random alphabet reaches only the default arm, which is
    a message or a stop, and compares nothing of the routine. The
    selectors and the compared literals are recorded as ``literals`` on
    the dummy, so a harness can draw from them (and from one spelling that
    matches none, which is the default arm's own case). Every literal the
    body compares the dummy against, whatever the construct; the set is
    what the source says the dummy means.
    """
    by_name = {sub_name_of(s): s for s in subs}
    for record in records:
        node = by_name.get(record["name"])
        if node is None:
            continue
        character_ins = {
            argument["name"].lower(): argument
            for argument in record["args"]
            if argument.get("intent") == "IN"
            and not argument.get("dims")
            and argument.get("dtype") == "str"
        }
        if not character_ins:
            continue
        found: dict[str, set[str]] = {}
        for construct in walk(node, f03.Case_Construct):
            select = construct.children[0]
            subject = select.children[0] if isinstance(select, f03.Select_Case_Stmt) else None
            dummy = _character_subject(subject)
            if dummy is None or dummy not in character_ins:
                continue
            for case_stmt in walk(construct, f03.Case_Stmt):
                chosen = case_stmt.children[0]
                selector = getattr(chosen, "children", (None,))[0]
                if selector is None:
                    continue
                for item in getattr(selector, "children", None) or [selector]:
                    literal = _character_literal(item)
                    if literal is not None:
                        found.setdefault(dummy, set()).add(literal)
        for comparison in walk(node, f03.Level_4_Expr):
            left, operator, right = comparison.children
            if str(operator).strip().lower() not in ("==", ".eq.", "/=", ".ne."):
                continue
            for side, other in ((left, right), (right, left)):
                dummy = _character_subject(side)
                literal = _character_literal(other)
                if dummy is not None and dummy in character_ins and literal is not None:
                    found.setdefault(dummy, set()).add(literal)
        for dummy, literals in found.items():
            character_ins[dummy]["literals"] = sorted(literals)


def _infer_write_only_intents(subs: list[Any], records: list[dict[str, Any]]) -> None:
    """Give an un-INTENTed F77 dummy the intent its use says it has.

    Two rules, both on scalar dummies the declaration left UNKNOWN:

    * assigned and never read -- bare name on the left, mentioned nowhere
      else -- is ``intent(out)``;
    * assigned AND read is ``intent(inout)``: Fortran passes by reference, so
      the update is the caller's to see.

    Either way, without the attribute the return convention leaves the dummy
    out of the signature and out of the return, and the value the routine
    computed is dropped on the floor. Arrays too: an array dummy mutates
    through the buffer it was passed, but the differential gate refuses a
    subprogram over an UNKNOWN intent, so the direction has to be said
    (#23). A write through a subprogram of this file counts -- an actual
    handed to a dummy the callee declares or was inferred to write -- and a
    dummy only *passed on* to a procedure this file does not describe stays
    UNKNOWN: its fate is the callee's, and is not decidable here.
    """
    # Imported here: ``recast.fortran.rwset`` reads this module's records.
    from recast.fortran.rwset import store_chain

    by_name = {sub_name_of(s): s for s in subs}
    intents_of = _callee_intents(records)
    for record in records:
        candidates = [
            argument
            for argument in record["args"]
            if argument["intent"] == "UNKNOWN"
            and not argument.get("optional")
            and (
                _intent_inferable(argument.get("dtype"))
                or (argument.get("dtype") == "str" and not argument.get("dims"))
            )
        ]
        node = by_name.get(record["name"])
        if not candidates or node is None:
            continue
        # Every execution part, not the first: a subprogram with an internal
        # CONTAINS has more than one, and reading only the first scored the
        # rest as if the body never mentioned the dummy at all.
        exec_parts = [c for c in node.children if isinstance(c, f03.Execution_Part)]
        if not exec_parts:
            continue
        mentions: dict[str, int] = {}
        assigned: dict[str, int] = {}
        partial: set[str] = set()  # arrays some write leaves partly unwritten
        dims_of = {a["name"]: a.get("dims") or [] for a in candidates}
        # A character scalar is written whole by a bare-name assignment or
        # by an internal WRITE that takes it as the unit (NJOY's ``a10``
        # formats a number into ``hx``): Fortran pads the record with
        # blanks. A substring assignment leaves the rest to the caller.
        characters = {a["name"] for a in candidates if a.get("dtype") == "str"}

        def base_of(node: Any) -> str | None:
            while node is not None and not isinstance(node, f03.Name):
                children = getattr(node, "children", None)
                if not children:
                    return None
                node = children[0]
            return str(node).lower() if isinstance(node, f03.Name) else None

        def stored(target: Any, partial: set[str] = partial) -> str | None:
            """The variable a store to ``target`` changes: the name at its
            base, or -- where that is an ASSOCIATE name -- its selector's.

            ``associate (t => x); t = 5`` stores to ``x``. Counted as a store
            to ``t``, the dummy ``x`` had none, stayed UNKNOWN, and was
            passed in and never handed back (FNP-D0047 through an associate
            name). Through a name the store is never a top-level one, and
            the name's own reads are not ``x``'s mentions, so it counts as
            partial: ``intent(inout)``, which is never wrong.
            """
            chain = store_chain(target)
            if len(chain) > 1:
                partial.add(chain[-1])
                return chain[-1]
            return base_of(target)

        for exec_part in exec_parts:
            for name in walk(exec_part, f03.Name):
                mentioned = str(name).lower()
                mentions[mentioned] = mentions.get(mentioned, 0) + 1
            for assignment in walk(exec_part, f03.Assignment_Stmt):
                # ``x = ``, ``buf(1) = ``, ``buf(:) = ``: the name at the base
                # of the target is what the statement writes.
                target = assignment.children[0]
                written_name = stored(target)
                if written_name is None:
                    continue
                assigned[written_name] = assigned.get(written_name, 0) + 1
                if written_name in characters:
                    if not isinstance(target, f03.Name):
                        partial.add(written_name)
                elif written_name in dims_of and not _writes_whole_array(
                    target, dims_of[written_name]
                ):
                    partial.add(written_name)
            if characters:
                for write in walk(exec_part, f03.Write_Stmt):
                    controls = write.children[0]
                    first = next(iter(getattr(controls, "children", None) or ()), None)
                    if first is None or not getattr(first, "children", None):
                        continue
                    key, unit = first.children
                    if key is not None and str(key).upper() != "UNIT":
                        continue
                    if isinstance(unit, f03.Name) and str(unit).lower() in characters:
                        written_name = str(unit).lower()
                        assigned[written_name] = assigned.get(written_name, 0) + 1
            for call in walk(exec_part, f03.Call_Stmt):
                callee = base_of(call.children[0])
                dummies = intents_of.get(callee or "")
                if dummies is None:
                    continue
                arguments = call.children[1]
                items = (
                    list(arguments.children)
                    if arguments is not None and type(arguments).__name__.endswith("_List")
                    else ([arguments] if arguments is not None else [])
                )
                for position, item in enumerate(items):
                    if isinstance(item, f03.Actual_Arg_Spec):
                        keyword = str(item.children[0]).lower()
                        intent = next((i for d, i in dummies if d == keyword), None)
                        item = item.children[1]
                    else:
                        intent = dummies[position][1] if position < len(dummies) else None
                    if not isinstance(item, (f03.Name, f03.Part_Ref)):
                        continue
                    actual = stored(item)
                    if actual is None or intent not in ("OUT", "INOUT"):
                        continue
                    assigned[actual] = assigned.get(actual, 0) + 1
                    # The callee defines the whole of an ``intent(out)`` it
                    # is handed whole; an ``inout`` dummy, or an element,
                    # leaves the rest to the caller.
                    if intent != "OUT" or not isinstance(item, f03.Name):
                        partial.add(actual)
        for argument in candidates:
            written = assigned.get(argument["name"], 0)
            if not written:
                continue
            write_only = mentions.get(argument["name"], 0) == written
            # An array not every element of which is written is the
            # caller's where it is not: ``intent(inout)``, whatever the
            # body reads. CLUBB's ``lhs(i, 2:nzm-1)`` beside its boundary
            # rows; a scalar write is always whole.
            if argument["name"] in partial:
                write_only = False
            # An assumed-length CHARACTER dummy's length is the actual's,
            # and only a dummy passed in carries it: inferred OUT, ``s =
            # 'hey'`` stored three characters and ``len(s)`` in the callee
            # was 3 where gfortran's is the caller's 8.
            if argument.get("dtype") == "str" and str(argument.get("char_len")).strip() == "*":
                write_only = False
            if write_only and not _definitely_written(
                node, argument["name"], dims_of[argument["name"]], intents_of
            ):
                # Written, never read -- but not on every path: the caller's
                # value is what the others leave behind.
                write_only = False
            argument["intent"] = "OUT" if write_only else "INOUT"
            argument["intent_inferred"] = True


def _writes_whole_array(target: Any, dims: list[dict[str, Any]]) -> bool:
    """Whether an assignment to ``target`` defines every element of the
    array declared with ``dims``.

    A bare name or a full section does. A subscript does when, for every
    axis, it is the variable of an enclosing DO whose bounds are, to the
    letter, the axis's declared bounds -- CLUBB's ``do k = 1, nz; do i = 1,
    ngrdcol; wp4(i, k) = ...``. Anything else (``lhs(i, 2:nzm-1)``, a
    computed subscript, a loop over part of the range, a write under an IF)
    is a partial write as far as this rule can tell, and the array stays
    the caller's where it is not written.
    """
    if isinstance(target, f03.Name) or not dims:
        return True
    if not isinstance(target, f03.Part_Ref):
        return False
    subscripts = target.children[1]
    items = (
        list(subscripts.children)
        if subscripts is not None and type(subscripts).__name__.endswith("_List")
        else ([subscripts] if subscripts is not None else [])
    )
    if len(items) != len(dims):
        return False

    def flat(node: Any) -> str:
        return str(node).lower().replace(" ", "")

    loops: dict[str, tuple[str, str]] = {}
    conditional = (
        f03.If_Construct,
        f03.If_Stmt,
        f03.Case_Construct,
        f03.Where_Construct,
        f03.Where_Stmt,
    )
    parent = getattr(target, "parent", None)
    while parent is not None:
        if isinstance(parent, conditional):
            # Written only where the condition holds: the elements it does
            # not are the caller's. (Both arms writing would be whole; this
            # rule does not read arms, and says the conservative thing.)
            return False
        if isinstance(parent, (f03.Block_Nonlabel_Do_Construct, f03.Block_Label_Do_Construct)):
            if walk(parent, (f03.Cycle_Stmt, f03.Exit_Stmt)):
                # ``if (i == 2) cycle`` skips an element, ``if (i > 2) exit``
                # the rest of them: read as whole, the dummy was inferred
                # ``intent(out)`` and the caller's unwritten elements came
                # back as the fresh buffer's zeros (FNP-D0031 in a loop).
                return False
            control = walk(parent, f03.Loop_Control)
            if control and control[0].children[1] is not None:
                variable, bounds = control[0].children[1]
                if len(bounds) in (2, 3) and (len(bounds) == 2 or flat(bounds[2]) == "1"):
                    loops.setdefault(flat(variable), (flat(bounds[0]), flat(bounds[1])))
        parent = getattr(parent, "parent", None)
    for item, dim in zip(items, dims, strict=True):
        lower, upper = flat(dim.get("lb") or "1"), flat(dim.get("ub") or "")
        if isinstance(item, f03.Subscript_Triplet):
            start, stop, step = item.children
            if start is None and stop is None and step is None:
                continue  # ``:``
            if (
                (start is None or flat(start) == lower)
                and (stop is None or flat(stop) == upper)
                and step is None
            ):
                continue  # ``1:n`` spelled out
            return False
        if isinstance(item, f03.Name) and loops.get(flat(item)) == (lower, upper):
            continue
        return False
    return True


def _mark_buffer_out_arrays(records: list[dict[str, Any]], every: bool = False) -> None:
    """Mark an intent(out) ARRAY dummy the callee cannot size as the caller's.

    ``every`` marks every intent(out) array so, sizable or not: Fortran
    passes the caller's storage in every case, and a callee that writes
    only ``t(1:n)`` of its ``t(nlev)`` leaves the rest as the caller had it
    -- which a fresh buffer returned whole cannot do (CLM-ml's
    ``tridiag_2eq`` into ``tair(p,:)``, the layers above the canopy). The
    default keeps the narrower convention the engine's emitted corpus was
    differenced under; a frontend that wants the faithful one asks.

    Fortran passes array storage, so an ``intent(out)`` array whose extent
    this subprogram cannot derive was allocated by the caller and has to stay
    a parameter -- returned like an INOUT rather than created here. It cannot
    derive one when the dummy is assumed-size (``a(*)``) or assumed-shape
    (``x(:)``): either way the extent is the actual's, and only the caller
    has it.

    An assumed-shape OUT used to borrow the shape of a same-rank
    assumed-shape IN/INOUT sibling instead. That donor is a guess about the
    caller, and BVLS is where it is wrong: ``x(:)`` and ``w(:)`` are
    ``n``-vectors (the columns of ``a``) while the only rank-1 donor, ``b(:)``,
    is an ``m``-vector -- so the translation sized its solution off the
    wrong axis, and the f2py reference, which cannot allocate an
    ``intent(out)`` dummy of extent ``:`` at all, died on every call. The
    caller's storage is the one answer that is right on both sides.

    Without the mark the return convention drops the argument from the
    signature and allocates a fresh array, so the caller's buffer is never
    written and every call is built with the wrong arity.
    """
    for record in records:
        args = record.get("args") or []
        for argument in args:
            if (
                argument.get("intent") != "OUT"
                or not argument.get("dims")
                or argument.get("optional")
                or argument.get("buffer")
            ):
                continue
            dims = argument["dims"]
            if every or any(d.get("ub") is None for d in dims):
                argument["buffer"] = True


def _callee_intents(records: list[dict[str, Any]]) -> dict[str, list[tuple[str, str]]]:
    """Callee name -> its dummies as ``(name, intent)`` pairs, in position
    order, with the intent each has so far, declared or inferred, for the
    escape analysis of its callers.

    Two same-named subprograms (internals of different hosts) are merged
    conservatively: a position keeps its intent only where both agree, and is
    ``UNKNOWN`` otherwise, which the caller of this table reads as "might be
    written". Under-reporting a write is the one direction this table is not
    allowed to err in.
    """
    table: dict[str, list[tuple[str, str]]] = {}
    for record in records:
        name = str(record["name"]).lower()
        pairs = [
            (str(argument["name"]).lower(), str(argument["intent"]))
            for argument in record.get("args") or []
        ]
        if name not in table:
            table[name] = pairs
            continue
        previous = table[name]
        width = max(len(previous), len(pairs))
        merged: list[tuple[str, str]] = []
        for position in range(width):
            here = pairs[position] if position < len(pairs) else None
            there = previous[position] if position < len(previous) else None
            if here is not None and there is not None and here[1] == there[1]:
                merged.append(here)
            else:
                known = here if here is not None else there
                assert known is not None  # width is the longer of the two
                merged.append((known[0], "UNKNOWN"))
        table[name] = merged
    return table


def _written_or_escaping(
    exec_part: Any,
    sub_names: set[str],
    variables: set[str] | None = None,
    callee_intents: dict[str, list[tuple[str, str]]] | None = None,
) -> set[str]:
    """Names this execution part could change, read conservatively.

    A name is here if it is assigned to, if it controls a DO, if a READ fills
    it or a WRITE takes it as the internal unit, if an ALLOCATE, DEALLOCATE,
    NULLIFY or INQUIRE names it, if an ASSOCIATE takes it as a selector and
    the associate-name is itself here (the alias is the selector: a body that
    only reads ``a`` in ``associate (a => x%c)`` reads ``x``; one that assigns
    ``a`` or hands it to a writer changes ``x``, #49) -- or
    if it is handed to something that might write it: a CALL, a function
    reference, or a parenthesised reference whose base is not a variable this
    scope declares. An intrinsic never writes its argument and a subscript of
    a declared array is not a call, so neither of those escapes. A reference
    to a use-associated or external procedure parses exactly like a subscript,
    so a base that ``variables`` does not name is taken for a call and its
    variable actuals escape; with no ``variables`` given, only this file's
    own subprograms are calls, as before. ``callee_intents`` maps this
    file's subprograms to their dummies ``(name, intent)`` in order: an
    actual handed to a dummy declared or inferred ``intent(in)`` is read,
    not handed over, and does not escape (``call dcbcrt(a(2), zr(2), zi(2))``
    reads ``a`` and writes the other two).
    """
    escaping: set[str] = set()
    intents_of = callee_intents or {}

    def passed_to_writer(callee: str, arguments: Any) -> list[str]:
        """The variable actuals of a call into this file that reach a dummy
        the callee may write; every variable actual when the callee is not
        one this file describes."""
        items = actuals(arguments)
        dummies = intents_of.get(callee)
        names: list[str] = []
        for position, item in enumerate(items):
            name = variable_actual(item)
            if name is None:
                continue
            if dummies is None:
                names.append(name)
                continue
            if isinstance(item, f03.Actual_Arg_Spec):
                keyword = str(item.children[0]).lower()
                intent = next((i for d, i in dummies if d == keyword), None)
            else:
                intent = dummies[position][1] if position < len(dummies) else None
            if intent != "IN":
                names.append(name)
        return names

    def leftmost(node: Any) -> str | None:
        while node is not None and not isinstance(node, f03.Name):
            children = getattr(node, "children", None)
            if not children:
                return None
            node = children[0]
        return str(node).lower() if isinstance(node, f03.Name) else None

    def actuals(arguments: Any) -> list[Any]:
        if arguments is None:
            return []
        if type(arguments).__name__.endswith("_List"):
            return list(arguments.children)
        return [arguments]

    def variable_actual(item: Any) -> str | None:
        """The variable an actual argument names, if the callee could write
        it: a bare name, a keyword form of one, an element or component of
        one. An expression is a temporary and nobody's to write."""
        if isinstance(item, f03.Actual_Arg_Spec):
            return variable_actual(item.children[1])
        if isinstance(item, f03.Name):
            return str(item).lower()
        if isinstance(item, (f03.Part_Ref, f03.Data_Ref)):
            return leftmost(item)
        return None

    # (associate-name, the variable its selector is rooted in): the alias is
    # a variable of the construct, and the selector escapes with it.
    aliases = [
        (str(association.children[0]).lower(), leftmost(association.children[2]))
        for association in walk(exec_part, f03.Association)
    ]
    if variables is not None and aliases:
        variables = variables | {alias for alias, _ in aliases}

    for assignment in walk(exec_part, (f03.Assignment_Stmt, f03.Pointer_Assignment_Stmt)):
        name = leftmost(assignment.children[0])
        if name:
            escaping.add(name)
    for control in walk(exec_part, f03.Loop_Control):
        for name in walk(control, f03.Name):
            escaping.add(str(name).lower())
            break
    for statement in walk(
        exec_part,
        (
            f03.Read_Stmt,
            f03.Allocate_Stmt,
            f03.Deallocate_Stmt,
            f03.Nullify_Stmt,
            f03.Inquire_Stmt,
        ),
    ):
        for name in walk(statement, f03.Name):
            escaping.add(str(name).lower())
    for statement in walk(exec_part, f03.Write_Stmt):
        # ``write(buf, fmt) ...``: a character variable as the unit is the
        # thing written.
        for spec in walk(statement.children[0], f03.Io_Control_Spec):
            key, value = spec.children
            if key in (None, "UNIT") and isinstance(value, f03.Name):
                escaping.add(str(value).lower())
    for call in walk(exec_part, f03.Call_Stmt):
        callee = leftmost(call.children[0]) or ""
        arguments = call.children[1]
        if callee in intents_of:
            escaping.update(passed_to_writer(callee, arguments))
            continue
        for name in walk(arguments, f03.Name) if arguments is not None else []:
            escaping.add(str(name).lower())
    for function in walk(exec_part, f03.Function_Reference):
        callee = leftmost(function.children[0]) or ""
        escaping.update(passed_to_writer(callee, function.children[1]))
    for reference in walk(exec_part, (f03.Part_Ref, f03.Structure_Constructor)):
        base = reference.children[0]
        if not isinstance(base, f03.Name):
            continue
        base_name = str(base).lower()
        if isinstance(reference, f03.Part_Ref) and base_name not in sub_names:
            if variables is None or base_name in variables:
                continue  # a subscript
            # Not a variable this scope declares and not a subprogram of this
            # file: a use-associated or external procedure, parsed as a
            # subscript. Its variable actuals are the callee's to write.
            for item in actuals(reference.children[1]):
                name = variable_actual(item)
                if name:
                    escaping.add(name)
            continue
        if isinstance(reference, f03.Part_Ref) and base_name in intents_of:
            # A function of this file, parsed as a subscript.
            escaping.update(passed_to_writer(base_name, reference.children[1]))
            continue
        for name in walk(reference.children[1], f03.Name):
            escaping.add(str(name).lower())
    # A selector escapes exactly when its associate-name does; a selector
    # that is itself an alias (``associate (b => a(1:2))`` under
    # ``associate (a => x)``) carries it one association further.
    changed = True
    while changed:
        changed = False
        for alias, root in aliases:
            if root is not None and alias in escaping and root not in escaping:
                escaping.add(root)
                changed = True
    return escaping


def _written_through_calls(
    exec_part: Any, callee_intents: dict[str, list[tuple[str, str]]]
) -> set[str]:
    """Names a CALL hands, whole and positionally, to a dummy the callee
    declares or has been inferred to write (``OUT``/``INOUT``).

    The decided half of ``_written_or_escaping``'s call rule: that one says
    what *might* be written, this one what the callee's own interface says
    *is*. A bare name only -- ``call vrshft(l3, zr, zi, conv)`` -- because a
    subscripted actual writes one element of an array, which is the array
    rule's business, not a scalar's. ``callee_intents`` maps each callee to
    its dummies as ``(name, intent)`` pairs, so the intent is the second of
    each.
    """
    settled: set[str] = set()
    for call in walk(exec_part, f03.Call_Stmt):
        arguments = call.children[1]
        formals = callee_intents.get(str(call.children[0]).lower())
        if arguments is None or formals is None:
            continue
        actuals = (
            list(arguments.children)
            if isinstance(arguments, f03.Actual_Arg_Spec_List)
            else [arguments]
        )
        for position, actual in enumerate(actuals):
            if (
                isinstance(actual, f03.Name)
                and position < len(formals)
                and formals[position][1] in ("OUT", "INOUT")
            ):
                settled.add(str(actual).lower())
    return settled


def _infer_read_only_intents(
    subs: list[Any],
    records: list[dict[str, Any]],
    sub_names: set[str],
    state_names: set[str] | None = None,
    external_intents: dict[str, list[tuple[str, str]]] | None = None,
) -> None:
    """Give a dummy the body never changes the intent its use says it has.

    The mirror of ``_infer_write_only_intents``, and the commoner half: a
    dummy declared without INTENT that is only ever read is ``intent(in)``.
    Left ``UNKNOWN`` it is not a wrong answer, but it is an unanswerable one
    for anything downstream that has to know whether the value after the call
    is an output -- the differential gate refuses the whole subprogram over
    it, so one undeclared argument costs the routine its evidence.

    Read-only has to be proved, not assumed: a dummy handed to a function, to
    a procedure this file does not define, to an internal WRITE or an
    ASSOCIATE stays UNKNOWN, and the gate keeps refusing the routine by name
    rather than comparing it with an output missing on both sides.

    An *array* dummy the body does change -- assigned into, or handed to
    something that might write it -- is ``intent(inout)``. Not ``out``: the
    caller's storage is what Fortran passes, a body that writes ``zr(1:3)``
    of its ``zr(4)`` leaves the rest as the caller had it, and INOUT is the
    convention under which both sides hand that buffer back. A *scalar* the
    body only hands on is settled the same way when the callee has settled
    it: passed to a dummy declared or inferred ``intent(out)``/``inout`` it
    is written there, and INOUT here carries the value back -- ``cpoly``'s
    ``fxshft(l2, zr, zi, conv)`` passes ``conv`` straight to ``vrshft``,
    which sets it, and left UNKNOWN the translation never handed the flag
    back and reported every polynomial as a failure. Passed to a procedure
    with no body here it stays UNKNOWN. The scalar assignment rules stay
    ``_infer_write_only_intents``'s. The bodies read are every execution
    part under the subprogram, its internal procedures' included, because a
    host dummy an internal procedure writes is written. Repeated to a
    fixpoint, because a callee's inferred intent is what settles its
    caller's.

    ``external_intents`` are the use-associated procedures' dummies, read
    the same way: NJOY's ``intrf(e, gfx, ...)`` hands ``gfx`` to endf's
    ``terp1`` as its written ``y`` (INOUT here) and ``e``, ``int`` and
    elements of ``a`` to dummies terp1 only reads (IN here). Left UNKNOWN,
    the translation returned nothing and every caller lost the width. Only
    this pass reads them, not ``_infer_write_only_intents``: a scalar handed
    to a sibling's OUT is written where the call happens and the caller's
    elsewhere, which is INOUT, not the OUT a write-only reading of one
    conditional call would give.
    """
    by_name = {sub_name_of(s): s for s in subs}
    changed = True
    while changed:
        changed = False
        callee_intents = {**(external_intents or {}), **_callee_intents(records)}
        for record in records:
            candidates = [
                argument
                for argument in record["args"]
                if argument["intent"] == "UNKNOWN"
                and not argument.get("optional")
                and not argument.get("procedure")
            ]
            node = by_name.get(record["name"])
            if not candidates or node is None:
                continue
            exec_parts = walk(node, f03.Execution_Part)
            if not exec_parts:
                continue
            # The names this scope declares, so that a reference whose base is
            # none of them and not a subprogram of this file is taken for a
            # use-associated or external call whose variable actuals escape
            # (#33) -- the escaping-dummy rule the read-only proof rests on.
            variables = (
                {a["name"] for a in record["args"]}
                | {local["name"] for local in record.get("locals") or []}
                | {p["name"] for p in record.get("local_parameters") or []}
                | set(state_names or ())
            )
            escaping: set[str] = set()
            settled: set[str] = set()
            for exec_part in exec_parts:
                escaping |= _written_or_escaping(exec_part, sub_names, variables, callee_intents)
                settled |= _written_through_calls(exec_part, callee_intents)
            for argument in candidates:
                if argument["name"] not in escaping:
                    argument["intent"] = "IN"
                    argument["intent_inferred"] = "read-only"
                    changed = True
                elif _intent_inferable(argument.get("dtype")) and argument["name"] in settled:
                    # Written through a call this file can see -- ``cpoly``'s
                    # ``conv`` handed to ``vrshft``, which sets it. INOUT
                    # carries the value back. An array the body writes in
                    # place, whole or in part, is already settled by
                    # ``_infer_write_only_intents`` (which handles arrays now,
                    # not scalars only); what is left UNKNOWN here is an array
                    # only *passed on* to a procedure this file does not
                    # describe, whose fate is the callee's -- so a bare
                    # ``dims`` must not force it to INOUT (#33).
                    argument["intent"] = "INOUT"
                    argument["intent_inferred"] = "written"
                    changed = True


def _host_associate(
    subs: list[Any],
    records: list[dict[str, Any]],
    sub_names: set[str],
    state_names: set[str],
) -> None:
    """Mark internal procedures with their host and the host variables they use.

    An internal procedure -- one inside another subprogram's CONTAINS --
    reads and writes its host's variables without declaring them (host
    association). The translation passes those as extra trailing arguments,
    so the record has to say which they are: names used in the internal
    procedure's execution part that are not its own, but are declared by the
    host. As the pipeline's ``extract_interface`` does it.

    Two more things the record has to say, because a Python scalar goes in
    by value and comes back only if it is returned:

    * ``host_vars`` is transitive over the host's other internal procedures.
      ``fxshfr`` never names ``a1`` but calls ``calcsc``, which does; the
      translation's call passes the callee's host variables as trailing
      actuals, so the caller has to have received them -- without this it
      raised ``NameError`` on the first name it was never handed;
    * ``host_writes`` names the host variables the body may change (assigned,
      or handed to something that might write them), its callees' included.
      The translation returns those beside the procedure's own outputs and
      the call site takes them back, the way an INOUT dummy travels. Without
      it ``calcsc``'s ``a1 = b*f - a`` was computed into a local and dropped,
      and every routine of ``rpoly`` after it ran on the host's stale value.
    """
    parents: dict[int, Any] = {}
    for s in subs:
        for inner in walk(s, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
            if inner is not s:
                parents[id(inner)] = s
    internals: list[tuple[Any, dict[str, Any], set[str], set[str]]] = []
    for s, rec in zip(subs, records, strict=True):
        parent = parents.get(id(s))
        if parent is None:
            continue
        rec["host"] = sub_name_of(parent)
        exec_part = [c for c in s.children if isinstance(c, f03.Execution_Part)] or None
        if exec_part is None:
            continue
        used = set(names_in(exec_part))
        own = {a["name"] for a in rec["args"]}
        own |= {loc["name"] for loc in rec["locals"]}
        own |= {p["name"] for p in rec.get("local_parameters", [])}
        # A function's result variable is its own, not a local: when the host
        # declares the same name, the result shadows it, and reporting it as
        # host-associated passed it as a trailing actual the Fortran does not
        # have (translator #43, shared by both sides until relayed).
        if rec.get("result"):
            own.add(str(rec["result"]).lower())
        host_names: set[str] = set()
        parent_spec = next(
            (c for c in parent.children if isinstance(c, f03.Specification_Part)), None
        )
        if parent_spec is not None:
            for d in collect_decls(parent_spec):
                host_names |= {e["name"] for e in d["entities"]}
        parent_stmt = walk(parent, (f03.Subroutine_Stmt, f03.Function_Stmt))[0]
        if len(parent_stmt.children) > 2 and parent_stmt.children[2] is not None:
            host_names |= {str(n).lower() for n in walk(parent_stmt.children[2], f03.Name)}
        host_vars = sorted((used & host_names) - own - sub_names - state_names)
        if host_vars:
            rec["host_vars"] = host_vars
        internals.append((s, rec, own, host_names - sub_names - state_names))
    _host_closure(internals, sub_names, records)
    # Two internal procedures of different hosts with one name cannot both
    # be `def func` in one file.
    seen: dict[str, int] = {}
    for rec in records:
        seen[rec["name"]] = seen.get(rec["name"], 0) + 1
    for rec in records:
        if rec.get("host") and seen[rec["name"]] > 1:
            rec["emit_name"] = f"{rec['host']}__{rec['name']}"


def _host_closure(
    internals: list[tuple[Any, dict[str, Any], set[str], set[str]]],
    sub_names: set[str],
    records: list[dict[str, Any]],
) -> None:
    """Close ``host_vars`` over sibling calls and record ``host_writes``.

    ``internals`` carries each internal procedure's node, record, own names
    and the host names visible to it. A sibling is another internal
    procedure of the same host that this one calls or references; what the
    sibling needs from the host, this one has to be handed too, and what the
    sibling changes, this one changes. Both are fixpoints: siblings call
    each other in chains and cycles (``fxshfr`` -> ``quadit`` -> ``calcsc``
    -> ``nextk`` -> ...).
    """
    by_host: dict[str, dict[str, dict[str, Any]]] = {}
    for _, rec, _, _ in internals:
        by_host.setdefault(rec["host"], {})[rec["name"]] = rec
    siblings: dict[int, list[dict[str, Any]]] = {}
    written: dict[int, set[str]] = {}
    callee_intents = _callee_intents(records)
    for node, rec, _, _ in internals:
        parts = [c for c in node.children if isinstance(c, f03.Execution_Part)]
        referenced: set[str] = set()
        changes: set[str] = set()
        for part in parts:
            referenced |= {str(call.children[0]).lower() for call in walk(part, f03.Call_Stmt)}
            referenced |= {
                str(ref.children[0]).lower()
                for ref in walk(part, (f03.Part_Ref, f03.Function_Reference))
                if isinstance(ref.children[0], f03.Name)
            }
            changes |= _written_or_escaping(part, sub_names, callee_intents=callee_intents)
        same_host = by_host[rec["host"]]
        siblings[id(rec)] = [
            same_host[name]
            for name in sorted(referenced)
            if name in same_host and name != rec["name"]
        ]
        written[id(rec)] = changes
    changed = True
    while changed:
        changed = False
        for _, rec, own, host_names in internals:
            have = set(rec.get("host_vars") or ())
            for sibling in siblings[id(rec)]:
                extra = (set(sibling.get("host_vars") or ()) & host_names) - own - have
                if extra:
                    have |= extra
                    changed = True
            if have and have != set(rec.get("host_vars") or ()):
                rec["host_vars"] = sorted(have)
    for _, rec, _, _ in internals:
        written[id(rec)] &= set(rec.get("host_vars") or ())
    changed = True
    while changed:
        changed = False
        for _, rec, _, _ in internals:
            have = written[id(rec)]
            for sibling in siblings[id(rec)]:
                extra = (written[id(sibling)] & set(rec.get("host_vars") or ())) - have
                if extra:
                    have |= extra
                    changed = True
    for _, rec, _, _ in internals:
        if written[id(rec)]:
            rec["host_writes"] = sorted(written[id(rec)])


POINTER_TARGETS_DISAGREE = "pointer-assigned to components"
"""How a module pointer's conflict begins when its module associates it with
components allocated over different lower bounds (``_pointer_component_bounds``):
its bounds are the run's, which a reader looks up (``_f_state_lb``)."""

CONFLICTING_BOUNDS = "conflicting"
"""A module allocatable allocated with lower bounds that do not agree, or
with one no other subprogram can evaluate. A reference to it cannot be
shifted statically, and saying so is the only honest answer."""


def _free_names(node: Any) -> set[str]:
    """The names an expression reads, component names left out.

    ``idwbuff(1) % beg`` reads ``idwbuff``; ``beg`` is a component of its
    element and no name in any scope. A ``Data_Ref`` therefore contributes
    only its head.
    """
    if isinstance(node, f03.Name):
        return {str(node).lower()}
    if isinstance(node, f03.Data_Ref):
        return _free_names(node.children[0])
    found: set[str] = set()
    for child in getattr(node, "children", ()) or ():
        found |= _free_names(child)
    return found


def _subprogram_scopes(scope: Any) -> dict[int, tuple[set[str], bool]]:
    """ALLOCATE node id -> (names local to the allocating subprogram, whether
    a subprogram-level USE without ONLY makes every other name opaque).

    An inner subprogram is walked after its host, so a nested allocation
    ends up with the inner scope's names.
    """
    scopes: dict[int, tuple[set[str], bool]] = {}
    for sub in walk(scope, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
        local: set[str] = set()
        opaque = False
        for statement in walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt)):
            local |= {str(n).lower() for n in walk(statement, f03.Name)}
        for entity in walk(sub, f03.Entity_Decl):
            local.add(str(entity.children[0]).lower())
        for use in walk(sub, f03.Use_Stmt):
            only = use.children[4] if len(use.children) > 4 else None
            if only is None:
                opaque = True
            else:
                local |= {str(n).lower() for n in walk(only, f03.Name)}
        for allocation in walk(sub, f03.Allocation):
            scopes[id(allocation)] = (local, opaque)
    return scopes


def _module_allocate_bounds(
    scope: Any, state_names: set[str], visible: set[str]
) -> tuple[dict[str, Any], dict[str, str]]:
    """Module state -> the bounds its ALLOCATE gave it, module-wide, and
    name -> why two ALLOCATEs left it conflicting.

    ``allocate(x(ntot, 0:nspec))`` sets a lower bound the declaration does
    not carry, and the ALLOCATE is typically in an init routine while the
    references are in every other one. Without this each of those gets the
    blanket one-based shift and lands a slot off.

    A bound is usable only if every subprogram can evaluate it: a literal,
    a name visible module-wide, or an expression over such names
    (``-1 - buff_size`` with ``buff_size`` module state is the shift every
    reader can spell). A bound that reads a local or dummy of the
    allocating subprogram, or a name a subprogram-level USE brought in,
    cannot be; nor can two ALLOCATEs whose lower bounds disagree. Either
    leaves the name marked conflicting, and a reference to it refuses
    rather than shifting wrongly -- naming the two sites when there are
    two.
    """
    found: dict[str, Any] = {}
    sites: dict[str, tuple[list[str], int | None]] = {}
    conflicts: dict[str, str] = {}
    scopes = _subprogram_scopes(scope)
    allocations, redefiners = _state_redefiners(scope, state_names)
    for statement in walk(scope, f03.Allocate_Stmt):
        line = node_span(statement)[0]
        for allocation in walk(statement, f03.Allocation):
            _record_allocation(
                allocation, line, state_names, visible, scopes, found, sites, conflicts
            )
    # After every ALLOCATE is in: a name two of them already leave
    # conflicting keeps that reason.
    for statement in walk(scope, f03.Allocate_Stmt):
        line = node_span(statement)[0]
        for allocation in walk(statement, f03.Allocation):
            _record_redefined_bounds(allocation, line, allocations, redefiners, found, conflicts)
    _pointer_component_bounds(scope, state_names, visible, scopes, found, conflicts)
    return found, conflicts


def _pointer_component_bounds(
    scope: Any,
    state_names: set[str],
    visible: set[str],
    scopes: dict[int, tuple[set[str], bool]],
    found: dict[str, Any],
    conflicts: dict[str, str],
) -> None:
    """A module pointer associated with a whole component of a record of the
    module has that component's bounds (F2018 10.2.2.3: a pointer assigned
    without a bounds-spec takes the target's lower bounds).

    WAVEWATCH III's data modules allocate per grid, ``allocate
    (wadats(imod)%cg(0:nk+1, 0:nsea))``, and point the module's working
    names at the grid in use, ``cg => wadats(imod)%cg``. The module
    ALLOCATEs no ``cg`` itself, so every reader (``w3iope``'s ``cg(ik,
    is(1))``) took it from one and read a slot off. The bounds are taken
    when every pointer assignment of the name in the module targets a whole
    component (``=> null()`` aside) and every ALLOCATE of those components
    of the same variable (``wadats``'s ``cg``) in the module gives the same
    lower bounds, read as ``_record_allocation`` reads a module
    allocatable's; components allocated over different lower bounds leave
    the pointer conflicting (a reference refuses). A pointer the module
    ALLOCATEs itself keeps that ALLOCATE's."""

    def lowers(bounds: Any) -> Any:
        return [d["lb"] for d in bounds] if isinstance(bounds, list) else bounds

    components: dict[str, Any] = {}
    for statement in walk(scope, f03.Allocate_Stmt):
        line = node_span(statement)[0]
        for allocation in walk(statement, f03.Allocation):
            target = allocation.children[0]
            if not isinstance(target, f03.Data_Ref) or not isinstance(
                target.children[-1], f03.Name
            ):
                continue
            component = str(target.children[-1]).lower()
            one: dict[str, Any] = {}
            _record_allocation(
                allocation, line, {component}, visible, scopes, one, {}, {}, name=component
            )
            key = f"{_assigned_head(target)}%{component}"
            bounds = one.get(component, "ones")
            if lowers(components.get(key, bounds)) != lowers(bounds):
                bounds = CONFLICTING_BOUNDS
            components[key] = bounds
    if not components:
        return
    targets: dict[str, list[str | None]] = {}
    for statement in walk(scope, f03.Pointer_Assignment_Stmt):
        pointer, _, target = statement.children
        if not isinstance(pointer, f03.Name) or str(pointer).lower() not in state_names:
            continue
        if isinstance(target, f03.Intrinsic_Function_Reference) and str(target).lower() == "null()":
            continue
        whole = isinstance(target, f03.Data_Ref) and isinstance(target.children[-1], f03.Name)
        targets.setdefault(str(pointer).lower(), []).append(
            f"{_assigned_head(target)}%{str(target.children[-1]).lower()}" if whole else None
        )
    for name, named in targets.items():
        paths = [c for c in named if c is not None]
        if name in found or len(paths) != len(named) or any(c not in components for c in paths):
            continue
        bounds = [components[c] for c in paths]
        if any(b == CONFLICTING_BOUNDS or lowers(b) != lowers(bounds[0]) for b in bounds):
            found[name] = CONFLICTING_BOUNDS
            conflicts.setdefault(
                name,
                f"{POINTER_TARGETS_DISAGREE} {', '.join(sorted(set(paths)))}, allocated "
                "with lower bounds that do not agree",
            )
        elif bounds[0] != "ones":
            found[name] = bounds[0]


def _assigned_head(target: Any) -> str | None:
    """The variable an assignment's left side defines: ``is1%beg``,
    ``tab(j)``, ``a(i)%b`` all define (part of) their first name."""
    while isinstance(target, (f03.Data_Ref, f03.Part_Ref)):
        target = target.children[0]
    return str(target).lower() if isinstance(target, f03.Name) else None


def _state_redefiners(
    scope: Any, state_names: set[str]
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Module array -> subprogram -> the line of its last ALLOCATE of it,
    and module variable -> subprogram -> the line of its last assignment
    that defines it (a local or dummy of the same name is another entity).
    An inner subprogram's statements count for its host as well."""
    allocations: dict[str, dict[str, int]] = {}
    redefiners: dict[str, dict[str, int]] = {}
    for sub in walk(scope, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
        head = next(iter(walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))), None)
        if head is None:
            continue
        name = str(head.children[1]).lower()
        local = {str(n).lower() for n in walk(head, f03.Name)} - {name}
        for entity in walk(sub, f03.Entity_Decl):
            local.add(str(entity.children[0]).lower())
        for statement in walk(sub, f03.Allocate_Stmt):
            at = node_span(statement)[0] or 0
            for allocation in walk(statement, f03.Allocation):
                target = allocation.children[0]
                if isinstance(target, f03.Name):
                    held = allocations.setdefault(str(target).lower(), {})
                    held[name] = max(held.get(name, 0), at)
        for assignment in walk(sub, f03.Assignment_Stmt):
            defined = _assigned_head(assignment.children[0])
            if defined in state_names and defined not in local:
                at = node_span(assignment)[0] or 0
                held = redefiners.setdefault(defined, {})
                held[name] = max(held.get(name, 0), at)
    return allocations, redefiners


def _record_redefined_bounds(
    allocation: Any,
    line: int | None,
    allocations: dict[str, dict[str, int]],
    redefiners: dict[str, dict[str, int]],
    found: dict[str, Any],
    conflicts: dict[str, str],
) -> None:
    """A lower bound over module state a procedure redefines after the
    array's ALLOCATE is the value the ALLOCATE saw (F2018 9.7.1.2:
    redefining an entity of a bound expression afterwards does not change
    the bounds). MFC's m_weno allocates ``d_cbL_x(..., is1_weno%beg +
    weno_polyn:...)`` in its init routine and ``s_weno`` reassigns
    ``is1_weno``: re-evaluated at the reference, the bound reads the new
    ``beg``. No reader can spell it, so the name is left to the run
    (conflicting): the module that allocates it keeps the bounds beside
    it, a companion's reference refuses. A procedure that allocates the
    array again after its last assignment of the entity (an init routine
    setting ``buff_size`` and then allocating the grid over it) keeps the
    two in step and does not count."""
    target, shape = allocation.children[0], allocation.children[1]
    if not isinstance(target, f03.Name):
        return
    name = str(target).lower()
    if name not in found or found[name] == CONFLICTING_BOUNDS:
        return
    allocated = allocations.get(name) or {}
    for spec in walk(shape, f03.Allocate_Shape_Spec):
        low = spec.children[0]
        if low is None:
            continue
        for read in sorted(_free_names(low)):
            others = sorted(
                sub
                for sub, last in (redefiners.get(read) or {}).items()
                if allocated.get(sub, 0) <= last
            )
            if others:
                found[name] = CONFLICTING_BOUNDS
                conflicts.setdefault(
                    name,
                    f"allocated with lower bound {low} at line {line}, which reads {read}, "
                    f"and {', '.join(others)} redefines {read} without allocating {name} "
                    "again: the bounds are the ones the ALLOCATE evaluated",
                )
                return


def _depth_split(text: str, sep: str) -> list[str]:
    """``text`` split at ``sep`` outside parentheses."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [part.strip() for part in parts]


_ALLOCATE_TEXT = re.compile(r"^\s*(?:\d+\s+)?(?:if\s*\(.*\)\s*)?allocate\s*\((.*)\)\s*$", re.I)


def user_allocate_bounds(
    record: dict[str, Any], path: Path, root: Path, visible: set[str]
) -> dict[str, Any]:
    """``record`` with the lower bounds another module of the tree gives the
    module's allocatables: those it declares and never ALLOCATEs itself.

    MFC's m_riemann_state declares ``flux_src_rsx_vf(:,:,:,:)`` and
    m_riemann_solvers, which uses it, allocates it ``(-1:m, -1:n, -1:p,
    eqn_idx%adv%beg:sys_size)``: the bounds are that ALLOCATE's wherever it
    runs, and a reader here subscripting it from one lands off. A bound is
    taken when every name in its lower bounds is ``visible`` module-wide
    here and is not declared by the allocating file itself (its own
    variable, a dummy, a local: a different entity under the same name);
    otherwise, or when two allocating files disagree, the name is left
    conflicting and a reference to it refuses. The module's own ALLOCATE
    (``module_allocate_bounds`` already) wins over any of theirs."""
    from recast.fortran.tree import source_text, sources

    module = str(record.get("module") or "").lower()
    own = dict(record.get("module_allocate_bounds") or {})
    wanted = {
        str(s["name"]).lower()
        for s in record.get("module_state") or ()
        if (s.get("allocatable") or s.get("pointer")) and str(s["name"]).lower() not in own
    }
    if not module or not wanted:
        return record
    uses = re.compile(
        rf"^\s*use\s*(?:,\s*non_intrinsic\s*)?(?:::)?\s*{re.escape(module)}\b", re.I | re.M
    )
    found: dict[str, Any] = {}
    conflicts = dict(record.get("module_allocate_conflicts") or {})
    at: dict[str, str] = {}
    for other in sources(root):
        if other.resolve() == path.resolve():
            continue
        text = source_text(other)
        if not uses.search(text) or "allocate" not in text.lower():
            continue
        # joined statements, comments off
        joined: list[str] = []
        for line in text.splitlines():
            code = re.sub(r"!.*$", "", line) if "'" not in line and '"' not in line else line
            if joined and joined[-1].rstrip().endswith("&"):
                joined[-1] = joined[-1].rstrip()[:-1] + " " + code.strip().lstrip("&")
            else:
                joined.append(code)
        declared = {
            n.lower()
            for statement in joined
            if "::" in statement and not re.match(r"^\s*use\b", statement, re.I)
            for n in re.findall(r"[A-Za-z_]\w*", statement.split("::", 1)[1])
        }
        for statement in joined:
            match = _ALLOCATE_TEXT.match(statement)
            if not match:
                continue
            for item in _depth_split(match.group(1), ","):
                head = re.match(r"^(\w+)\s*\((.*)\)$", item, re.S)
                if not head or head.group(1).lower() not in wanted:
                    continue
                depth = 0
                for ch in head.group(2):
                    depth += {"(": 1, ")": -1}.get(ch, 0)
                    if depth < 0:
                        break
                if depth < 0:
                    # ``mom_sp(i)%sf(lo:m)``: a component of an element,
                    # not the array's own ALLOCATE
                    continue
                name = head.group(1).lower()
                bounds = []
                for spec in _depth_split(head.group(2), ","):
                    pieces = _depth_split(spec, ":")
                    low, high = (pieces[0], pieces[1]) if len(pieces) == 2 else ("1", pieces[0])
                    low = re.sub(r"^(-?\s*\d+)_\w+$", r"\1", low)
                    bounds.append({"lb": low, "ub": high})
                if all(d["lb"] == "1" for d in bounds):
                    continue
                site = f"{other.name}"
                names = {
                    n.lower()
                    for d in bounds
                    for n in re.findall(r"(?<![%\w])[A-Za-z_]\w*", d["lb"])
                }
                if any(n in declared or n not in visible for n in names):
                    conflicts.setdefault(
                        name,
                        f"allocated in {site} with lower bounds "
                        f"({', '.join(d['lb'] for d in bounds)}), which read a name this "
                        "module does not see as the same entity",
                    )
                    found[name] = CONFLICTING_BOUNDS
                    continue
                previous = found.get(name)
                if previous is not None and (
                    previous == CONFLICTING_BOUNDS
                    or [d["lb"] for d in previous] != [d["lb"] for d in bounds]
                ):
                    if previous != CONFLICTING_BOUNDS:
                        conflicts.setdefault(
                            name,
                            f"allocated with lower bounds ({', '.join(d['lb'] for d in previous)}) "
                            f"in {at[name]} and ({', '.join(d['lb'] for d in bounds)}) in {site}",
                        )
                    found[name] = CONFLICTING_BOUNDS
                    continue
                found[name] = bounds
                at.setdefault(name, site)
    if not found:
        return record
    return {
        **record,
        "module_allocate_bounds": {**found, **own},
        "module_allocate_conflicts": conflicts,
    }


def _record_allocation(
    allocation: Any,
    line: int | None,
    state_names: set[str],
    visible: set[str],
    scopes: dict[int, tuple[set[str], bool]],
    found: dict[str, Any],
    sites: dict[str, tuple[list[str], int | None]],
    conflicts: dict[str, str],
    name: str | None = None,
) -> None:
    """One ``x(lb:ub, ...)`` of an ALLOCATE into the module-wide record
    (``name``: a component's, recorded under its name)."""
    target, shape = allocation.children[0], allocation.children[1]
    if name is None:
        if not isinstance(target, f03.Name):
            return
        name = str(target).lower()
    if name not in state_names:
        return
    local, opaque = scopes.get(id(allocation), (set(), False))
    bounds: list[dict[str, str]] = []
    rebased = False
    unusable = False
    for spec in walk(shape, f03.Allocate_Shape_Spec):
        low, high = spec.children
        # A kind suffix comes off an integer literal (``0_i8``) and off
        # nothing else: a name has underscores of its own.
        text = "1" if low is None else re.sub(r"^(-?\s*\d+)_\w+$", r"\1", str(low))
        if text != "1":
            rebased = True
            if not re.fullmatch(r"-?\s*\d+", text):
                names = _free_names(low)
                if any(n in local for n in names) or (
                    opaque and any(n not in visible for n in names)
                ):
                    unusable = True
        bounds.append({"lb": text, "ub": str(high)})
    if not rebased:
        return
    lowers = [d["lb"] for d in bounds]
    previous = found.get(name)
    disagrees = previous is not None and (
        previous == CONFLICTING_BOUNDS or [d["lb"] for d in previous] != lowers
    )
    if disagrees and name not in conflicts and name in sites:
        first, at = sites[name]
        conflicts[name] = (
            f"allocated with lower bounds ({', '.join(first)}) at line {at} "
            f"and ({', '.join(lowers)}) at line {line}"
        )
    elif unusable and name not in conflicts:
        conflicts[name] = (
            f"allocated with lower bounds ({', '.join(lowers)}) at line {line}, "
            "which read a name only the allocating subprogram can see"
        )
    found[name] = CONFLICTING_BOUNDS if unusable or disagrees else bounds
    sites.setdefault(name, (lowers, line))
