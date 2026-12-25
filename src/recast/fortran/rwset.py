"""Per-block read and write sets.

Migrated from the source pipeline's ``pipeline/rwset.py``, Fortran half.
The original held both halves -- this analysis and a walk of the generated
Python -- in one file, together with the comparison between them. Only this
half is analysis of the source, so only this half is a Frontend's job; the
Python walk and the comparison are a Verifier's, and live there.

What the split buys: the sets this produces land in ``Facts`` and can be
compared against *any* target language by a Verifier that never learns
Fortran. What it costs is nothing, because the two halves only ever met
through a set equality.

Block ids come from ``chunk``, so a mismatch names the same piece of code
every other stage names.

The analysis is deliberately syntactic and slightly over-approximate in one
direction: an unrecognised statement falls back to "every name in it is a
read". A spurious read makes a block fail the cross-check and go to the agent
queue, which is recoverable; a missed write does not, so nothing here is
allowed to under-report one.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

from recast.fortran._parse import f03, f08, walk
from recast.fortran.chunk import chunk_subprogram
from recast.fortran.intrinsics import ALL as INTRINSICS
from recast.fortran.intrinsics import STATE_QUERY, TRANSFORMATIONAL
from recast.fortran.semantics import (
    DERIVED_TYPE_MARKER,
    Semantics,
    Unanalyzable,
    for_subprogram,
)

KIND_ARG_FNS = frozenset(
    {"real", "dble", "int", "nint", "aint", "anint", "floor", "ceiling", "cmplx", "float"}
)
"""Conversions whose KIND argument is a kind name, not a value.

``real(x, r8)`` reads ``x`` and not ``r8``. Counting the kind as a read is the
one over-approximation that would fire on nearly every line of model physics.
The rule has to match the emitter's exactly, which is the pipeline's #37: a
``kind=`` keyword anywhere, the second positional of a two-argument
conversion -- except ``cmplx``, whose second is the imaginary part -- and
``cmplx``'s third positional.
"""


INTRINSIC_OUT_ARGUMENTS: dict[str, dict[str, Any]] = {
    "system_clock": {
        "arg_names": ["count", "count_rate", "count_max"],
        "out_positions": [0, 1, 2],
        "read_positions": [],
    },
    "cpu_time": {
        "arg_names": ["time"],
        "out_positions": [0],
        "read_positions": [],
    },
}
"""Intrinsic subroutines the translation spells, by the standard's intents:
``SYSTEM_CLOCK(COUNT, COUNT_RATE, COUNT_MAX)`` writes all three and reads
none, ``CPU_TIME(TIME)`` writes its one. Taken only where the tree declares
no procedure of the name."""


def _without_kind_argument(fname: str, items: list[Any]) -> list[Any]:
    """The actuals of a conversion that are values, the KIND name dropped."""
    kept = []
    for at, item in enumerate(items):
        if isinstance(item, f03.Actual_Arg_Spec) and str(item.children[0]).lower() == "kind":
            continue
        if len(items) == 2 and at == 1 and fname != "cmplx":
            continue
        if fname == "cmplx" and len(items) == 3 and at == 2:
            continue
        kept.append(item)
    return kept


@dataclass(frozen=True)
class Scope:
    """Everything the analysis needs that is not in the statement itself.

    The pipeline this came from kept all five as module globals that the
    command line filled in, which meant the read/write sets of a file depended
    on which file had been processed before it.
    """

    subprograms: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Name -> interface record, for procedures defined alongside this one."""

    generics: dict[str, list[str]] = field(default_factory=dict)
    """Generic name -> specific names, for call dispatch."""

    ranks: dict[str, int] = field(default_factory=dict)
    """Symbol -> declared rank. A local named ``sum`` shadows the intrinsic."""

    chars: frozenset[str] = frozenset()
    """Character-typed symbols. ``write(buf, ...)`` to one of these is a write."""

    file_units: frozenset[str] = frozenset()
    """Unit variables an OPEN in this body connects to a file.

    ``interface.file_units``. A WRITE to one of them is translated -- the
    records go in the file -- so it reads its item list; a WRITE anywhere
    else is the log stub, which reads nothing. The two sides have to draw the
    line in the same place or every such block disagrees.
    """

    semantics: Semantics | None = None
    """Type and shape answers, for the questions dispatch needs.

    Optional so a caller can still build a ``Scope`` by hand; without it a
    generic call is treated as an unresolved external, which is the
    conservative reading rather than a guess.
    """

    dummy_procedures: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Dummy procedure argument -> the interface record it was declared with.

    ``procedure(func) :: fcn`` makes ``call fcn(...)`` a call whose argument
    intents are stated by the abstract interface ``func``. Without them the
    call falls to the unresolved-external reading -- every actual read, none
    written -- which loses the write the callback exists to make.
    """

    externals: dict[str, dict[str, Any]] = field(default_factory=dict)
    allocated_dims: dict[str, Any] = field(default_factory=dict)
    """Module allocatable -> the bounds its ALLOCATE gave it module-wide
    (``interface``'s ``module_allocate_bounds``, this module's record over
    its companions', the way the translation merges them). A subscript of
    such an array is shifted by that bound on the target side and reads
    its names; the declaration's ``(:)`` says nothing. A conflicting name
    is left out: the translation refuses that block, so it is not compared."""
    alias_dims: dict[str, Any] = field(default_factory=dict)
    """An ``associate`` alias -> the dims of the component it selects, so a
    subscript of the alias reads the component's lower-bound names the way
    the translation spells them. Filled while the construct is visited."""
    """Procedures with no source here, and which arguments they write.

    ``{"endrun": {"out_positions": []}}``. Operator-supplied, like intent
    overrides: without it a call to an unanalyzed procedure has to be treated
    as reading its arguments and writing none, which is wrong in whichever
    direction the procedure actually behaves.
    """


def scope_for(
    record: dict[str, Any],
    sub_name: str,
    *,
    externals: dict[str, dict[str, Any]] | None = None,
    companions: tuple[dict[str, Any], ...] = (),
) -> Scope:
    """Build a ``Scope`` for one subprogram out of an ``interface.extract`` record."""
    from recast.fortran.interface import subprogram_key

    by_key = {subprogram_key(s): s for s in record["subprograms"]}
    sub = (
        by_key[sub_name]
        if sub_name in by_key
        else next(s for s in record["subprograms"] if s["name"] == sub_name)
    )
    # Keyed by the *bare* name, because that is the spelling a call site uses
    # and every question this scope answers about ``subprograms`` is "is this
    # name a call rather than an array". ``subprogram_key`` qualifies an
    # internal procedure with its host -- right for selecting one to analyse,
    # and wrong here: ``frobenius_norm_companion`` is filed under
    # ``qr_algeq_solver/frobenius_norm_companion``, so the bare lookup missed
    # it and the call was scored as an array-element *read*. The translation
    # counts it as a call on the other side, so the two sides disagreed on
    # every block that calls a host-associated procedure.
    subs = {s["name"]: s for s in record["subprograms"]}
    # Host association: inside a host, and inside its other internal
    # procedures, the host's internals shadow any same-named procedure --
    # two hosts may each contain a ``func``, and the bare-name table above
    # kept whichever came last, with the other host's variables.
    scope_host = sub.get("host") or sub["name"]
    for s in record["subprograms"]:
        if s.get("host") == scope_host:
            subs[s["name"]] = s
    # An explicit interface is the shape a procedure dummy calls through:
    # ``call func(x, val)`` binds its actuals the way a call to a known
    # procedure does, or ``val`` is counted read where the callee wrote it.
    for name, body in (record.get("interfaces") or {}).items():
        subs.setdefault(name, body)

    ranks: dict[str, int] = {}
    chars: set[str] = set()
    # Outermost first, so the innermost declaration is the one that stands:
    # cpoly's local array ``pi`` shadows the module parameter ``pi``, and with
    # the module's entries written last the local came out rank 0 -- which
    # made ``pi(i) = opi(i)`` look like a statement-function definition and
    # dropped the write. An internal procedure sees its host's dummies and
    # locals between the module's and its own (host association).
    host = next(
        (s for s in record["subprograms"] if s["name"] == sub.get("host") and not s.get("host")),
        None,
    )
    declared: list[dict[str, Any]] = [
        *record["module_parameters"],
        *record["module_state"],
        *((*host["args"], *host["locals"], *host["local_parameters"]) if host else ()),
        *sub["local_parameters"],
        *sub["locals"],
        *sub["args"],
    ]
    for entry in declared:
        name = entry["name"]
        ranks[name] = len(entry.get("dims") or [])
        if entry.get("dtype") == "str":
            chars.add(name)
        else:
            chars.discard(name)
    if sub["result"] is not None:
        ranks.setdefault(sub["result"], len(sub["result_dims"] or []))
        # ``character(len=n) function str(i)`` writes its result the way any
        # other character variable is written -- ``write(str, '(i0)') i`` --
        # and the result variable is declared by the function statement
        # rather than by a declaration this loop walked.
        if sub.get("result_dtype") == "str":
            chars.add(sub["result"])

    interfaces = record.get("interfaces") or {}
    dummy_procedures = {
        argument["name"]: interfaces[argument["interface"]]
        for argument in sub["args"]
        if argument.get("procedure") and argument.get("interface") in interfaces
    }

    allocated: dict[str, Any] = {}
    for companion in companions:
        for name, bounds in (companion.get("module_allocate_bounds") or {}).items():
            allocated[name] = (
                "conflicting" if name in allocated and allocated[name] != bounds else bounds
            )
    allocated.update(record.get("module_allocate_bounds") or {})
    shadowed = {a["name"] for a in sub["args"]} | {loc["name"] for loc in sub.get("locals") or ()}
    allocated = {
        name: bounds
        for name, bounds in allocated.items()
        if name not in shadowed and isinstance(bounds, list)
    }

    return Scope(
        subprograms=subs,
        dummy_procedures=dummy_procedures,
        allocated_dims=allocated,
        generics=dict(record["generics"]),
        ranks=ranks,
        chars=frozenset(chars),
        file_units=frozenset(sub.get("file_units") or ()),
        semantics=for_subprogram(
            record,
            sub_name,
            companions=companions,
            imported_dtypes=record.get("use_imported_dtypes") or {},
        ),
        externals=dict(externals or {}),
    )


def _selector_dims(selector: Any, scope: Scope) -> Any:
    """The dims of ``root%component`` -- allocated where the frontend saw an
    ALLOCATE, declared otherwise -- for an associate alias to inherit."""
    semantics = scope.semantics
    if semantics is None or not isinstance(selector, f03.Data_Ref):
        return None
    if len(selector.children) != 2:
        return None
    root, component = selector.children
    if isinstance(component, f03.Part_Ref):
        component = component.children[0]
    declared = semantics.declaration(str(root).lower()) or {}
    match = re.match(r"UNKNOWN\(TYPE\((\w+)\)\)", str(declared.get("dtype", "")), re.I)
    if match is None:
        return None
    record = semantics.types.get(match.group(1).lower(), {}).get(str(component).lower())
    if not record:
        return None
    return record.get("allocated_dims") or record.get("dims")


def _subscript_items(arglist: Any) -> list[Any]:
    if arglist is None:
        return []
    return list(arglist.children) if hasattr(arglist, "children") else [arglist]


def _bare_section(item: Any) -> bool:
    """``:`` alone -- the whole axis, no edge spelled."""
    return isinstance(item, f03.Subscript_Triplet) and all(c is None for c in item.children)


def _designator_base(designator: Any) -> str | None:
    """The variable a designator names: ``a`` of ``a``, ``a(i)``, ``a%b(i)``."""
    while isinstance(designator, (f03.Part_Ref, f03.Data_Ref)):
        designator = designator.children[0]
    return str(designator).lower() if isinstance(designator, f03.Name) else None


def written_names(statements: Any, functions: Collection[str] = ()) -> set[str]:
    """Every variable a statement list may store to, by the name at its base.

    Assignment targets, the actuals of every CALL (whatever the callee does
    with them) and of every reference to one of ``functions``, the unit of a
    WRITE (an internal one assigns it), READ items, DO variables, ALLOCATE
    and DEALLOCATE objects. Over-approximate on purpose: it decides where an
    ASSOCIATE name has to be written through to its selector, and which
    SAVEd locals outlive a call, and a name wrongly left out of it is a
    write the translation drops.

    A store to an ASSOCIATE name is a store to its selector's variable as
    well, and both are counted: ``associate (t => cnt); t = t + 1`` changes
    ``cnt``, and counted as a store to ``t`` alone, the SAVEd ``cnt`` was
    re-initialized at every call (FNP-D0014 through an associate name). A
    parenthesized name is only a function reference where the caller says
    so -- this has no declarations, and ``a(i)`` is an element far more
    often -- which is what ``functions`` is for.
    """
    return {name for target in _stores(statements, functions) for name in store_chain(target)}


def written_through_names(statements: Any, functions: Collection[str] = ()) -> set[str]:
    """The variables a statement list stores to through an ASSOCIATE name:
    ``g`` of ``associate (t => g); t = t + 1``.

    What a body's own targets do not say. The frontend's module-state
    record read ``t`` there, found no module variable, and left ``g`` off
    the subprogram's ``global`` line, so the respelled ``g = (g + 1.0)``
    made ``g`` a function local and raised ``UnboundLocalError``.
    """
    return {name for target in _stores(statements, functions) for name in store_chain(target)[1:]}


def store_chain(designator: Any) -> list[str]:
    """The name a store's target is at its base, then -- where that is an
    associate name -- its selector's variable, and so on outwards."""
    chain: list[str] = []
    base, node = _designator_base(designator), designator
    while base is not None:
        chain.append(base)
        construct = associated_by(node, base)
        if construct is None:
            break
        base, node = _designator_base(associations(construct)[base]), construct
    return chain


def _stores(statements: Any, functions: Collection[str]) -> list[Any]:
    """The targets ``written_names`` reads, as designators."""
    stores: list[Any] = []
    add = stores.append
    for statement in statements:
        for assignment in walk(statement, (f03.Assignment_Stmt, f03.Pointer_Assignment_Stmt)):
            add(assignment.children[0])
        for call in walk(statement, f03.Call_Stmt):
            for item in _subscript_items(call.children[1]):
                add(item.children[1] if isinstance(item, f03.Actual_Arg_Spec) else item)
        for reference in walk(statement, (f03.Part_Ref, f03.Function_Reference)):
            if str(reference.children[0]).lower() not in functions:
                continue
            for item in _subscript_items(reference.children[1]):
                item = item.children[1] if isinstance(item, f03.Actual_Arg_Spec) else item
                if isinstance(item, (f03.Name, f03.Part_Ref, f03.Data_Ref)):
                    add(item)
        for write in walk(statement, f03.Write_Stmt):
            for spec in walk(write.children[0], f03.Io_Control_Spec):
                keyword, value = spec.children
                if keyword is None or str(keyword).upper() == "UNIT":
                    add(value)
                    break
        for read in walk(statement, f03.Read_Stmt):
            items = read.children[2] if len(read.children) > 2 else None
            for name in walk(items, f03.Name):
                add(name)
        for control in walk(statement, f03.Loop_Control):
            if control.children[1] is not None:
                add(control.children[1][0])
        for allocation in walk(statement, (f03.Allocation, f03.Deallocate_Stmt)):
            if isinstance(allocation, f03.Allocation):
                add(allocation.children[0])
            else:
                for name in walk(allocation, f03.Name):
                    add(name)
    return stores


def associations(construct: Any) -> dict[str, Any]:
    """An ASSOCIATE construct's own associations: name -> selector."""
    return {
        str(alias).lower(): selector
        for alias, _, selector in (a.children for a in walk(construct.children[0], f03.Association))
    }


def associated_by(node: Any, name: str) -> Any | None:
    """The innermost ASSOCIATE construct around ``node`` that makes ``name``
    an associate name, or ``None`` where ``name`` is the variable itself.

    A nested construct's name shadows an outer one's; a selector is read in
    the scope outside its own construct, so resolving one goes on from the
    construct's parent, not from the selector.
    """
    parent = getattr(node, "parent", None)
    while parent is not None:
        if isinstance(parent, f03.Associate_Construct) and name in associations(parent):
            return parent
        parent = getattr(parent, "parent", None)
    return None


def names_used(construct: Any) -> set[str]:
    """The names an ASSOCIATE construct uses, its own bindings aside: not the
    alias an association introduces, nor a component's name after ``%``. The
    translation binds only these, and this side counts only their bindings."""
    named = {id(found.children[0]) for found in walk(construct, f03.Association)}
    for ref in walk(construct, f03.Data_Ref):
        for part in ref.children[1:]:
            named.add(id(part.children[0] if isinstance(part, f03.Part_Ref) else part))
    return {str(found).lower() for found in walk(construct, f03.Name) if id(found) not in named}


def written_through(construct: Any, semantics: Semantics | None) -> dict[str, Any]:
    """The associations of an ASSOCIATE construct that are spelled as their
    selector: associate name -> selector.

    ``associate (t => x)`` makes ``t`` another name for the variable ``x``:
    a store to ``t`` is a store to ``x`` and a store to ``x`` changes ``t``.
    Bound once as a Python local, ``t = x``, the two drift apart the moment
    either is written -- ``t = t + 1`` rebound the local and left ``x`` as it
    was (FNP-D0015). So where the body writes the name or its variable, the
    translation spells the name as the selector throughout the body instead,
    and this function is the one place that decides where: the emitter and
    the read/write sets above have to draw the line identically.

    Only a scalar *variable* is spelled that way -- a name, an array element,
    a structure component -- and only when nothing the selector's subscripts
    read is written in the body, because a selector is evaluated once, at
    the ASSOCIATE, and a respelled one is evaluated wherever it is read. An
    array selector binds a NumPy view, which writes through already.
    """
    if semantics is None or not construct.children:
        return {}
    body = [
        child
        for child in construct.children
        if not isinstance(child, (f03.Associate_Stmt, f03.End_Associate_Stmt))
    ]
    written = written_names(body)
    parameters = {p["name"] for p in semantics.subprogram.get("local_parameters") or ()} | {
        p["name"] for p in semantics.module.get("module_parameters") or ()
    }
    found: dict[str, Any] = {}
    for association in walk(construct.children[0], f03.Association):
        alias, _, selector = association.children
        name, base = str(alias).lower(), _designator_base(selector)
        if base is None or (name not in written and base not in written):
            continue
        if base in parameters or not scalar_variable(selector, semantics):
            continue
        subscripts = [
            part.children[1]
            for part in [selector, *walk(selector, f03.Part_Ref)]
            if isinstance(part, f03.Part_Ref)
        ]
        if any(str(n).lower() in written for s in subscripts for n in walk(s, f03.Name)):
            continue
        found[name] = selector
    return found


def scalar_variable(designator: Any, semantics: Semantics) -> bool:
    """Whether a designator certainly names one scalar variable.

    A declared scalar, an element of a declared array, or a structure
    component the type record says is scalar -- or an element of one it
    says is an array. ``Semantics.rank`` reads a bare component as scalar
    whatever its type declares, which is the right default for an
    expression and the wrong one here: ``associate (cp => inst%cp)`` over an
    array component is a view, and respelling it would be harmless while
    refusing it would not.
    """
    base = _designator_base(designator)
    declared = semantics.declaration(base) if base is not None else None
    if declared is None or declared.get("procedure"):
        return False
    if isinstance(designator, f03.Name):
        return not declared.get("dims")
    if isinstance(designator, f03.Part_Ref):
        if not semantics.is_array(base or ""):
            return False  # a function reference, or a substring
    elif isinstance(designator, f03.Data_Ref):
        last = designator.children[-1]
        if len(designator.children) != 2 or declared.get("dims"):
            return False
        component = str(last.children[0] if isinstance(last, f03.Part_Ref) else last).lower()
        match = re.match(r"UNKNOWN\(TYPE\((\w+)\)\)", str(declared.get("dtype", "")), re.I)
        record = semantics.types.get(match.group(1).lower(), {}).get(component) if match else None
        if not record:
            return False
        dims = record.get("allocated_dims") or record.get("dims")
        if isinstance(last, f03.Name):
            return not dims
        if not dims:
            return False  # a substring of a character component
    else:
        return False
    try:
        return semantics.rank(designator) == 0
    except Unanalyzable:
        return False


LENGTH_TEXT = re.compile(r"(?!.*[A-Za-z_]\w*\s*\()[\w\s+\-*/()]+")
"""A declared CHARACTER length made of names, numbers and arithmetic only:
``len=len(s)`` or ``len=max(n, 1)`` is computed where the variable is
created, which nothing redoes."""


def declared_length(name: str, semantics: Semantics | None) -> str | None:
    """The length a CHARACTER variable is fitted to on assignment, as source
    text: digits, arithmetic over named constants, or ``*`` for an assumed
    length the variable carries in; ``None`` for no fitting.

    ``*`` is only an answer for a scalar dummy the caller passes in -- an
    ``intent(out)`` one never reaches the callee under the return
    convention -- and a deferred length ``len=:`` is whatever was last
    stored. The emitter spells the answer and the read/write sets count
    what it reads, so both take it from here (FNP-D0021).
    """
    declared = semantics.declaration(name) if semantics is not None else None
    if declared is None or declared.get("dtype") != "str":
        return None
    length = str(declared.get("char_len") or "").strip()
    if length.isdigit():
        return length
    if length == "*":
        arguments = semantics.subprogram["args"] if semantics is not None else []
        argument = next((a for a in arguments if a["name"] == name), None)
        if argument is None or argument["intent"] == "OUT" or declared.get("dims"):
            return None
        return length
    if not length or length == ":" or not LENGTH_TEXT.fullmatch(length):
        return None
    depth = 0
    for character in length:
        depth += {"(": 1, ")": -1}.get(character, 0)
        if depth < 0:
            return None
    return length if depth == 0 else None


def fitted_length(target: Any, value: Any, semantics: Semantics | None) -> str | None:
    """``declared_length`` of what a store to ``target`` fits: a CHARACTER
    scalar, an element, section or the whole of a CHARACTER array, or a
    CHARACTER component of a derived-type object. A substring is none of
    those, nor is an internal WRITE (``value`` ``None``) to an array, whose
    records are its elements.

    Whether the value is fitted as one string or element by element is the
    emitter's, from the value's rank: ``a = b`` of a ``len=2`` ``b`` into a
    ``len=4`` ``a`` pads every element, where the whole-array store from a
    scalar was the only array store fitted and ``a(1) // '|'`` was ``xy|``
    for gfortran's ``xy  |``."""
    if semantics is None:
        return None
    if isinstance(target, f03.Data_Ref):
        return _component_length(target, semantics)
    if not isinstance(target, (f03.Name, f03.Part_Ref)):
        return None
    name = _designator_base(target)
    declared = semantics.declaration(name) if name is not None else None
    if name is None or declared is None:
        return None
    dims = declared.get("dims")
    if isinstance(target, f03.Part_Ref) and not dims:
        return None  # a substring of a scalar
    try:
        rank = semantics.rank(target)
        if value is not None:
            semantics.rank(value)
    except Unanalyzable:
        return None
    if dims and value is None and rank != 0:
        # An internal WRITE to a whole array or a section. One to an
        # element is one record, and fills it: ``associate (c => a(2));
        # write (c, '(i3)') 42`` is `` 42   `` in a ``len=6`` ``a``.
        return None
    return declared_length(name, semantics)


def _component_length(target: Any, semantics: Semantics) -> str | None:
    """The declared length of the CHARACTER component ``t%nm`` names, or of
    an element or the whole of a CHARACTER array component, found through
    the types the frontend recorded.

    A component holds its declared length as a variable does: gfortran's
    ``len(t%nm)`` of a ``character(len=8) :: nm`` is 8 after ``t%nm = 'ab'``,
    where the store was never fitted and the Python said 2 (FNP-D0021).
    Only a length of digits or of named constants is one: a type parameter
    is not known here. A component reached through an array of objects is
    left alone, as is anything whose type this file does not describe.
    """
    parts = list(target.children)
    base = _designator_base(parts[0])
    if base is None or len(parts) < 2:
        return None
    declared = semantics.declaration(base)
    type_name = semantics.derived_type_of(base)
    if declared is None or type_name is None or declared.get("dims"):
        return None
    record: dict[str, Any] | None = None
    for position, part in enumerate(parts[1:], start=1):
        name = part.children[0] if isinstance(part, f03.Part_Ref) else part
        if not isinstance(name, f03.Name) or type_name is None:
            return None
        record = semantics.types.get(type_name, {}).get(str(name).lower())
        if record is None:
            return None
        last = position == len(parts) - 1
        if not last:
            if record.get("dims"):
                return None
            match = DERIVED_TYPE_MARKER.match(str(record.get("dtype") or ""))
            type_name = match.group(1).lower() if match else None
        elif isinstance(part, f03.Part_Ref) and not record.get("dims"):
            return None  # a substring of a scalar component
    if record is None or record.get("dtype") != "str":
        return None
    length = str(record.get("char_len") or "").strip()
    if length.isdigit():
        return length
    names = re.findall(r"[A-Za-z_]\w*", length)
    if (
        not names
        or not LENGTH_TEXT.fullmatch(length)
        or not all(n.lower() in semantics.parameters for n in names)
    ):
        return None
    return length


def returned_length(formal: dict[str, Any], actual: Any, semantics: Semantics | None) -> str | None:
    """``fitted_length`` of the caller's ``actual`` that what an
    ``intent(out)`` ``len=*`` dummy hands back is fitted to, or ``None``.

    The dummy has the actual's length, and the return convention never
    hands that length in: the callee's ``s = 'hello'`` came back as five
    characters, and a caller's ``character(len=8)`` bound to it had ``len``
    5 where gfortran has 8 (FNP-D0021). A dummy of any other intent was
    passed the caller's value, and fitted to its length in the callee.
    """
    if formal.get("intent") != "OUT" or str(formal.get("char_len") or "").strip() != "*":
        return None
    return fitted_length(actual, None, semantics)


def fitted_length_reads(target: Any, value: Any, semantics: Semantics | None) -> set[str]:
    """What fitting a store to ``target`` reads: the named constants of its
    length, or -- an assumed length -- the variable's own."""
    return length_reads(fitted_length(target, value, semantics), target)


def length_reads(length: str | None, target: Any) -> set[str]:
    """What fitting to ``length``, a store to ``target``, reads."""
    if length is None:
        return set()
    if length == "*":
        return {str(_designator_base(target))}
    return {token.lower() for token in re.findall(r"[A-Za-z_]\w*", length)}


def bound_reads(dims: Any, subscripts: list[Any] | None = None) -> set[str]:
    """The names a subscript list reads through the declared lower bounds of
    the axes it indexes.

    ``rho(bounds%begp:bounds%endp, ...)`` then ``rho(p, ic)``: the element's
    address is ``p - bounds%begp``, which the translation spells out and the
    source computes silently. Both sides read ``bounds``. Per axis, the way
    the translation spells it: an element or a section with an edge is
    shifted by the axis's origin and reads the names in it; a bare ``:`` is
    emitted as ``:`` and reads nothing (``bmatrix(begc:endc, :, :)`` over
    an axis declared ``-nlevsno+1:`` does not read ``nlevsno``, and the
    gate said it did -- #107). With no subscript list, every axis counts,
    which is what an associate alias's dims need before the body is read.
    """
    found: set[str] = set()
    for axis, dim in enumerate(dims or ()):
        if subscripts is not None and (axis >= len(subscripts) or _bare_section(subscripts[axis])):
            continue
        lower = str(dim.get("lb") or "").strip()
        if not lower or re.fullmatch(r"-?\d+", lower):
            continue
        for token in re.findall(r"[A-Za-z_]\w*", lower.split("%", 1)[0]):
            name_ = token.lower()
            if name_ in INTRINSICS or name_ in STATE_QUERY or name_ in TRANSFORMATIONAL:
                continue
            # A local, a dummy, or a use-imported parameter (``nlevsno``):
            # the translation spells each of them in the shift.
            found.add(name_)
    return found


def lower_bound_reads(name: str, scope: Scope, subscripts: list[Any] | None = None) -> set[str]:
    """``bound_reads`` for a plain array or an associate alias, by name.

    A declared lower bound over a variable the body can change is read
    once, on entry, into a local of the translation's own (``captured``);
    a subscript over it reads that local and not the variable, and so does
    the source, whose bounds were fixed on entry (F2018 10.1.11)."""
    semantics = scope.semantics
    if semantics is None:
        return set()
    dims = scope.alias_dims.get(name) or scope.allocated_dims.get(name)
    if not dims:
        declared = (semantics.declaration(name) or {}).get("dims") or ()
        dims = [{**d, "lb": "1"} if captured(d.get("lb"), semantics) else d for d in declared]
    return bound_reads(dims, subscripts)


def captured(lower: Any, semantics: Semantics) -> bool:
    """Whether an array's lower bound is held in a local of its own.

    An array's bounds are the values its bound expressions had when it came
    into being -- on entry for an explicit-shape dummy or an automatic
    local (F2018 10.1.11), at its ALLOCATE for an allocatable (F2018
    9.7.1.2) -- and redefining a variable they name does not move them.
    Where the subprogram can redefine one, the translation reads the bound
    into a local then, and every subscript and inquiry reads that; where it
    cannot, the bound text is as good as its value and is spelled as it
    always was. A literal is neither.
    """
    text = str(lower or "").strip()
    return bool(text) and not re.fullmatch(r"-?\d+", text) and not kept_from_entry(text, semantics)


def kept_from_entry(text: str, semantics: Semantics) -> bool:
    """Whether every variable a bound expression names keeps its value.

    An array's bounds are the values its bound expressions had on entry,
    and redefining a variable they name does not change them (F2018
    10.1.11). So ``a(1:n)`` of an ``a(n)`` whose body has since set
    ``n = n - 4`` can be empty, and its stop edge, below zero, counts
    from the end -- ``sum(a(1:n))`` with ``n`` gone from 3 to -1 summed
    three elements, not none. A name is kept when this subprogram cannot
    have changed it: an intent(in) dummy, declared or inferred read-only;
    a local the body never stores; module state the subprogram does not
    write; a constant, and anything else the record does not list as a
    variable. An array named inside an inquiry keeps its shape.
    """
    subprogram = getattr(semantics, "subprogram", None) or {}
    dummies = {a["name"].lower(): a for a in subprogram.get("args") or ()}
    variables = {v["name"].lower(): v for v in subprogram.get("locals") or ()}
    written = {str(n).lower() for n in subprogram.get("module_state_written") or ()}
    for match in re.finditer(r"\b([a-z_]\w*)\b(?!\s*\()", text.lower()):
        name = match.group(1)
        if name in dummies:
            if dummies[name].get("dims") or semantics.is_array(name):
                continue
            if str(dummies[name].get("intent", "")).upper() != "IN":
                return False
        elif name in variables:
            if variables[name].get("written"):
                return False
        elif name in written:
            return False
    return True


def component_bound_reads(data_ref: Any, scope: Scope) -> set[str]:
    """``root%comp(subs)``: what its subscripts read through the component's
    allocated -- or declared -- lower bounds, resolved the way the
    translation resolves them (``_component_dims``: the root's type record,
    the component's ``allocated_dims``). ELM's ``col_pp%z(c, 1)`` is
    ``z[c - 1, (1) - (-nlevsno + 1)]`` on the target side, a read of
    ``nlevsno`` the source made through the declaration alone; counted
    only for aliases before, so every direct component subscript over a
    rebased axis failed the gate (#107)."""
    if not isinstance(data_ref, f03.Data_Ref) or len(data_ref.children) != 2:
        return set()
    component = data_ref.children[1]
    if not (isinstance(component, f03.Part_Ref) and component.children[1] is not None):
        return set()
    dims = _selector_dims(data_ref, scope)
    if not dims:
        return set()
    return bound_reads(dims, _subscript_items(component.children[1]))


def expr_reads(node: Any, scope: Scope) -> set[str]:
    """Every symbol an expression reads.

    A name that is a declared local or dummy is a read even when it collides
    with an intrinsic -- Fortran lets a variable named ``sum`` shadow the
    function, and treating that as a call loses a real dataflow edge.
    """
    if isinstance(node, type):
        # fparser hangs the *class* ``Int_Literal_Constant`` under a
        # ``Data_Edit_Desc`` (``I4.4`` in a FORMAT statement); it is not a
        # node, and iterating its ``children`` property raised a TypeError
        # that stopped the read/write analysis of every module with such a
        # format (ELM's histFileMod).
        return set()

    reads: set[str] = set()
    if node is None or isinstance(node, str):
        return reads

    if isinstance(node, f03.Name):
        name = str(node).lower()
        if name in scope.ranks:
            return {name}
        if name not in STATE_QUERY and name not in TRANSFORMATIONAL:
            if (
                name not in scope.subprograms
                and name not in scope.generics
                and name not in scope.externals
            ):
                reads.add(name)  # an arg-less function reference parses as a bare Name
        return reads

    bound_reference = _bound_reference(node, scope)
    if bound_reference is not None:
        # ``obj%f(items)`` as a value: what the binding's procedure reads
        # -- the actuals, and the object when it is the passed-object
        # dummy (not under ``nopass``); a function reference the binding
        # cannot resolve reads everything spelled, the conservative reading.
        obj, method, bound_items = bound_reference
        for item in bound_items:
            reads |= expr_reads(item, scope)
        resolved = _resolve_bound(obj, method, bound_items, scope)
        if resolved is None:
            reads |= expr_reads(obj, scope)
        else:
            callee, actuals = resolved
            if callee is not None:
                for formal, actual in zip(callee["args"], actuals, strict=False):
                    if actual is obj and (
                        formal["intent"] in ("IN", "INOUT", "UNKNOWN") or formal.get("buffer")
                    ):
                        reads |= expr_reads(obj, scope)
                reads |= host_reads(str(callee["name"]).lower(), scope)
        return reads

    if isinstance(
        node,
        (
            f03.Part_Ref,
            f03.Function_Reference,
            f03.Intrinsic_Function_Reference,
            f03.Structure_Constructor,
        ),
    ):
        fname = str(node.children[0]).lower()
        items: list[Any] = []
        if node.children[1] is not None:
            items = _subscript_items(node.children[1])
            if fname in KIND_ARG_FNS:
                items = _without_kind_argument(fname, items)
            elif (
                fname in INTRINSICS
                and fname not in scope.subprograms
                and not scope.ranks.get(fname, 0)
            ):
                # ``size(v, kind=hik)``: on any intrinsic a KIND= keyword
                # names a kind, which the translation does not spell
                items = [
                    item
                    for item in items
                    if not (
                        isinstance(item, f03.Actual_Arg_Spec)
                        and str(item.children[0]).lower() == "kind"
                    )
                ]
            for item in items:
                reads |= expr_reads(item, scope)
            if fname in ("lbound", "ubound") and items and isinstance(items[0], f03.Name):
                # The inquiry answers with the array's declared lower bounds,
                # which the translation spells out (``_f_lbound(a, 1, (lo,))``)
                # and the source reads through the declaration.
                reads |= lower_bound_reads(str(items[0]).lower(), scope)
        reads |= host_reads(fname, scope)
        if (
            scope.ranks.get(fname, 0) > 0
            or fname in scope.alias_dims
            or fname in scope.allocated_dims
        ):
            # A declared array shadows an intrinsic name -- the same rule the
            # bare-Name branch applies. zm_conv declares `gamma(pcols,pver)`,
            # and reading `gamma(i,k)` is dataflow, not a call to GAMMA. An
            # associate alias of an array component is an array here too,
            # and so is a companion's allocatable (``y_cc`` of MFC's
            # m_global_parameters), which the rank table does not list.
            reads.add(fname)
            reads |= lower_bound_reads(fname, scope, items)
            return reads
        known = (
            fname in scope.subprograms
            or fname in scope.generics
            or fname in scope.externals
            or fname in INTRINSICS
        )
        if not known:
            reads.add(fname)  # not a call: an array element read
        return reads

    if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec)):
        return expr_reads(node.children[1], scope)  # the keyword is not a read

    if isinstance(node, f03.Ac_Implied_Do_Control):
        # ``(expr, i = 1, n)``: the bounds are read; ``i`` is the constructor's
        # own counter, written by it -- ``rwset`` records that -- and read only
        # where the value expression mentions it, which is how the emitted
        # comprehension ``[... for i in range(1, n + 1)]`` reads too.
        for bound in node.children[1]:
            reads |= expr_reads(bound, scope)
        return reads

    if isinstance(node, f03.Proc_Component_Ref):
        # ``obj%comp`` as the actual of a reference parsed as a structure
        # constructor: fparser's ``Proc_Component_Ref(obj, '%', comp)``. The
        # same read a ``Data_Ref`` is -- the root, not the component name,
        # which the child walk below counted as a read of its own.
        return expr_reads(node.children[0], scope)

    if isinstance(node, f03.Data_Ref):
        # The root object is the read; component names are attributes of it,
        # which the target side spells the same way and also does not count.
        # A subscripted component reads its axes' lower bounds like any array.
        reads |= expr_reads(node.children[0], scope)
        for comp in node.children[1:]:
            if isinstance(comp, f03.Part_Ref) and comp.children[1] is not None:
                reads |= expr_reads(comp.children[1], scope)
        reads |= component_bound_reads(node, scope)
        return reads

    for child in getattr(node, "children", []) or []:
        reads |= expr_reads(child, scope)
    return reads


def host_reads(name: str, scope: Scope) -> set[str]:
    """The host variables a call to internal procedure ``name`` reads.

    An internal procedure uses its host's variables without naming them in
    the call, and the translation passes exactly those as trailing actuals
    (``interface._host_associate`` lists them as ``host_vars``). Reads on
    that side with no counterpart here failed every block of ``rpoly`` that
    called one of its helpers. A declared variable of the same name is data,
    not a call, and reads nothing of anyone's.
    """
    if scope.ranks.get(name, 0) > 0 or name in scope.alias_dims:
        return set()
    callee = scope.subprograms.get(name)
    if callee is None:
        return set()
    return {str(v).lower() for v in callee.get("host_vars") or ()}


def _resolve_generic(name: str, actuals: list[Any], scope: Scope) -> str | None:
    """The specific procedure a generic call dispatches to, or ``None``.

    Delegates to ``semantics.dispatch``, which refuses when the call matches
    none of the specifics or more than one. This module used to score the
    candidates and take the best instead -- a second implementation of one
    language question, disagreeing with the emitter's in exactly the cases
    that matter. Picking an overload wrongly changes which arguments are
    written, and this is the analysis a gate compares those writes against, so
    a wrong pick would be checked against itself.

    ``None`` means the call is read as an unresolved external: its arguments
    are read, none is written. Conservative, and visible as a mismatch rather
    than as a silently different answer.
    """
    if scope.semantics is None:
        return None
    try:
        return scope.semantics.dispatch(name, actuals)
    except Unanalyzable:
        return None


def _bind_actuals(callee: dict[str, Any], items: list[Any]) -> list[Any]:
    """Line actual arguments up with formals, honouring keyword arguments."""
    formals = [a["name"] for a in callee["args"]]
    bound: list[Any] = [None] * len(formals)
    position = 0
    for item in items:
        if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            keyword = str(item.children[0]).lower()
            if keyword in formals:
                bound[formals.index(keyword)] = item.children[1]
        elif position < len(bound):
            bound[position] = item
            position += 1
    return bound


def _bound_reference(node: Any, scope: Scope) -> tuple[Any, str, list[Any]] | None:
    """``obj%method(items)`` spelled as a value -- a ``Function_Reference``
    over a ``Procedure_Designator`` (an empty or literal argument list) or
    a ``Data_Ref`` whose last part names a binding of the prefix's type
    rather than a component -- as ``(obj, method, items)``; ``None`` for
    anything else, a component access included."""
    if scope.semantics is None:
        return None
    if isinstance(node, f03.Function_Reference) and isinstance(
        node.children[0], f03.Procedure_Designator
    ):
        designator = node.children[0]
        items = list(node.children[1].children) if node.children[1] is not None else []
        return designator.children[0], str(designator.children[2]).lower(), items
    if isinstance(node, f03.Data_Ref) and len(node.children) > 1:
        last = node.children[-1]
        if isinstance(last, f03.Part_Ref):
            name = str(last.children[0]).lower()
            items = _subscript_items(last.children[1])
        elif isinstance(last, f03.Name):
            name, items = str(last).lower(), []
        else:
            return None
        semantics = scope.semantics
        prefix = list(node.children[:-1])
        prefix_type = semantics.chain_type(prefix)
        if (
            prefix_type is None
            or semantics.component_of(prefix_type, name) is not None
            or semantics.binding_of(prefix_type, name) is None
        ):
            return None
        if len(prefix) == 1:
            return prefix[0], name, items
        # The prefix as a node of its own, re-parsed from its spelling: an
        # fparser node is built from text, not from children.
        try:
            obj = f03.Data_Ref(" % ".join(str(part) for part in prefix))
        except Exception:
            return None
        return obj, name, items
    return None


def _resolve_bound(
    obj: Any, method: str, items: list[Any], scope: Scope
) -> tuple[dict[str, Any] | None, list[Any]] | None:
    """``obj%method(items)`` -> the procedure the object's declared type
    binds and the actuals lined up with its formals, the object at the
    passed-object dummy (``Semantics.bound_call``) -- the same resolution
    the translation emits. A record of ``None`` is a procedure of a stubbed
    module (the translation raises on the line, reading nothing); ``None``
    altogether is a call nothing resolves, which the translation defers."""
    if scope.semantics is None:
        return None
    try:
        bound = scope.semantics.bound_call(obj, method, items)
    except Unanalyzable:
        return None
    external = scope.externals.get(bound.name)
    if external is not None and external.get("stub"):
        return None, []
    if bound.record is None:
        return None
    formals = [a["name"] for a in bound.record["args"]]
    actuals: list[Any] = [None] * len(formals)
    open_slots = [at for at in range(len(formals)) if at != bound.pass_index]
    if bound.pass_index is not None:
        actuals[bound.pass_index] = obj
    position = 0
    for item in items:
        if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            keyword = str(item.children[0]).lower()
            if keyword in formals:
                actuals[formals.index(keyword)] = item.children[1]
        elif position < len(open_slots):
            actuals[open_slots[position]] = item
            position += 1
    return bound.record, actuals


IO_OUTPUT_SPECS = frozenset({"IOSTAT", "IOMSG", "SIZE", "NEWUNIT"})
"""I/O specifiers that write a variable instead of reading one.

An I/O statement is otherwise all reads: the unit, the file name, the format.
These four are where the statement puts something, and a translation that
dropped them would leave the variable at whatever it held -- which is the
whole reason READ and INQUIRE are translated rather than stubbed.
"""

IO_SPEC_CLASSES = (
    f03.Connect_Spec,
    f03.Close_Spec,
    f03.Position_Spec,
    f03.Flush_Spec,
    f03.Inquire_Spec,
    f03.Io_Control_Spec,
)


def _read_implied_element(item: Any) -> Any:
    """The array element of a READ's ``(a(e(i)), i = lo, hi, st)`` item --
    one object, no implied DO inside it -- or ``None`` for any other item."""
    if not isinstance(item, f03.Io_Implied_Do):
        return None
    objects = item.children[0]
    listed = list(objects.children if hasattr(objects, "children") else [objects])
    if len(listed) != 1 or not isinstance(listed[0], f03.Part_Ref):
        return None
    if walk(listed[0], f03.Io_Implied_Do):
        return None
    return listed[0]


def _io_specifiers(stmt: Any) -> list[tuple[str | None, Any]]:
    """``[(KEYWORD or None, value), ...]`` of an I/O statement's specifiers."""
    found = []
    for spec in walk(stmt, IO_SPEC_CLASSES):
        keyword, value = spec.children
        found.append((str(keyword).upper() if keyword is not None else None, value))
    return found


def _is_character(name: str, scope: Scope) -> bool:
    """Whether ``name`` is a character variable, and so an internal unit.

    The scope's own declarations first; a name they do not declare is
    looked up the way the translation looks it up, use-associated state
    included (Duo's ``my_fmt``, which ``accuracy`` declares): the two sides
    have to call the same WRITE internal or its block disagrees."""
    if name in scope.chars:
        return True
    if name in scope.ranks or scope.semantics is None:
        return False
    declared = scope.semantics.declaration(name)
    return declared is not None and declared.get("dtype") == "str"


def _unit_position(specifiers: list[tuple[str | None, Any]]) -> int:
    """Which specifier says what the statement is connected to.

    ``UNIT=`` if it is spelled, otherwise the first positional one -- the
    order Fortran fixes for the un-keyworded form. ``-1`` when there is
    neither, so every specifier is read.
    """
    for at, (keyword, _value) in enumerate(specifiers):
        if keyword == "UNIT":
            return at
    for at, (keyword, _value) in enumerate(specifiers):
        if keyword is None:
            return at
    return -1


def target_rwset(target: Any, scope: Scope) -> tuple[set[str], set[str]]:
    """``(reads, writes)`` of storing to ``target``: the root is written, its
    subscripts -- and the lower bounds they are shifted by -- are read."""
    reads: set[str] = set()
    writes: set[str] = set()
    if isinstance(target, f03.Name):
        writes.add(str(target).lower())
    elif isinstance(target, f03.Data_Ref):
        writes.add(_data_ref_root(target, reads, scope))
        for comp in target.children[1:]:
            if isinstance(comp, f03.Part_Ref) and comp.children[1] is not None:
                reads.update(expr_reads(comp.children[1], scope))
        reads.update(component_bound_reads(target, scope))
    else:
        root = str(target.children[0]).lower()
        writes.add(root)
        reads.update(lower_bound_reads(root, scope, _subscript_items(target.children[1])))
        for child in target.children[1:]:
            reads.update(expr_reads(child, scope))
    return reads, writes


def _data_ref_root(data_ref: Any, reads: set[str], scope: Scope) -> str:
    """The variable a ``root%...`` write lands in, with the root's own
    subscripts counted as reads.

    ``wadats(imod)%as = ...`` -- a component of an *element* of an array of
    derived type (WW3's ``w3adatmd``) -- writes ``wadats`` and reads
    ``imod``; the root read as text was the write of a variable called
    ``wadats(imod)``, which nothing on the target side spells.
    """
    root = data_ref.children[0]
    if isinstance(root, f03.Part_Ref):
        name = str(root.children[0]).lower()
        if root.children[1] is not None:
            reads.update(expr_reads(root.children[1], scope))
        reads.update(lower_bound_reads(name, scope, _subscript_items(root.children[1])))
        return name
    return str(root).lower()


def rwset(node: Any, scope: Scope) -> tuple[set[str], set[str]]:
    """``(reads, writes)`` for one statement or construct."""
    reads: set[str] = set()
    writes: set[str] = set()

    def _write_actual(actual: Any) -> None:
        """Record an out-argument: the root is written, its subscripts read.

        A derived-type actual -- ``sdat%t`` to an intent(inout) dummy -- is
        a write of ``sdat``; the component is an attribute of it, not a
        symbol, which is what the assignment path (``write_target``) and the
        target side both say. The pipeline this came from counted the
        component name as a read here as well, and that disagreement failed
        every block that passes a structure component to a callee (SLSQP's
        ``slsqpb(..., sdat%t, sdat%f0, ...)``), so the tidier answer stands.
        """
        if isinstance(actual, f03.Name):
            writes.add(str(actual).lower())
        elif isinstance(actual, f03.Data_Ref):
            # ``pdf_params%chi_1`` as an OUT actual (CLUBB's pdf_closure):
            # the object is written; a component's *subscripts* are read,
            # the component's name is not a variable of this scope.
            writes.add(_data_ref_root(actual, reads, scope))
            for comp in actual.children[1:]:
                if isinstance(comp, f03.Part_Ref) and comp.children[1] is not None:
                    reads.update(expr_reads(comp.children[1], scope))
            reads.update(component_bound_reads(actual, scope))
        elif isinstance(actual, f03.Part_Ref):
            writes.add(str(actual.children[0]).lower())
            for child in actual.children[1:]:
                reads.update(expr_reads(child, scope))
            reads.update(
                lower_bound_reads(
                    str(actual.children[0]).lower(), scope, _subscript_items(actual.children[1])
                )
            )

    def write_target(target: Any) -> None:
        """Record an assignment target: the root is written, subscripts are read."""
        target_reads, target_writes = target_rwset(target, scope)
        reads.update(target_reads)
        writes.update(target_writes)

    def io_output(value: Any) -> None:
        """Where an I/O statement puts an answer. ``ERR=``/``END=`` name a
        statement label instead: control flow, and nothing to write."""
        if isinstance(value, (f03.Name, f03.Part_Ref, f03.Data_Ref)):
            write_target(value)

    def io_specifier_rwset(container: Any) -> None:
        """An I/O statement's specifiers: the output ones write, the rest read."""
        for keyword, value in _io_specifiers(container):
            if keyword in IO_OUTPUT_SPECS:
                io_output(value)
            else:
                reads.update(expr_reads(value, scope))

    def call(stmt: Any) -> None:
        name = str(stmt.children[0]).lower()
        items = list(stmt.children[1].children) if stmt.children[1] is not None else []
        bound: tuple[dict[str, Any] | None, list[Any]] | None = None
        if isinstance(stmt.children[0], f03.Procedure_Designator):
            # ``call obj%method(...)``: the binding's procedure, with the
            # object at its passed-object dummy -- the same resolution the
            # translation emits, so the object is read, and written when
            # that dummy is OUT/INOUT (``Semantics.bound_call``). A call
            # nothing resolves keeps the unresolved-external reading below,
            # which is also what the translation defers.
            designator = stmt.children[0]
            resolved = _resolve_bound(
                designator.children[0], str(designator.children[2]).lower(), items, scope
            )
            if resolved is not None:
                if resolved[0] is None:
                    return  # a stubbed procedure: the translation raises, reading nothing
                # From here the call is an ordinary one to a known callee,
                # the actuals already at their formals.
                bound = resolved
        if bound is None and name in scope.generics:
            name = _resolve_generic(name, items, scope) or name

        callee = bound[0] if bound is not None else scope.subprograms.get(name)
        if callee is None and name in scope.dummy_procedures:
            # Calling through a dummy procedure reads it: which code runs is
            # decided by the value the caller passed, and the translation
            # spells that read the same way -- the argument's own name at
            # callee position.
            callee = scope.dummy_procedures[name]
            reads.add(name)
        if bound is not None:
            actuals = bound[1]
        else:
            actuals = _bind_actuals(callee, items) if callee is not None else items
        # A call through a dummy reads the dummy: the callable is data this
        # subprogram was passed, and the translation spells it as a name.
        dummies = (
            {a["name"].lower() for a in scope.semantics.subprogram["args"]}
            if (scope.semantics is not None)
            else set()
        )
        if name in dummies:
            reads.add(name)
        optional_dummies = (
            {a["name"].lower() for a in scope.semantics.subprogram["args"] if a.get("optional")}
            if (scope.semantics is not None)
            else set()
        )

        def hands_on_presence(actual: Any) -> None:
            """The caller's own optional passed to an optional OUT (CLUBB's
            xm_wpxp_solve hands ``rcond = rcond`` to band_solve): the callee
            asks whether it is present, which is a read of it on both sides
            -- ``present(x)`` here, the ``want_x`` sentinel there."""
            if isinstance(actual, f03.Name) and str(actual).lower() in optional_dummies:
                reads.add(str(actual).lower())

        if callee is None:
            external = scope.externals.get(name) or INTRINSIC_OUT_ARGUMENTS.get(name)
            if external and external.get("stub"):
                return  # a stubbed call: the translation drops it, actuals and all
            if external and external.get("specifics"):
                # A sibling's generic: the specific this arity reaches, or the
                # union when none matches exactly.
                # An optional dummy may be left off: a specific fits when the
                # actuals fall between its required and its total count.
                fitting = [
                    x
                    for x in external["specifics"]
                    if x.get("required", x["args"]) <= len(actuals) <= x["args"]
                ]
                if len(fitting) > 1:
                    # Several fit the count (one's optional tail is the
                    # other's required one): the ranks of the bare-name
                    # actuals decide, where a declared rank is known.
                    def _agrees(x: dict[str, Any]) -> bool:
                        return all(
                            not isinstance(a, f03.Name)
                            or scope.ranks.get(str(a).lower()) is None
                            or scope.ranks[str(a).lower()] == r
                            for a, r in zip(actuals, x.get("ranks", []), strict=False)
                        )

                    fitting = [x for x in fitting if _agrees(x)] or fitting
                if fitting:
                    external = fitting[0]
            out_positions = set(external.get("out_positions", [])) if external else set()
            buffers = set(external.get("buffer_positions", [])) if external else set()
            # A position the callee reads as well as writes -- an INOUT dummy,
            # or a caller-buffer OUT the translation passes in and unpacks --
            # is a read here too. A sibling's table names those positions
            # explicitly (``read_positions``, which includes its INOUT
            # actuals); with no such list, a buffer OUT is still read (#38)
            # and every non-OUT position is.
            read_positions = (
                set(external["read_positions"])
                if external and "read_positions" in external
                else None
            )
            if external and external.get("arg_names"):
                # Keyword actuals by name, positional ones in order, as for a
                # callee of this module.
                formals = [{"name": n} for n in external["arg_names"]]
                actuals = _bind_actuals({"args": formals}, items)
            optional_out = set(external.get("optional_out_positions", [])) if external else set()
            for j, actual in enumerate(actuals):
                if actual is None:
                    continue
                if j in out_positions:
                    write_target(actual)
                if j in optional_out:
                    hands_on_presence(actual)
                if read_positions is not None:
                    is_read = j in read_positions
                else:
                    # A buffer OUT of a sibling is read as well as written:
                    # the emitter passes the caller's storage in (#38).
                    is_read = j not in out_positions or j in buffers
                if is_read:
                    reads.update(expr_reads(actual, scope))
            return

        # Host association: the callee's host variables travel as trailing
        # actuals in the translation, so they are reads of this statement,
        # and the ones the callee changes come back as unpack targets, so
        # they are writes of it.
        reads.update(str(v).lower() for v in callee.get("host_vars") or ())
        writes.update(str(v).lower() for v in callee.get("host_writes") or ())
        for formal, actual in zip(callee["args"], actuals, strict=False):
            if actual is None:
                continue
            # UNKNOWN counts as a read: an undeclared intent might be one, and
            # a missed read only ever costs a spurious mismatch. A buffer OUT
            # (#36) is passed by the caller *and* returned -- the emitter
            # renders the actual as a call argument and as an unpack target
            # -- so this side records the read as well as the write (#38).
            if formal["intent"] in ("IN", "INOUT", "UNKNOWN") or formal.get("buffer"):
                reads.update(expr_reads(actual, scope))
            if formal["intent"] in ("OUT", "INOUT"):
                _write_actual(actual)
                returned = returned_length(formal, actual, scope.semantics)
                reads.update(length_reads(returned, actual))
            if formal.get("optional") and formal["intent"] == "OUT":
                hands_on_presence(actual)

    def function_writes(value: Any) -> None:
        """A function reference's OUT/INOUT actuals are written too.

        ``alpha = linmin(line, ..., ldat%a, ...)`` changes ``line`` and
        ``ldat`` as surely as a CALL would; the translation hands them back
        beside the result and unpacks them (``function_outputs``), so both
        sides count the write. Inside a larger expression the reference
        writes them just the same: ``n = int(1 + start*rann(kk))`` changes
        ``kk``, and the translation evaluates the reference first to carry
        it back (``Statements._function_output_operand``); where it refuses
        instead, the block is not compared.
        """
        bound_reference = _bound_reference(value, scope)
        if bound_reference is not None:
            # ``x = obj%f(...)``: the binding's OUT/INOUT dummies, the
            # object among them when it is passed as one.
            resolved = _resolve_bound(*bound_reference, scope)
            if resolved is None:
                return
            bound_callee, bound_actuals = resolved
            if bound_callee is None:
                return
            for formal, actual in zip(bound_callee["args"], bound_actuals, strict=False):
                if actual is not None and formal["intent"] in ("OUT", "INOUT"):
                    _write_actual(actual)
                    returned = returned_length(formal, actual, scope.semantics)
                    reads.update(length_reads(returned, actual))
            return
        references = (f03.Part_Ref, f03.Function_Reference)
        seen: set[int] = set()
        for reference in [value, *walk(value, references)]:
            if not isinstance(reference, references) or id(reference) in seen:
                continue
            seen.add(id(reference))
            name = str(reference.children[0]).lower()
            if scope.ranks.get(name, 0) > 0:
                continue
            callee = scope.subprograms.get(name)
            if callee is None or callee.get("kind") != "function":
                continue
            items = (
                list(reference.children[1].children) if reference.children[1] is not None else []
            )
            for formal, actual in zip(callee["args"], _bind_actuals(callee, items), strict=False):
                if actual is not None and formal["intent"] in ("OUT", "INOUT"):
                    _write_actual(actual)
                    returned = returned_length(formal, actual, scope.semantics)
                    reads.update(length_reads(returned, actual))

    def visit(stmt: Any) -> None:
        if isinstance(stmt, f08.Block_Construct):
            # A named block is a scope wrapper around ordinary statements.
            # Without this case it fell into the conservative fallback, which
            # counted every name (construct labels included) as a read and
            # dropped every write -- silently under-reporting the exact thing
            # this module's invariant forbids.
            # fparser hangs the block's statements directly off the
            # construct (an Execution_Part wrapper, if one ever appears, is
            # unwrapped). Each statement is visited AS a statement: descending
            # one level further visited its Name children instead, which the
            # fallback counted as reads and never as writes.
            for child in stmt.children:
                if isinstance(child, (f08.Block_Stmt, f08.End_Block_Stmt)):
                    continue
                if isinstance(child, f03.Specification_Part):
                    continue
                if isinstance(child, f03.Execution_Part):
                    for inner in child.children:
                        visit(inner)
                    continue
                visit(child)
            return
        if isinstance(stmt, f03.Assignment_Stmt):
            lhs, _, rhs = stmt.children
            if isinstance(lhs, f03.Part_Ref):
                root = str(lhs.children[0]).lower()
                args = lhs.children[1].children if lhs.children[1] is not None else []
                if (
                    scope.ranks.get(root) == 0
                    and args
                    and all(isinstance(a, f03.Name) for a in args)
                ):
                    return  # a statement-function definition, not dataflow
            write_target(lhs)
            reads.update(expr_reads(rhs, scope))
            reads.update(fitted_length_reads(lhs, rhs, scope.semantics))
            function_writes(rhs)

        elif isinstance(stmt, f03.If_Stmt):
            reads.update(expr_reads(stmt.children[0], scope))
            function_writes(stmt.children[0])
            visit(stmt.children[1])

        elif isinstance(stmt, f03.If_Construct):
            for child in stmt.children:
                if isinstance(child, (f03.If_Then_Stmt, f03.Else_If_Stmt)):
                    reads.update(expr_reads(child.children[0], scope))
                    function_writes(child.children[0])
                elif not isinstance(child, (f03.Else_Stmt, f03.End_If_Stmt)):
                    visit(child)

        elif isinstance(stmt, f03.Case_Construct):
            for child in stmt.children:
                if isinstance(child, (f03.Select_Case_Stmt, f03.Case_Stmt)):
                    reads.update(expr_reads(child.children[0], scope))
                elif not isinstance(child, f03.End_Select_Stmt):
                    visit(child)

        elif isinstance(stmt, f03.Call_Stmt):
            call(stmt)

        elif isinstance(stmt, (f03.Return_Stmt, f03.Cycle_Stmt, f03.Exit_Stmt)):
            pass  # a construct name is control flow, not a symbol read

        elif isinstance(stmt, f03.Where_Stmt):
            mask, assignment = stmt.children
            reads.update(expr_reads(mask, scope))
            visit(assignment)

        elif isinstance(stmt, f03.Where_Construct):
            for child in stmt.children:
                if isinstance(child, f03.Where_Construct_Stmt):
                    reads.update(expr_reads(child.children[0], scope))
                elif not isinstance(child, (f03.Elsewhere_Stmt, f03.End_Where_Stmt)):
                    visit(child)

        elif isinstance(stmt, f03.Allocate_Stmt):
            for allocation in walk(stmt, f03.Allocation):
                target = allocation.children[0]
                if isinstance(target, f03.Name):
                    writes.add(str(target).lower())
                elif isinstance(target, f03.Data_Ref):
                    writes.add(_data_ref_root(target, reads, scope))
                else:
                    writes.add(str(target.children[0]).lower())
                for shape in walk(allocation, f03.Allocate_Shape_Spec):
                    reads.update(expr_reads(shape, scope))

        elif isinstance(stmt, f03.Deallocate_Stmt):
            # A plain allocatable becomes ``x = None``, which is a write; so
            # does a derived-type component (``obj.c = None``), a write of
            # its root as the ALLOCATE of it is.
            for obj in stmt.children[0].children:
                if isinstance(obj, f03.Name):
                    writes.add(str(obj).lower())
                elif isinstance(obj, f03.Data_Ref):
                    writes.add(_data_ref_root(obj, reads, scope))

        elif isinstance(stmt, f03.Write_Stmt):
            # An *internal* write, whose unit is a character variable, writes
            # that variable -- and reads its format, which can be a dummy
            # argument carrying one, or an expression built from one. An
            # external one writes a file rather than a variable, but a write
            # to a unit this body connected to a file still *reads* every item
            # in its list, its unit and its format, and the translation spells
            # those reads: the record has to be built out of something. A
            # write anywhere else -- ``*``, a bare unit number, a unit the
            # caller connected -- is a log, and reads nothing on either side.
            #
            # The format is read through ``expr_reads`` rather than by taking
            # every remaining name: ``write(s, "(f0." // str_int(n) // ")") r``
            # reads ``n``, and the call to ``str_int`` is control flow, which
            # is exactly the distinction ``expr_reads`` already draws. Counting
            # the bare names instead reported the callee as a read the emitted
            # call does not make, and failed the block over it.
            control, items = stmt.children
            # The unit is the unit specifier's name, not the control list's
            # first: ``write(*, my_fmt) x`` is a log whose FORMAT is my_fmt.
            specifiers = _io_specifiers(control)
            position = _unit_position(specifiers)
            connected = specifiers[position][1] if position >= 0 else None
            if isinstance(connected, f03.Part_Ref):
                connected = connected.children[0]
            unit = str(connected).lower() if isinstance(connected, f03.Name) else None
            # ``associate (c => s); write (c, ...)`` writes ``s``, a CHARACTER
            # variable the associate name is spelled as: the name is the
            # unit, and its selector's length is the one the record fills.
            construct = associated_by(stmt, unit) if unit is not None else None
            selector = associations(construct)[unit] if construct is not None and unit else None
            if unit is not None and (
                _is_character(unit, scope)
                or (selector is not None and _designator_base(selector) in scope.chars)
            ):
                writes.add(unit)
                filled = connected if selector is None else selector
                reads.update(fitted_length_reads(filled, None, scope.semantics))
                for at, (keyword, value) in enumerate(specifiers):
                    if at == _unit_position(specifiers):
                        # the internal unit itself: written, not read -- but an
                        # element's subscripts (``printout(ilevel)``) are read
                        if isinstance(value, f03.Part_Ref) and len(value.children) > 1:
                            reads.update(expr_reads(value.children[1], scope))
                        continue
                    if keyword in IO_OUTPUT_SPECS:
                        io_output(value)  # IOSTAT= puts an answer somewhere
                    else:
                        reads.update(expr_reads(value, scope))
                if items is not None:
                    reads.update(expr_reads(items, scope))
            elif unit is not None and unit in scope.file_units:
                io_specifier_rwset(control)
                if items is not None:
                    reads.update(expr_reads(items, scope))

        elif isinstance(stmt, f03.Read_Stmt):
            # Every item in the list is a write: that is what a READ is for,
            # and the reason it is translated rather than stubbed. An item
            # that is a whole array or an array section is also a *read* of
            # itself, because its extent is what decides how many values the
            # statement consumes -- which is how the translation spells it.
            control, _label, items = stmt.children
            io_specifier_rwset(control)
            for item in items.children if hasattr(items, "children") else [items]:
                if item is None:
                    continue
                element = _read_implied_element(item)
                if element is not None:
                    # ``(a(e(i)), i = lo, hi, st)``, the one implied-do shape
                    # the emitter translates: the element and the do-variable
                    # are written, the bounds and the subscripts read -- the
                    # do-variable among them, stepped through the stores.
                    _obj, loop = item.children
                    variable, *bounds = loop.children
                    write_target(element)
                    writes.add(str(variable).lower())
                    reads.add(str(variable).lower())
                    for bound in bounds:
                        if bound is not None:
                            reads.update(expr_reads(bound, scope))
                    continue
                if not isinstance(item, (f03.Name, f03.Part_Ref, f03.Data_Ref)):
                    # An implied-do the emitter refuses: every name in it
                    # may be written, and under-reporting a write is the one
                    # direction this analysis is not allowed to err in.
                    writes.update(str(n).lower() for n in walk(item, f03.Name))
                    continue
                write_target(item)
                if isinstance(item, f03.Name):
                    if scope.ranks.get(str(item).lower(), 0) > 0:
                        reads.add(str(item).lower())
                elif isinstance(item, f03.Part_Ref) and walk(item, f03.Subscript_Triplet):
                    reads.add(str(item.children[0]).lower())

        elif isinstance(stmt, f03.Inquire_Stmt):
            # UNIT= and FILE= say what is being asked about; every other
            # specifier is somewhere to put the answer.
            for keyword, value in _io_specifiers(stmt):
                if keyword in ("UNIT", "FILE"):
                    reads.update(expr_reads(value, scope))
                else:
                    io_output(value)

        elif isinstance(
            stmt,
            (
                f03.Open_Stmt,
                f03.Close_Stmt,
                f03.Rewind_Stmt,
                f03.Backspace_Stmt,
                f03.Endfile_Stmt,
                f03.Flush_Stmt,
            ),
        ):
            # NEWUNIT= and IOSTAT= are writes; the rest of a connection's
            # specifiers are reads. The bare forms (``rewind u``) carry no
            # specifier list at all and fall to the conservative reading.
            if _io_specifiers(stmt):
                io_specifier_rwset(stmt)
            else:
                reads.update(expr_reads(stmt, scope))

        elif isinstance(stmt, f03.Pointer_Assignment_Stmt):
            # A pointer component re-pointed (``model%general%mask => x``)
            # writes the object that holds it, as the translation's
            # ``model.general.mask = x`` does; a bare pointer writes itself.
            target, _, rhs = stmt.children
            if isinstance(target, f03.Data_Pointer_Object):
                # ``obj%p => x`` writes ``obj``, as ``obj%p = x`` does: fparser
                # spells a component target as ``(scope, '%', name)``, and
                # the scope is the assignment target proper.
                write_target(target.children[0])
            else:
                write_target(target)
            if not str(rhs).strip().lower().startswith("null("):
                reads.update(expr_reads(rhs, scope))

        elif isinstance(stmt, f03.Nullify_Stmt):
            # ``nullify(this%next, other)``: each object is an assignment
            # target, its root written and its subscripts read (the
            # translation says ``this.next = None``). Taking every name
            # under the list counted the component (and a subscript) as a
            # write of its own. A single object comes unwrapped.
            objects = stmt.children[1]
            items = objects.children if isinstance(objects, f03.Pointer_Object_List) else [objects]
            for obj in items:
                write_target(obj)

        elif isinstance(stmt, (f03.Block_Nonlabel_Do_Construct, f03.Block_Label_Do_Construct)):
            do_stmt = walk(stmt, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt))[0]
            control = walk(do_stmt, f03.Loop_Control)
            if control:
                # Three forms, and the pipeline this came from handled only the
                # first: `do i = lo, hi` writes the counter and reads its
                # bounds, `do while (c)` reads c and writes nothing, and a bare
                # `do` does neither. Assuming the counted form crashed the
                # analysis outright on four of the thirty translated modules.
                condition, counter = control[0].children[0], control[0].children[1]
                if counter is not None:
                    var, bounds = counter
                    writes.add(str(var).lower())
                    for bound in bounds:
                        reads.update(expr_reads(bound, scope))
                elif condition is not None:
                    reads.update(expr_reads(condition, scope))
            body = False
            for child in stmt.children:
                if isinstance(child, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt)):
                    body = True
                elif isinstance(child, f03.End_Do_Stmt):
                    break
                elif body and not isinstance(child, (f03.Cycle_Stmt, f03.Exit_Stmt)):
                    visit(child)

        elif isinstance(stmt, f03.Associate_Construct):
            # ``associate (a => x%comp, ...)``: each association binds a name
            # to a selector, which is how the emitter spells it too -- an
            # assignment of the alias from the selector's root -- so the alias
            # is a write and the selector's roots and subscripts are reads.
            # The body then uses the aliases as ordinary variables. Falling
            # through to the fallback below instead reported every name in
            # the whole construct as a read and none as a write, which failed
            # every block of a model whose physics is written this way.
            #
            # A name the body writes through to a scalar variable is spelled
            # as that variable instead (``written_through``): no binding, a
            # read of the name is a read of the selector and a store to it
            # a store to the selector.
            # A name the construct never uses is not bound (``names_used``).
            through = written_through(stmt, scope.semantics)
            used = names_used(stmt)
            for child in stmt.children:
                if isinstance(child, f03.Associate_Stmt):
                    for association in walk(child, f03.Association):
                        alias, _, selector = association.children
                        if str(alias).lower() not in used:
                            continue
                        if str(alias).lower() in through:
                            continue
                        writes.add(str(alias).lower())
                        reads.update(expr_reads(selector, scope))
                        dims = _selector_dims(selector, scope)
                        if dims:
                            scope.alias_dims[str(alias).lower()] = dims
                        if scope.semantics is not None:
                            # Typed like its selector, as the renderer types it.
                            scope.semantics.aliases[str(alias).lower()] = selector
                elif through and not isinstance(child, f03.End_Associate_Stmt):
                    inner_reads, inner_writes = rwset(child, scope)
                    for alias, selector in through.items():
                        if alias in inner_reads:
                            inner_reads.discard(alias)
                            inner_reads.update(expr_reads(selector, scope))
                        if alias in inner_writes:
                            inner_writes.discard(alias)
                            target_reads, target_writes = target_rwset(selector, scope)
                            inner_reads.update(target_reads)
                            inner_writes.update(target_writes)
                    reads.update(inner_reads)
                    writes.update(inner_writes)
                elif not isinstance(child, f03.End_Associate_Stmt):
                    visit(child)

        else:
            # Conservative fallback. Over-reporting a read costs a block a
            # review; under-reporting a write costs a wrong answer nobody sees.
            reads.update(expr_reads(stmt, scope))

    visit(node)
    # An array constructor's implied-do writes its counter, wherever in the
    # block the constructor stands; the emitted comprehension binds the same
    # name as its loop target.
    for control in walk(node, f03.Ac_Implied_Do_Control):
        writes.add(str(control.children[0]).lower())
    return reads, writes


def _data_rwset(statement: Any, scope: Scope) -> tuple[set[str], set[str]]:
    """``(reads, writes)`` for one DATA statement.

    Not the general statement rule: a DATA object list is written, not read,
    and the general rule -- which sees names in expression positions --
    reports the objects as reads and nothing as written, the exact inverse of
    what the emitted assignments do. Subscripts on an object are reads, as
    they are on any assignment target, and so is everything in the value list.
    """
    reads: set[str] = set()
    writes: set[str] = set()
    for group in statement.children or ():
        children = getattr(group, "children", None)
        if not children or len(children) < 2:
            continue
        objects, values = children[0], children[1]
        for target in walk(objects, (f03.Name, f03.Part_Ref, f03.Data_Ref)):
            if isinstance(target, f03.Name):
                writes.add(str(target).lower())
                continue
            writes.add(str(target.children[0]).lower())
            for child in target.children[1:]:
                reads.update(expr_reads(child, scope))
            break
        reads.update(expr_reads(values, scope))
    return reads - writes, writes


def _pointer_target_dims(sub: Any, scope: Scope) -> None:
    """A local pointer subscripts like the arrays it is associated with.

    ``p => t`` without a bounds spec gives ``p`` the lower bounds of a whole
    array ``t`` (one for a section), and the translation shifts ``p(i)`` by
    them (``Statements._pointer_target_bounds``): MFC's ``s_cb => x_cb``
    reads ``buff_size`` through ``x_cb``'s ``-1 - buff_size``. Targets that
    agree give the pointer their dims here as well; any other case the
    translation either reads from one or refuses, and so reads nothing more.
    """
    semantics = scope.semantics
    if semantics is None:
        return
    local = {
        str(entry.get("name", "")).lower() for entry in semantics.subprogram.get("locals") or ()
    }
    found: dict[str, list[list[str] | None]] = {}
    for statement in walk(sub, f03.Pointer_Assignment_Stmt):
        target, bounds, value = statement.children
        if bounds is not None or not isinstance(target, f03.Name):
            continue
        name = str(target).lower()
        own = (semantics.declaration(name) or {}).get("dims") or []
        if name not in local or not isinstance(own, list) or not own:
            continue
        if (
            isinstance(value, (f03.Intrinsic_Function_Reference, f03.Part_Ref))
            and str(value.children[0]).upper() == "NULL"
        ):
            continue
        lowers: list[str] | None = None
        if isinstance(value, f03.Name):
            key = str(value).lower()
            dims = scope.allocated_dims.get(key) or (semantics.declaration(key) or {}).get("dims")
            if isinstance(dims, list) and len(dims) == len(own):
                lowers = [str(d.get("lb", "1")) for d in dims]
        elif isinstance(value, f03.Part_Ref) and walk(value, f03.Subscript_Triplet):
            lowers = ["1"] * len(own)
        elif isinstance(value, f03.Data_Ref):
            dims = _selector_dims(value, scope)
            if isinstance(dims, list) and len(dims) == len(own):
                lowers = [str(d.get("lb", "1")) for d in dims]
        found.setdefault(name, []).append(lowers)
    for name, targets in found.items():
        known = [lowers for lowers in targets if lowers is not None]
        if not any(set(lowers) - {"1"} for lowers in known):
            continue
        if len(known) == len(targets) and all(lowers == known[0] for lowers in known):
            scope.alias_dims[name] = [{"lb": low} for low in known[0]]


def block_rwsets(sub: Any, scope: Scope) -> list[dict[str, Any]]:
    """``[{id, reads, writes}, ...]`` for every block of one subprogram.

    DATA statements first, under their own ``D``-numbered ids. They sit in
    the specification part, so ``chunk_subprogram`` -- which walks the
    execution part -- never sees them, and a translation that emits them as
    assignments had no read/write set to be checked against. That was not
    visible while every DATA statement in reach was being refused for want of
    a hoisted literal.
    """
    out = []
    _pointer_target_dims(sub, scope)
    specification = next((c for c in sub.children if isinstance(c, f03.Specification_Part)), None)
    if specification is not None:
        for at, statement in enumerate(walk(specification, f03.Data_Stmt), start=1):
            reads, writes = _data_rwset(statement, scope)
            out.append({"id": f"D{at:03d}", "reads": sorted(reads), "writes": sorted(writes)})
    for block_id, node, _span in chunk_subprogram(sub):
        reads, writes = rwset(node, scope)
        out.append({"id": block_id, "reads": sorted(reads), "writes": sorted(writes)})
    return out
