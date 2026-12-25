"""A DO nest that is a map and a sum, emitted over its iteration space at once.

The Fortran rule. A perfectly nested set of two or more counted, unit-step DO loops whose
bounds the nest does not change, and whose innermost body is straight-line --
assignments to scalars and to whole rank-1 arrays, ``IF (c) CYCLE``, an IF
construct on a condition the nest does not change, and sums ``s = s + e`` into
a scalar the nest reads nowhere else -- computes every iteration from that
iteration's indices and from values the same iteration assigned first. Such a
nest is emitted over its iteration space at once: one *lane* per iteration, in
the nest's own order (the last index fastest); a CYCLE drops its lanes from
everything after it; each sum is folded left to right over the lanes that
reach it (``np.add.accumulate``, never a pairwise sum), which is the scalar
loop's order and so its rounding (``s = s - e`` is the sum of ``-e``: ``x - y``
is ``x + (-y)`` exactly); and every other name the nest assigns ends with the
value the last lane that assigned it left.

Stores into array elements are in the rule two ways. An array every reference
of which in the nest has one subscript list, naming each nest index as a whole
subscript and otherwise only what the nest does not change, holds a cell per
lane: no two lanes touch one cell, so a statement is evaluated for all its
lanes at once, each reading and writing its own cell in its own order. An
array every reference of which is an update ``a(s) = a(s) + e`` or ``- e`` (e
not reading ``a``) is a fold: the terms land on their cells in lane order, and
in statement order within a lane, however the cells coincide at run time
(``_f_lane_cells``). The per-element functions
are the scalar path's own (``pow``, ``math.exp``; ``sqrt`` is correctly
rounded either way), so the result is the scalar loop's bit for bit, minus one
interpreter trip per iteration.

dft-d3's periodic sums are this shape: ``pbcthreebody`` loops over the cell
images of the third atom inside the images of the second (4k x 4k per atom
triple), ``pbcedisp`` over the images of each pair, ``pbcncoord`` over each
atom's neighbours' images; emitted as scalar loops they took minutes per call.
``pbcgdisp``'s analytic gradient is the element-store shape: ``drij`` of the
pair images per lane, ``drij`` / ``dc6i`` of the third-atom images folds.

Anything outside the rule -- a call, an element store of neither kind, a
loop-carried scalar, a named CYCLE, a GOTO, an index read after the loop --
leaves the nest to the scalar emitter, which is where every refusal here goes.
"""

from __future__ import annotations

import re
from typing import Any

from recast.fortran._parse import f03, walk
from recast.fortran.semantics import Unanalyzable
from recast.transform.numpy.vocabulary import pysafe
from recast.transform.rules import NoRule

__all__ = ["lane_nest"]

LANE_CALLS = frozenset(
    {
        "abs",
        "np.abs",
        "np.float32",
        "np.float64",
        "np.int32",
        "np.int64",
        "np.sqrt",
        "_f_vexp",
        "_f_vlog",
        "_f_lane_el",
        "_f_lane_pow",
        "_f_lane_sum",
    }
)
"""What a lane statement may call: elementwise over arrays, and per element
the scalar path's own arithmetic. Anything else refuses the nest."""

_CALL = re.compile(r"(?<![\w.\]])([A-Za-z_][\w.]*)\s*\(")
_SCALAR_ONLY = re.compile(r"\b(and|or|not|if|else|for|in|lambda)\b")
_SKIP = (f03.Comment, f03.Continue_Stmt)


class _Refused(Exception):
    """The nest is outside the rule: the scalar emitter takes it."""


def _body(node: Any) -> list[Any]:
    return [
        child
        for child in node.children
        if not isinstance(child, (f03.Nonlabel_Do_Stmt, f03.End_Do_Stmt, *_SKIP))
    ]


def _names(node: Any) -> set[str]:
    return {str(n).lower() for n in walk(node, f03.Name)}


def _subscripts(ref: Any) -> list[Any]:
    """The subscripts of an array element reference ``a(s1, s2, ...)``."""
    subs = ref.children[1]
    return list(subs.children) if isinstance(subs, f03.Section_Subscript_List) else [subs]


def _spelled(node: Any) -> str:
    return re.sub(r"\s+", "", str(node)).lower()


def _update(item: Any) -> tuple[str, Any] | None:
    """``(op, e)`` of ``t = t + e`` / ``t = t - e`` (``t`` a name or an
    element, not read in ``e``); ``None`` for any other assignment."""
    target, value = item.children[0], item.children[2]
    if not (isinstance(value, f03.Level_2_Expr) and value.children[1] in ("+", "-")):
        return None
    first = value.children[0]
    if type(first) is not type(target) or _spelled(first) != _spelled(target):
        return None
    name = str(target if isinstance(target, f03.Name) else target.children[0]).lower()
    if name in _names(value.children[2]):
        return None
    return value.children[1], value.children[2]


def _arms(construct: Any) -> list[tuple[Any, list[Any]]]:
    """``[(condition or None, statements), ...]`` of an IF construct."""
    arms: list[tuple[Any, list[Any]]] = []
    for child in construct.children:
        if isinstance(child, (f03.If_Then_Stmt, f03.Else_If_Stmt)):
            arms.append((child.children[0], []))
        elif isinstance(child, f03.Else_Stmt):
            arms.append((None, []))
        elif isinstance(child, f03.End_If_Stmt) or isinstance(child, _SKIP):
            continue
        elif arms:
            arms[-1][1].append(child)
        else:
            raise _Refused
    return arms


def _element_refs(text: str, arrays: set[str]) -> str:
    """``tau[0]`` of a lane-held rank-1 array as ``_f_lane_el(tau, 0)``: an
    (n, 1) column when the array holds a row per lane, the element when not."""
    for name in arrays:
        out, at = [], 0
        pattern = re.compile(rf"(?<![\w.]){re.escape(name)}\[")
        while True:
            match = pattern.search(text, at)
            if not match:
                break
            depth, end = 1, match.end()
            while end < len(text) and depth:
                depth += {"[": 1, "]": -1}.get(text[end], 0)
                end += 1
            inner = text[match.end() : end - 1]
            if inner.strip() == "...":
                raise _Refused  # a whole-array spelling in a lane expression
            level = 0
            for ch in inner:
                level += {"(": 1, "[": 1, ")": -1, "]": -1}.get(ch, 0)
                if (ch == "," or ch == ":") and level == 0:
                    raise _Refused  # rank-1 elements only
            out.append(text[at : match.start()])
            out.append(f"_f_lane_el({name}, {inner})")
            at = end
        out.append(text[at:])
        text = "".join(out)
    return text


def _lane_text(text: str, arrays: set[str]) -> str:
    # the scalar spellings' elementwise twins: sqrt is correctly rounded (a
    # negative argument NaN, as ``_f_sqrt``), exp per element through libm
    for scalar, lane in (
        ("_f_vpow(", "_f_lane_pow("),
        ("_f_vsum(", "_f_lane_sum("),
        ("_f_sqrt(", "np.sqrt("),
        ("math.sqrt(", "np.sqrt("),
        ("math.exp(", "_f_vexp("),
    ):
        text = text.replace(scalar, lane)
    text = _element_refs(text, arrays)
    if _SCALAR_ONLY.search(text):
        raise _Refused
    for match in _CALL.finditer(text):
        if match.group(1) not in LANE_CALLS:
            raise _Refused
    return text


def lane_nest(st: Any, node: Any, indent: int) -> list[str] | None:
    """The nest at ``node`` emitted over its lanes, or ``None`` when it is not
    a map and a sum (the scalar emitter then renders it)."""
    if not isinstance(node, f03.Block_Nonlabel_Do_Construct):
        return None
    loops = [node]
    body = _body(node)
    while len(body) == 1 and isinstance(body[0], f03.Block_Nonlabel_Do_Construct):
        loops.append(body[0])
        body = _body(body[0])
    if not body or len(loops) < 2:
        # A single DO keeps its scalar spelling: the rule is for nests, where
        # the iteration space is a product and the interpreter trips multiply.
        return None
    try:
        return _emit(st, loops, body, indent)
    except (_Refused, NoRule, Unanalyzable):
        return None


def _emit(st: Any, loops: list[Any], body: list[Any], indent: int) -> list[str]:
    indices: list[str] = []
    bounds: list[tuple[Any, Any]] = []
    for loop in loops:
        if id(loop) in st.index_read_after:
            raise _Refused
        do = loop.children[0]
        if not isinstance(do, f03.Nonlabel_Do_Stmt) or st.opening_name(loop):
            raise _Refused
        control = walk(do, f03.Loop_Control)
        if not control or control[0].children[0] is not None or control[0].children[1] is None:
            raise _Refused
        variable, spec = control[0].children[1]
        spec = list(spec)
        if len(spec) != 2:
            raise _Refused
        indices.append(str(variable).lower())
        bounds.append((spec[0], spec[1]))

    # -- what the body is: assignments, CYCLEs, invariant IF constructs -------
    assigned: list[str] = []
    stores: list[Any] = []
    statements: list[Any] = []

    def scan(items: list[Any], in_arm: bool) -> None:
        for item in items:
            if isinstance(item, _SKIP):
                continue
            if isinstance(item, f03.Assignment_Stmt):
                target = item.children[0]
                if isinstance(target, f03.Part_Ref):
                    stores.append(item)
                elif isinstance(target, f03.Name):
                    assigned.append(str(target).lower())
                else:
                    raise _Refused
            elif isinstance(item, f03.If_Stmt):
                action = item.children[1]
                if in_arm or not isinstance(action, f03.Cycle_Stmt) or action.children[1]:
                    raise _Refused
            elif isinstance(item, f03.If_Construct):
                if in_arm:
                    raise _Refused
                for _, arm in _arms(item):
                    scan(arm, True)
            else:
                raise _Refused
            statements.append(item)

    scan(body, False)
    stored = {str(item.children[0].children[0]).lower() for item in stores}
    if stored & (set(assigned) | set(indices)):
        raise _Refused
    written = set(assigned) | set(indices) | stored
    for low, high in bounds:
        if (_names(low) | _names(high)) & written:
            raise _Refused  # not rectangular: a bound the nest changes

    # -- the sums: ``s = s + e``, s read nowhere else in the nest -------------
    mentions: dict[str, int] = {}
    for item in statements:
        for name in _names(item):
            mentions[name] = mentions.get(name, 0) + 1
    sums: dict[int, Any] = {}
    for item in body:
        if not isinstance(item, f03.Assignment_Stmt):
            continue
        target = str(item.children[0]).lower()
        update = _update(item)
        if (
            update is not None
            and isinstance(item.children[0], f03.Name)
            and assigned.count(target) == 1
            and mentions.get(target) == 1
            and target not in indices
        ):
            sums[id(item)] = update
    summed = {str(item.children[0]).lower() for item in body if id(item) in sums}

    # -- the element stores: a cell per lane, or folds ------------------------
    refs = list(walk(body, f03.Part_Ref))
    per_lane: set[str] = set()
    folds: dict[int, tuple[str, Any]] = {}
    for name in sorted(stored):
        mine = [ref for ref in refs if str(ref.children[0]).lower() == name]
        spelled = sum(1 for n in walk(body, f03.Name) if str(n).lower() == name)
        if spelled != len(mine) or any(st.semantics.rank(ref) != 0 for ref in mine):
            raise _Refused  # the whole array, a section or a vector subscript
        subs = _subscripts(mine[0])
        whole = {str(s).lower() for s in subs if isinstance(s, f03.Name)}
        if (
            len({_spelled(ref.children[1]) for ref in mine}) == 1
            and set(indices) <= whole
            and all(
                (isinstance(s, f03.Name) and str(s).lower() in indices) or not (_names(s) & written)
                for s in subs
            )
        ):
            per_lane.add(name)
            continue
        updates = [item for item in stores if str(item.children[0].children[0]).lower() == name]
        for item in updates:
            update = _update(item)
            if update is None:
                raise _Refused
            folds[id(item)] = update
        if len(mine) != 2 * len(updates):
            raise _Refused  # read outside its own updates
    kept = [name for name in dict.fromkeys(assigned) if name not in summed]

    arrays: set[str] = set()
    for item in walk(body, f03.Assignment_Stmt):
        if isinstance(item.children[0], f03.Part_Ref):
            continue
        name = str(item.children[0]).lower()
        if name in summed:
            continue
        rank = st.semantics.rank(item.children[0])
        if rank == 1:
            arrays.add(name)
        elif rank != 0:
            raise _Refused

    # -- every read of a name the nest assigns follows its assignment ---------
    def check(items: list[Any], defined: set[str]) -> set[str]:
        for item in items:
            if isinstance(item, _SKIP):
                continue
            if isinstance(item, f03.Assignment_Stmt):
                if isinstance(item.children[0], f03.Part_Ref):
                    reads = _names(item.children[2]) | _names(item.children[0].children[1])
                    if (reads & set(assigned)) - defined:
                        raise _Refused  # loop-carried
                    continue
                target = str(item.children[0]).lower()
                reads = _names(item.children[2])
                if target in summed:
                    reads.discard(target)
                if (reads & set(assigned)) - defined:
                    raise _Refused  # loop-carried
                defined = defined | {target}
            elif isinstance(item, f03.If_Stmt):
                if (_names(item.children[0]) & set(assigned)) - defined:
                    raise _Refused
            else:
                arms = _arms(item)
                if any(c is not None and _names(c) & written for c, _ in arms):
                    raise _Refused  # the branch taken differs by lane
                outs = [check(arm, set(defined)) for _, arm in arms]
                if any(c is None for c, _ in arms):
                    defined = set.intersection(*outs)
        return defined

    check(body, set())

    # -- emission --------------------------------------------------------------
    st.lane_nests = getattr(st, "lane_nests", 0) + 1
    tag = f"_ln{st.lane_nests}"
    lanes = f"{tag}_lanes"
    pad = "    " * indent
    py = {name: pysafe(name) for name in [*indices, *assigned, *stored]}
    folded = sorted(
        {str(item.children[0].children[0]).lower() for item in stores if id(item) in folds}
    )
    rendered_bounds = ", ".join(
        f"({st.expressions.render(low)}, {st.expressions.render(high)})" for low, high in bounds
    )
    columns = [py[name] for name in indices]
    lines = [
        f"{pad}# lane nest over {', '.join(columns)}: every iteration at once, CYCLE drops "
        "lanes, each sum folded in lane order (recast.transform.numpy.lanes)",
        f"{pad}{tag}_bounds = ({rendered_bounds},)",
        *[f"{pad}{tag}_pre_{py[name]} = {py[name]}" for name in [*indices, *kept]],
        f"{pad}{', '.join(columns)}, {lanes} = _f_lanes(*{tag}_bounds)",
        *[f"{pad}{tag}_seen_{py[name]} = None" for name in kept],
        # A nest with no iteration runs nothing: the Fortran never enters the
        # body, so neither may the lanes touch an array the run has not
        # allocated (NJOY samm's ``echan(i, j, ier) = 0`` over ``mchan = 0``).
        f"{pad}if {lanes}.shape[0]:",
        *[f"{pad}    {tag}_cells_{py[name]} = _f_lane_cells({py[name]})" for name in folded],
        f"{pad}    with np.errstate(all='ignore'):",
    ]
    saved = (st.expressions.elemental, st.expressions.vector_boolean)
    order: list[str] = []

    def emit(items: list[Any], depth: int) -> list[str]:
        inner = "    " * depth
        out: list[str] = []
        for item in items:
            if isinstance(item, _SKIP):
                continue
            if isinstance(item, f03.Assignment_Stmt) and id(item) in folds:
                name = str(item.children[0].children[0]).lower()
                op, update = folds[id(item)]
                cell = _lane_text(st.expressions.render(item.children[0]), arrays)
                term = _lane_text(st.expressions.render(update), arrays)
                whole = _lane_text(st.expressions.render(item.children[2]), arrays)
                if whole != f"({cell} {op} {term})" or not (
                    cell.startswith(f"{py[name]}[") and cell.endswith("]")
                ):
                    raise _Refused
                index = cell[len(py[name]) + 1 : -1]
                sign = "-" if op == "-" else ""
                out.append(
                    f"{inner}{tag}_cells_{py[name]}.add(({index},), {sign}({term}), {lanes})"
                )
                continue
            if isinstance(item, f03.Assignment_Stmt) and isinstance(item.children[0], f03.Part_Ref):
                name = str(item.children[0].children[0]).lower()
                text = st._assignment(item, 0)
                if len(text) != 1 or name not in per_lane:
                    raise _Refused
                target, sep, value = text[0].partition(" = ")
                target = _lane_text(target, arrays)
                if not sep or not target.startswith(f"{py[name]}["):
                    raise _Refused
                out.append(f"{inner}{target} = {_lane_text(value, arrays)}")
                continue
            if isinstance(item, f03.Assignment_Stmt):
                name = str(item.children[0]).lower()
                if id(item) in sums:
                    op, update = sums[id(item)]
                    term = _lane_text(st.expressions.render(update), arrays)
                    whole = _lane_text(st.expressions.render(item.children[2]), arrays)
                    if whole != f"({py[name]} {op} {term})":
                        raise _Refused
                    sign = "-" if op == "-" else ""
                    out.append(
                        f"{inner}{py[name]} = _f_lane_fold({py[name]}, {sign}({term}), {lanes})"
                    )
                    continue
                text = st._assignment(item, 0)
                if len(text) != 1:
                    raise _Refused
                target, sep, value = text[0].partition(" = ")
                if not sep:
                    raise _Refused
                value = _lane_text(value, arrays)
                if name in arrays and target.strip() == f"{py[name]}[...]":
                    value = f"_f_lane_row({value}, {tag}_pre_{py[name]})"
                elif target.strip() != py[name]:
                    raise _Refused
                out.append(f"{inner}{py[name]} = {value}")
                row = "True" if name in arrays else "False"
                out.append(
                    f"{inner}{tag}_seen_{py[name]} = _f_lane_note("
                    f"{tag}_seen_{py[name]}, {py[name]}, {lanes}, {row})"
                )
                if name not in order:
                    order.append(name)
            elif isinstance(item, f03.If_Stmt):
                condition = _lane_text(st.expressions.render(item.children[0]), arrays)
                carried = [*columns, lanes, *[py[n] for n in order]]
                out.append(f"{inner}{tag}_keep = _f_lane_keep({condition}, {lanes})")
                out.append(
                    f"{inner}{', '.join(carried)}, = _f_lane_take({tag}_keep, {', '.join(carried)})"
                )
            else:
                first = True
                for condition, arm in _arms(item):
                    if condition is None:
                        out.append(f"{inner}else:")
                    else:
                        st.expressions.elemental, st.expressions.vector_boolean = saved
                        try:
                            test = st.expressions.render(condition)
                        finally:
                            st.expressions.elemental = True
                            st.expressions.vector_boolean = True
                        out.append(f"{inner}{'if' if first else 'elif'} {test}:")
                    first = False
                    out.extend(emit(arm, depth + 1) or [f"{inner}    pass"])
        return out

    st.expressions.elemental = True
    st.expressions.vector_boolean = True
    try:
        lines.extend(emit(body, indent + 2))
    finally:
        st.expressions.elemental, st.expressions.vector_boolean = saved
    lines += [
        *[f"{pad}    {tag}_cells_{py[name]}.land()" for name in folded],
        *[
            f"{pad}{py[name]} = _f_lane_final({tag}_seen_{py[name]}, {tag}_pre_{py[name]})"
            for name in kept
        ],
        f"{pad}if {tag}_lanes.shape[0]:",
        f"{pad}    {', '.join(columns)}, = [{tag}_b[1] for {tag}_b in {tag}_bounds]",
        f"{pad}else:",
        f"{pad}    {', '.join(columns)}, = {', '.join(f'{tag}_pre_{c}' for c in columns)},",
    ]
    return lines
