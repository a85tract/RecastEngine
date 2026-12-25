"""``static.rwset``: cross-check a translation's dataflow against the source's.

Migrated from the source pipeline's ``pipeline/rwset.py``, target half. For
every block, the source's read and write sets are compared against the sets of
the code the Transform emitted for it. Any inequality fails the block, which
keeps it out of differential testing and sends it to the agent queue instead.

This is the cheapest gate there is -- milliseconds, no compiler, no oracle --
and it catches the transform bug that a differential test is worst at
catching: a translation that runs, produces plausible numbers, and reads or
writes the wrong variable. A numerical comparison only notices that if the
inputs happen to make the difference visible.

Nothing here knows Fortran. The source side arrives in ``Candidate.notes``
already reduced to sets of names, put there by the Transform out of ``Facts``.
Any frontend that reports per-block read/write sets, and any Transform that
says which output lines it emitted for each block, can be gated by this
verifier -- the two halves only ever meet through a set equality.

The comparison is symmetric on purpose. An extra read on the target side is as
much a failure as a missing one: it means the translation depends on something
the source does not, which is how a supposedly pure kernel picks up a
dependency on state nobody intended it to see.
"""

from __future__ import annotations

import ast
import keyword
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from recast.model import Candidate, Confidence, Unit, Verdict
from recast.plugins.executor import Executor
from recast.plugins.verifier import StaticVerifier

LITERALS = frozenset({"None", "True", "False"})
"""The only emitted names that can never stand for a source symbol.

Deliberately this short. ``sum``, ``min``, ``len`` and ``int`` look like Python
builtins and are perfectly ordinary Fortran variable names -- one corpus has a local
called ``sum`` -- so a verifier that skipped them by default would silently
drop a real dataflow edge on exactly the code most likely to have one.
Everything a particular backend emits is backend knowledge and arrives in the
protocol below instead.
"""

HOISTED_LITERAL = re.compile(r"(?:F32|[FI])_[0-9EMP]+")
"""``F_273P15``, ``F32_273P15``, ``I_5``. A hoisted literal is a constant, not
a variable read; ``F32_`` marks one written in Fortran's default real kind,
which is a different value from the same digits suffixed."""

DISCARD = re.compile(
    r"_wm\d*|_wn\d*|_we\d+_\d+|_do(?:lo|hi|st)_\w+|_ln\d+_\w+|_pc\d+|_fo\d+"
    r"|_lb_\w+|_f[ave]|_fresh|_|_g"
)
"""Scaffolding targets: a discarded value, the where-construct's masks (the
branch mask ``_wm``, what no branch has claimed ``_wn``, a masked
elsewhere's own ``_we<depth>_<n>``), the bounds a DO loop holds for its
index's completion value (``_dolo_i``, ``_dohi_i``, ``_dost_i``), a lane
nest's iteration space, lane selector and held values (``_ln<k>_lanes``,
``_ln<k>_keep``, ``_ln<k>_pre_x``: ``recast.transform.numpy.lanes``), a region
label, a goto dispatch's resume index (``_pc<depth>``: which labelled stretch
runs next, a statement label rather than a source variable), and a function
reference's value evaluated ahead of its statement (``_fo<n>``: the
expression's own operand, not a variable of the source), an array's lower
bound held from where it came into being (``_lb_a_1``, whose expression is
read there, as the source reads it), and a FORALL's active combinations,
gathered values and the one being stored (``_fa``, ``_fv``, ``_fe``)."""

FORALL_INDEX = re.compile(r"_fi_(\w+)")
"""A FORALL's index, spelled apart from the variable of its name outside
(``_fi_i``) because it has the construct's scope. It is the source's ``i``,
which is what the source side reads and writes for it."""


LANE_HOLD = re.compile(r"_ln\d+_pre_(\w+)")
"""A lane nest's hold of a variable's value before the nest (``_ln2_pre_i``)."""

PRESENT_SENTINEL = re.compile(r"want_(\w+)")
"""``want_x`` is how an optional output argument is spelled on the target side;
it corresponds to ``present(x)`` on the source side, which counts as a read of
``x``. A gate that saw one and not the other would fail every optional
argument.

The sentinel is a *parameter* of the emitted function (``want_x=False`` on
its keyword list), and only a load of that parameter is ``present(x)``. A
variable that merely begins with the prefix -- NJOY's module logical
``Want_Partial_Derivs``, read inside ``betset`` -- is that variable, and
stripping the prefix made the gate look for a ``partial_derivs`` the source
never mentions."""


@dataclass
class Protocol:
    """What the Transform has to say for its output to be checkable.

    A read/write cross-check is not something a Verifier can do to an opaque
    artifact: only the Transform knows which output lines it produced for which
    input block, and only it knows what it renamed. Requiring it to say so is
    not overhead -- a Transform that cannot answer either question has not
    recorded enough to explain its own output to anyone.
    """

    blocks: list[dict[str, Any]] = field(default_factory=list)
    """``[{"subprogram", "block", "reads", "writes", "lines": [lo, hi],
    "source": [lo, hi]}, ...]``.

    ``reads``/``writes`` are the source's, copied from ``Facts.effects``;
    ``lines`` is the 1-based inclusive span in the emitted file; ``source``
    (optional) is the 1-based inclusive span in the source file, which is
    what a waiver can be keyed by when it has to outlive a renumbering.
    """

    file: str = ""
    """Which of ``Candidate.files`` the spans index into."""

    names: dict[str, str] = field(default_factory=dict)
    """Emitted name -> source name, for anything the Transform renamed."""

    procedures: frozenset[str] = frozenset()
    """Emitted names that stand for a source procedure.

    Skipped as reads -- a call is control flow, not dataflow -- with two
    refinements the Fortran result convention forces. A *store* to one is not
    skipped: assigning to a function's own name is how Fortran returns a
    result, and dropping it would lose the write the whole routine exists to
    make. And a *load* of the block's own subprogram name is not skipped
    either, because inside ``f`` the name ``f`` is the result variable --
    ``no_limiter = transfer(limiter_off, no_limiter)`` reads real data. A
    load at callee position stays skipped even then, so recursion does not
    count as a read.
    """

    reserved: frozenset[str] = frozenset()
    """Names the target file uses itself, which the Transform renamed around.

    A Fortran variable called ``np`` collides with the emitted module alias, so
    it is emitted as ``np_`` and has to be read back as ``np``. Which names
    those are is the backend's choice -- a backend importing different modules
    reserves different names -- so it says, rather than this verifier assuming.

    Python keywords need no declaration: ``lambda_`` reads back as ``lambda``
    because ``lambda`` is a keyword, which is a fact about the language rather
    than about any backend.
    """

    aliases: frozenset[str] = frozenset()
    """Module aliases whose attributes are a sibling translation's globals.

    ``_wv.omeps`` is a write of the sibling's ``omeps``, not machinery: the
    source spells the same thing as a bare use-imported name, and dropping it
    would blind the gate to every cross-module state access. An attribute
    that names a procedure stays skipped -- ``_wv.wv_sat_svp_water(t)`` is a
    call -- which is why ``procedures`` carries the siblings' names too.
    """

    scaffolding: frozenset[str] = frozenset()
    """Emitted names that are never data -- runtime shims, module aliases, the
    machinery a backend needs to spell a construct Python does not have.

    Skipped in both directions, unlike ``procedures``: a store to a runtime
    helper is bookkeeping, not a result.
    """

    @classmethod
    def from_notes(cls, notes: dict[str, Any]) -> Protocol | None:
        record = notes.get("rwset")
        if not isinstance(record, dict) or "blocks" not in record:
            return None
        return cls(
            blocks=list(record["blocks"]),
            file=str(record.get("file", "")),
            names={str(k): str(v) for k, v in (record.get("names") or {}).items()},
            procedures=frozenset(record.get("procedures") or ()),
            aliases=frozenset(record.get("aliases") or ()),
            reserved=frozenset(record.get("reserved") or ()),
            scaffolding=frozenset(record.get("scaffolding") or ()),
        )


def _source_key(block: dict[str, Any]) -> str | None:
    """The block's stable waiver key, ``<subprogram>/L<lo>-L<hi>`` over its
    source lines, or None for a protocol that did not record them."""
    span = block.get("source")
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return None
    lo, hi = span
    if not lo or not hi:
        return None
    return f"{block['subprogram']}/L{int(lo)}-L{int(hi)}"


class _Visitor(ast.NodeVisitor):
    """Read and write sets of emitted Python, in source-side vocabulary."""

    def __init__(
        self, protocol: Protocol, own: str = "", bound: frozenset[str] = frozenset()
    ) -> None:
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.protocol = protocol
        self.own = own
        """The subprogram this block belongs to: a load of this name is its
        result variable, not a call."""
        self.parameters: frozenset[str] = frozenset()
        """The enclosing emitted function's own parameters: where a
        ``want_<name>`` sentinel lives, and the only place a load of one is
        ``present(name)``."""
        self.bound = bound
        """Names the enclosing emitted function binds itself -- its parameters
        and every assignment target in it. Python resolves such a name to the
        local wherever it appears in the function, whatever a module-level
        ``def`` of the same name says, and so does Fortran: ``rpqr79``'s local
        ``scale`` is data even though ``cpoly`` contains a function ``scale``.
        A procedure name in this set is therefore a variable where it is
        loaded as a value; at callee position it stays a call, which keeps
        the result-variable convention and recursion as they were."""

    # -- name mapping ---------------------------------------------------------

    def back(self, name: str, *, store: bool) -> str | None:
        """The source symbol an emitted name stands for, or ``None`` for none."""
        if DISCARD.fullmatch(name):
            return None
        index = FORALL_INDEX.fullmatch(name)
        if index:
            return index.group(1)
        # The rename appends one underscore to a keyword, and to a keyword
        # followed by underscores, so exactly one is stripped: ``lambda_`` is
        # ``lambda``, ``lambda__`` is Duo's local ``lambda_``.
        if name.endswith("_") and (
            keyword.iskeyword(name.rstrip("_")) or name[:-1] in self.protocol.reserved
        ):
            stripped = name[:-1]
            return self.protocol.names.get(stripped, stripped.lower())
        sentinel = PRESENT_SENTINEL.fullmatch(name)
        if sentinel and not store and name in self.parameters:
            return sentinel.group(1)
        if name in LITERALS or name in self.protocol.scaffolding:
            return None
        # A *store* to a procedure name is the Fortran result-variable
        # convention (`function f(...)` assigning to `f`), not a call; so is
        # a *load* of the block's own name.
        if (
            name in self.protocol.procedures
            and not store
            and name != self.own
            and name not in self.bound
        ):
            return None
        if HOISTED_LITERAL.fullmatch(name):
            return None
        return self.protocol.names.get(name, name.lower())

    def record(self, name: str, *, store: bool) -> None:
        mapped = self.back(name, store=store)
        if mapped is None:
            return
        (self.writes if store else self.reads).add(mapped)

    # -- nodes ----------------------------------------------------------------

    def visit_Name(self, node: ast.Name) -> None:
        self.record(node.id, store=isinstance(node.ctx, ast.Store))

    def visit_Assign(self, node: ast.Assign) -> None:
        """``_ln<k>_pre_x = x`` holds ``x`` into a lane nest's scaffolding
        under its own name, to put it back where the iteration space is
        empty: keeping a value, not a read of the source's. A DO index the
        body never reads is written by the DO statement alone."""
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Name)
            and (held := LANE_HOLD.fullmatch(node.targets[0].id)) is not None
            and held.group(1) == node.value.id
        ):
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        """A procedure name at callee position is a call even when it is the
        block's own name -- recursion is not a read of the result variable."""
        callee = node.func
        if not (isinstance(callee, ast.Name) and callee.id in self.protocol.procedures):
            self.visit(callee)
        arguments = list(node.args)
        if (
            isinstance(callee, ast.Name)
            and callee.id in ("_f_copy_out", "_f_seq_tail_out", "_f_set_component_lb")
            and arguments
        ):
            # ``_f_copy_out(dst, src)`` writes into ``dst``, and so does
            # ``_f_seq_tail_out(dst, start, src)``, the write-back of an
            # assumed-size dummy's storage. The AST has ``dst`` in Load
            # context, so visiting it would record a read, and the source
            # side marks the intent(OUT) actual a write (#20).
            # ``_f_set_component_lb(obj, 'c', lower)`` is the half of
            # ``allocate(obj%c(lo:hi))`` that keeps its bounds: a write of
            # ``obj``, as the ALLOCATE is on the source side.
            self._store(arguments.pop(0))
        if isinstance(callee, ast.Name) and callee.id == "_f_component_lb" and arguments:
            # ``_f_component_lb(obj, 'c', axis)`` is the lower bound the
            # Fortran subscript ``obj%c(j)`` applies implicitly, from the
            # descriptor of the object the same reference names: not a read
            # of the object's values. The subscripts inside ``obj`` are reads
            # (``q_vf(i)`` reads ``i`` on both sides); its root is not.
            self._inquired(arguments.pop(0))
        if isinstance(callee, ast.Name) and callee.id == "_f_lane_cells" and arguments:
            # A lane nest's folds into the elements of ``a``
            # (``recast.transform.numpy.lanes``): each update reads its cell
            # and ``land`` stores it back, the source side's
            # ``a(s) = a(s) + e`` -- a read and a write of ``a``.
            self.visit(arguments[0])
            self._store(arguments.pop(0))
        if isinstance(callee, ast.Name) and callee.id == "_f_substr_set" and arguments:
            # ``c = _f_substr_set(c, lo, hi, v)`` is the store ``c(lo:hi) = v``:
            # the characters it keeps are not a read of ``c``, as the other
            # elements are not for an array element store; the source side
            # records the write alone.
            arguments.pop(0)
        for argument in arguments:
            self.visit(argument)
        for keyword_argument in node.keywords:
            if keyword_argument.arg == "dtype" and isinstance(keyword_argument.value, ast.Name):
                # ``np.zeros((nw,), dtype=object)`` for a character
                # allocation: a bare name in the dtype slot spells the
                # element type, and no Fortran variable can stand there --
                # it is not a read of a variable called ``object`` (NJOY's
                # ``ruina``). A dtype read off a value (``x.dtype``) is an
                # attribute of ``x`` and still counts as its read.
                continue
            if (
                keyword_argument.arg == "held"
                and isinstance(callee, ast.Name)
                and callee.id in ("_f_read", "_f_read_internal")
            ):
                # ``read(s, *, iostat=ios) x`` under IOSTAT= hands the runtime
                # ``held=lambda: (x,)``: what ``x`` keeps when the statement
                # fails. Fortran leaves the item alone then, which is not a
                # read of it, and the source side records none.
                continue
            self.visit(keyword_argument.value)

    def _inquired(self, node: ast.expr) -> None:
        """The object of a bound inquiry: its subscripts read, its root not."""
        root: ast.expr = node
        while isinstance(root, (ast.Subscript, ast.Attribute)):
            if isinstance(root, ast.Subscript):
                self.visit(root.slice)
            root = root.value
        if not isinstance(root, ast.Name):
            self.visit(node)

    def _store(self, node: ast.expr) -> None:
        """An expression shaped like an assignment target, counted as one:
        a write of its root name, with the subscripts inside it reads."""
        root: ast.expr = node
        while isinstance(root, (ast.Subscript, ast.Attribute)):
            if isinstance(root, ast.Subscript):
                self.visit(root.slice)
            root = root.value
        if isinstance(root, ast.Name):
            self.record(root.id, store=True)
        else:
            self.visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """``a.b`` is a read or write of ``a``; ``b`` is a component of it.

        The source side says the same -- a derived-type component name is an
        attribute, not a symbol -- so counting it here would fail every
        structure access.
        """
        root: ast.expr = node
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if isinstance(root, ast.Name) and root.id in self.protocol.aliases:
            attribute: ast.expr = node
            while isinstance(attribute, (ast.Attribute, ast.Subscript)) and isinstance(
                attribute.value, (ast.Attribute, ast.Subscript)
            ):
                attribute = attribute.value  # the innermost alias.X attribute
            if isinstance(attribute, ast.Attribute):
                name = attribute.attr
                if name not in self.protocol.procedures:
                    # A sibling's global is spelled with the same ``pysafe``
                    # suffix a local would be (``_w3adatmd.as_`` for the
                    # module pointer ``as``), and reads back the same way.
                    mapped = self.back(name, store=isinstance(node.ctx, ast.Store))
                    if mapped is not None:
                        (self.writes if isinstance(node.ctx, ast.Store) else self.reads).add(mapped)
        elif isinstance(root, ast.Name):
            self.record(root.id, store=isinstance(node.ctx, ast.Store))
        else:
            self.generic_visit(node)
        for inner in ast.walk(node):
            if isinstance(inner, ast.Subscript):
                self.visit(inner.slice)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        root: ast.expr = node.value
        while isinstance(root, ast.Subscript):
            root = root.value
        if isinstance(root, ast.Name):
            self.record(root.id, store=isinstance(node.ctx, ast.Store))
        elif isinstance(root, ast.Attribute):
            self.visit_Attribute(
                ast.copy_location(
                    ast.Attribute(value=root.value, attr=root.attr, ctx=node.ctx), root
                )
            )
        else:
            self.visit(node.value)  # subscript of an expression, e.g. a masked RHS
        self.visit(node.slice)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        pass  # a nested definition: its dataflow is at the call sites

    def visit_Return(self, node: ast.Return) -> None:
        pass  # signature plumbing, not dataflow

    def visit_Raise(self, node: ast.Raise) -> None:
        """The exception class a raise names is scaffolding -- a statement
        stub for an abort, a STOP, a goto region's own class -- and is not a
        source symbol: one nested in a contained ``if`` once reached the
        generic visit and counted ``RuntimeError`` as a read the source never
        made. The value it carries is dataflow: ``call exit(iexit)`` is
        ``raise SystemExit(iexit)``, and the source reads ``iexit`` there."""
        if isinstance(node.exc, ast.Call):
            for argument in node.exc.args:
                self.visit(argument)
            for keyword_argument in node.exc.keywords:
                self.visit(keyword_argument.value)

    def visit_Global(self, node: ast.Global) -> None:
        pass


def span_rwset(
    tree: ast.Module, lo: int, hi: int, protocol: Protocol, own: str = ""
) -> tuple[set[str], set[str]]:
    """Read and write sets of the statements between lines ``lo`` and ``hi``.

    Walks the whole file's tree rather than re-parsing the slice, because a
    block's emitted lines can sit inside scaffolding -- a loop header, a
    try/except -- that straddles the boundary. Re-parsing the slice on its own
    would either fail or silently lose the header.

    Which statements belong to a block is decided by line span and nothing
    else. The pipeline this came from also skipped any ``if`` whose test
    mentioned its goto-region label, matched as the substring ``_g`` in a dump
    of the test -- which also matches ``want_gam``, so every optional-output
    block for a variable named ``gam`` was dropped from verification without
    saying so. Names that are scaffolding are neutralised where names are
    resolved; statements are never skipped for containing one.
    """
    visitor = _Visitor(protocol, own)

    def within(node: ast.AST) -> bool:
        line = getattr(node, "lineno", None)
        return line is not None and lo <= line <= hi

    def walk_stmt(node: ast.stmt) -> None:
        if not hasattr(node, "lineno"):
            return
        bodies = [
            getattr(node, attr)
            for attr in ("body", "orelse", "finalbody")
            if getattr(node, attr, None)
        ]
        if isinstance(node, ast.Try):
            # Never taken whole: a Try is scaffolding and its handlers carry
            # control flow the source spells as a goto, not as dataflow.
            for body in bodies:
                for stmt in body:
                    walk_stmt(stmt)
            for handler in node.handlers:
                for stmt in handler.body:
                    walk_stmt(stmt)
            return
        # Contained means the statement's whole extent, not just its own line
        # and its children's first lines: a backward-goto region opens with
        # ``while True:`` and ``try:`` on consecutive lines, and a block
        # whose span ends on that header (the call block right before NJOY
        # ``dldata``'s label 110) had the region's every read and write
        # attributed to it, because the ``try`` started inside the span
        # while the loop it belongs to ran to the end of the function.
        end = getattr(node, "end_lineno", None)
        contained = (
            within(node)
            and (end is None or end <= hi)
            and all(within(stmt) for body in bodies for stmt in body if hasattr(stmt, "lineno"))
        )
        if contained:
            visitor.visit(node)  # a raise: its class is scaffolding, its value a read
            return
        # Partially covered: take the header if its own line is in the span,
        # then descend. The alternative -- taking the whole statement -- would
        # attribute a neighbouring block's body to this one.
        if within(node):
            if isinstance(node, (ast.If, ast.While)):
                visitor.visit(node.test)
            elif isinstance(node, ast.For):
                visitor.visit(node.target)
                visitor.visit(node.iter)
        for body in bodies:
            for stmt in body:
                walk_stmt(stmt)

    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # The function's own bindings, computed only for the one the span
            # falls in: a file of hundreds of blocks is walked once per block.
            end = getattr(top, "end_lineno", None)
            overlaps = end is None or (top.lineno <= hi and lo <= end)
            visitor.bound = bound_names(top) if overlaps else frozenset()
            visitor.parameters = parameter_names(top) if overlaps else frozenset()
            for stmt in top.body:
                walk_stmt(stmt)
        else:
            visitor.bound = frozenset()
            visitor.parameters = frozenset()
            walk_stmt(top)
    return visitor.reads, visitor.writes


def parameter_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    """An emitted function's own parameters, positional and keyword-only."""
    return frozenset(a.arg for a in function.args.args + function.args.kwonlyargs)


def bound_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    """Every name an emitted function binds: its parameters and its assignment,
    loop and comprehension targets. What Python treats as local to it."""
    names = set(parameter_names(function))
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return frozenset(names)


STUB_LINE = re.compile(r"^\s*(?:[^#]*#.*\(infra stub\)|#.*)$")
"""A line the transform emitted for a framework stub, whatever the stub's
statement is: a ``pass`` for a call that does nothing here, a ``raise`` for
an abort (``endrun``). Only ``pass`` used to count, so a block that was
nothing but an abort -- whose message reads the source counts and the raise
drops -- failed instead of being waived by name."""


CONTROL_LINE = re.compile(r"^\s*(?:(?:if|elif|for|while)\b[^#]*:|else\s*:|pass)\s*(?:#.*)?$")
"""A line of control flow with nothing of its own: a condition, a loop
header, an ``else``, a ``pass``. Around stub markers it is still a stub."""


def stubbed_blocks(candidate: Candidate) -> dict[str, str]:
    """``"sub/Bnnn" -> reason`` for every block emitted as stub markers only.

    A ``call ncd_pio_openfile(ncid, locfn)`` reads two names on the source
    side and is a ``pass`` on the target side, because the framework is
    stubbed, not translated. The check is right to call that a disagreement
    -- the translation does not do what the source does there -- and its
    answer for a block an operator has looked at is a *waiver*, named in
    the verdict. These are the waivers the transform's own output justifies:
    a block whose every emitted statement is a stub marker. A block that
    mixes physics with a stub is not among them; it fails, and that is the
    right answer for it.
    """
    protocol = candidate.notes.get("rwset") or {}
    emitted = protocol.get("file")
    if not emitted:
        return {}
    text = next((c.decode() for p, c in candidate.files.items() if p.name == emitted), None)
    if text is None:
        return {}
    lines = text.splitlines()
    waived: dict[str, str] = {}
    for block in protocol.get("blocks") or []:
        span = block.get("lines") or []
        if len(span) != 2:
            continue
        body = [ln for ln in lines[span[0] - 1 : span[1]] if ln.strip()]
        stubs = [ln for ln in body if "(infra stub)" in ln]
        if stubs and all(STUB_LINE.match(ln) or CONTROL_LINE.match(ln) for ln in body):
            # ``if (stats%l_sample) then / call stats_update(...) / end if``
            # (CLUBB) is a stub under a condition: the condition is read on
            # both sides, and the only disagreement is the stub's actuals.
            calls = sorted({ln.split("#", 1)[1].split("(")[0].strip() for ln in stubs})
            waived[f"{block['subprogram']}/{block['block']}"] = "framework stub: " + ", ".join(
                calls
            )
    return waived


class ReadWriteSetVerifier(StaticVerifier):
    """Fail any block whose translation reads or writes a different set."""

    name = "static.rwset"
    provides = Confidence.SAMPLED

    def check(
        self,
        unit: Unit,
        candidate: Candidate,
        workspace: Path,
        executor: Executor,
        config: dict[str, Any],
    ) -> Verdict:
        protocol = Protocol.from_notes(candidate.notes)
        if protocol is None:
            # Fail closed. A Transform that records nothing is not a Transform
            # that passed; it is one this gate could not read.
            return self._verdict(
                candidate,
                Confidence.FAILED,
                {"blocks_checked": 0},
                f"transform {candidate.transform!r} recorded no rwset protocol in "
                "Candidate.notes, so its dataflow cannot be cross-checked",
            )

        source = self._emitted_source(candidate, protocol)
        if source is None:
            return self._verdict(
                candidate,
                Confidence.FAILED,
                {"blocks_checked": 0},
                f"candidate has no file {protocol.file!r} for its rwset spans to index",
            )
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return self._verdict(
                candidate,
                Confidence.FAILED,
                {"blocks_checked": 0},
                f"emitted file does not parse: {exc}",
            )

        waivers = {str(k): str(v) for k, v in (config.get("waivers") or {}).items()}
        if config.get("waive_stub_blocks"):
            # Every waiver still lands in the verdict's detail, by name.
            waivers = {**stubbed_blocks(candidate), **waivers}
        deferred = set(candidate.deferred)

        checked = 0
        excused_reads = 0
        waived: list[str] = []
        failures: list[dict[str, Any]] = []
        for block in protocol.blocks:
            key = f"{block['subprogram']}/{block['block']}"
            if key in deferred and not block.get("in_place"):
                # No mechanical translation exists; nothing to compare. A
                # block deferred in place is a translated construct around
                # one refused statement, and its span is judged like any.
                continue
            # A waiver names a block by its id (``covcal/B065``) or, stably,
            # by its source lines (``covcal/L120-L131``). Block ids are the
            # transform's chunking and shift when a rule before the block
            # starts splitting or merging differently -- a survey's waivers
            # keyed under one engine missed every block under the next --
            # while the source lines the block came from do not move.
            stable = _source_key(block)
            waiver = waivers.get(key)
            if waiver is None and stable is not None:
                waiver = waivers.get(stable)
            if waiver is not None:
                waived.append(f"{key}{'' if stable is None else f' ({stable})'}: {waiver}")
                continue
            lo, hi = block["lines"]
            reads, writes = span_rwset(
                tree, int(lo), int(hi), protocol, own=str(block["subprogram"])
            )
            checked += 1
            want_reads, want_writes = set(block["reads"]), set(block["writes"])
            # A read the source makes only as the argument of a call a
            # framework stub replaced is not a read the target can make:
            # the transform names those, and they are excused only where
            # the target indeed does not read them.
            dropped = set(block.get("dropped_reads") or []) - reads
            excused_reads += len(dropped)
            want_reads -= dropped
            if reads != want_reads or writes != want_writes:
                failures.append(
                    {
                        "block": key,
                        # The stable name an operator can waive it under.
                        **({"source": stable} if stable is not None else {}),
                        "reads_source_only": sorted(want_reads - reads),
                        "reads_target_only": sorted(reads - want_reads),
                        "writes_source_only": sorted(want_writes - writes),
                        "writes_target_only": sorted(writes - want_writes),
                    }
                )

        metrics = {
            "blocks_checked": checked,
            "blocks_matched": checked - len(failures),
            "blocks_deferred": len(deferred),
            "blocks_waived": len(waived),
            "reads_excused_by_stubs": excused_reads,
            "failures": failures,
        }
        if failures:
            listed = ", ".join(
                f["block"] + (f" ({f['source']})" if "source" in f else "") for f in failures[:5]
            )
            more = f" (+{len(failures) - 5} more)" if len(failures) > 5 else ""
            return self._verdict(
                candidate,
                Confidence.FAILED,
                metrics,
                f"{len(failures)}/{checked} blocks disagree: {listed}{more}",
            )
        # Every waiver is named in the detail. A gate that passed because
        # something was skipped has to say what it skipped.
        detail = f"{checked} blocks match"
        if waived:
            detail += "; waived " + "; ".join(waived)
        return self._verdict(candidate, Confidence.SAMPLED, metrics, detail)

    def _verdict(
        self, candidate: Candidate, confidence: Confidence, metrics: dict[str, Any], detail: str
    ) -> Verdict:
        return Verdict(
            unit=candidate.unit,
            candidate=candidate.digest(),
            verifier=self.name,
            confidence=confidence,
            metrics=metrics,
            detail=detail,
        )

    @staticmethod
    def _emitted_source(candidate: Candidate, protocol: Protocol) -> str | None:
        for path, content in candidate.files.items():
            if not protocol.file or str(path) == protocol.file:
                return content.decode()
        return None


def factory(**_config: Any) -> ReadWriteSetVerifier:
    return ReadWriteSetVerifier()
