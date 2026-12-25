"""Fortran statements, written as NumPy.

The floor above ``expressions``: everything that emits a *line* rather than a
value. An assignment, a construct, a call. The expression layer answers what
a value is spelled like; this one decides what happens to it -- and the
decisions worth reading are the ones where Fortran's statement means more
than its Python lookalike:

* Assigning to a whole array is a copy into its storage, not a rebinding, so
  the target grows ``[...]``. Assigning a whole derived type is a deep copy.
* A WHERE is not an ``if``: its mask is an array, its assignments gather, and
  nesting ANDs the masks together.
* A ``do v = hi, lo, -1`` counts down through its last element; a slice's stop
  edge cannot say "one before the start", so the bounds shift differently by
  the sign of the step -- and a variable step defers the sign to run time.
* A ``goto`` is refused unless it is one of the two shapes that structure
  cleanly: the loop-exit pattern (label immediately after ``end do``), and the
  forward region (jump to a later label at the same level), which becomes a
  labelled exception because it escapes any nesting depth.
* An ``intent(out)`` argument does not exist on the target side: the callee
  returns it, and the call site assigns it back -- into the buffer, for an
  array, because the caller may be aliasing it.
* An I/O statement that writes a variable -- READ into its item list, INQUIRE
  into its specifiers, OPEN into NEWUNIT= -- is translated through the
  runtime's unit table rather than stubbed: a ``pass`` drops those writes and
  tells the read/write gate that nothing happened. So is a WRITE to a unit an
  OPEN in the same body connected to a file: what it writes is a file rather
  than a variable, but for a subprogram whose only product is that file the
  stub is not a lossy translation, it is an empty one. A WRITE anywhere else
  -- ``*``, a bare unit number, a unit the caller connected -- is a log, and
  is the stub it always was.

Anything else -- a computed goto, an edit descriptor the runtime does not
implement, an ELSEWHERE with its own mask -- raises ``NoRule`` and becomes a
deferred site.

Refusal here has two spellings, ``NoRule`` from this layer and its rules, and
``Unanalyzable`` out of ``semantics``; ``REFUSED`` is both, and is what the
Transform catches to defer a block.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar

from recast import references
from recast.fortran import intrinsics
from recast.fortran._parse import f03, f08, walk
from recast.fortran.interface import CONFLICTING_BOUNDS, emit_name, names_in, node_span
from recast.fortran.rwset import (
    associated_by,
    associations,
    declared_length,
    fitted_length,
    names_used,
    returned_length,
    scalar_variable,
    written_names,
    written_through,
)
from recast.fortran.semantics import Designator, Semantics, Unanalyzable
from recast.transform.numpy.calls import CallSite
from recast.transform.numpy.expressions import (
    NON_NEGATIVE_INQUIRIES,
    REFUSED,
    RUN_ORIGIN,
    Expressions,
    function_outputs,
    supplied_dummies,
    supplies_outputs,
)
from recast.transform.numpy.lanes import lane_nest
from recast.transform.numpy.names import Names
from recast.transform.numpy.vocabulary import pysafe
from recast.transform.rules import NoRule

DERIVED_TYPE = re.compile(r"UNKNOWN\((?:TYPE|CLASS)\((\w+)\)\)", re.IGNORECASE)

__all__ = ["REFUSED", "Statements"]

INT_SENTINEL = -2147483647
"""``INT32_MIN + 1``: the fill for an undefined integer under ``poison_integers``.

An "impossible" index, so a read of an unwritten cell crashes on the subscript
or moves the answer, rather than passing as a plausible one. The value is the
one the tool this arm came from uses; a different sentinel would be a different
experiment.
"""

BOZ_LITERAL = re.compile(r"([BOZ])(['\"])([0-9A-F]+)\2", re.IGNORECASE)
BOZ_RADIX = {"B": 2, "O": 8, "Z": 16}


class BozValue(str):
    """A BOZ constant of a DATA value list, held as its bits until the object
    it initializes is known: the value is the integer of those bits at that
    object's size, so it cannot be spelled before the pairing."""

    bits: int


def boz_value(node: Any) -> BozValue:
    """``Z"1FFFFFF"``, ``B'101'``, ``O'17'``: the bits a BOZ literal spells."""
    text = str(node)
    found = BOZ_LITERAL.fullmatch(text)
    if found is None:
        raise NoRule(f"BOZ literal {text} not spelled as a prefix and quoted digits")
    value = BozValue(text)
    value.bits = int(found.group(3), BOZ_RADIX[found.group(1).upper()])
    return value


def undefined_array(owner: Any, shape: str, dtype: str) -> str:
    """An array Fortran leaves undefined, as this backend spells it.

    ``shape`` is the ``(a, b,)`` or ``np.shape(x)`` argument text, already
    formed. ``owner`` is whichever layer carries the two poison flags.

    Every site that would emit ``np.empty`` for undefined memory goes through
    here, because the tool this was taken from poisons by patching ``np.empty``
    itself and so reaches all of them at once -- the automatic locals, the
    intent(out) buffers, *and* the arrays an ``ALLOCATE`` statement brings into
    existence. Covering three of the four would report a clean run for a defect
    in the fourth.

    ``np.empty_like``, which an ``ALLOCATE`` with ``SOURCE=``/``MOLD=`` emits,
    is deliberately not covered: that patch reaches ``np.empty`` and not
    ``np.empty_like``, so poisoning it here would be this backend answering a
    question the experiment does not ask.

    Unpoisoned, the buffer is *zeroed* rather than merely allocated. Fortran
    leaves it undefined and this backend cannot make it defined, but it can
    choose which undefined: ``np.empty`` hands back whatever the heap last
    held, so a read of an unwritten cell answers differently on a dirty heap
    than on a clean one, and an ``intent(out)`` argument a subprogram returns
    early without ever assigning -- a guard rejecting its own arguments -- is
    not comparable against anything at all. Zero is reproducible, which is
    what makes a wrong number findable, and what lets the differential gate
    compare an output neither side defined instead of comparing two heaps.
    Making an undefined read *visible* is what the poison flags above are for.
    """
    if getattr(owner, "poison_undefined", False):
        if dtype in ("np.float64", "np.float32"):
            return f"np.full({shape}, np.nan, dtype={dtype})"
        if getattr(owner, "poison_integers", False) and dtype in ("np.int32", "np.int64"):
            return f"np.full({shape}, {INT_SENTINEL}, dtype={dtype})"
    return f"np.zeros({shape}, dtype={dtype})"


ALLOCATED_DTYPES = {
    "float64": "np.float64",
    "float32": "np.float32",
    "int32": "np.int32",
    "int64": "np.int64",
    "bool": "np.bool_",
    "str": "object",
    "complex128": "np.complex128",
    "complex64": "np.complex64",
    "float128": "_fq_dtype()",
}

SCALAR_ZEROS = {
    "float64": "0.0",
    "float32": "np.float32(0.0)",
    "int32": "0",
    "int64": "0",
    "bool": "False",
    "str": "''",
    "complex128": "0j",
    "complex64": "np.complex64(0)",
    "float128": "_fq(0)",
}
"""The determinizing prologue's value for an unassigned scalar, by dtype."""


CONSTRUCT_HEADS: tuple[type, ...] = (
    f03.If_Then_Stmt,
    f03.Else_If_Stmt,
    f03.Select_Case_Stmt,
    f03.Case_Stmt,
    f03.Nonlabel_Do_Stmt,
    f03.Label_Do_Stmt,
    f03.Where_Construct_Stmt,
    f03.Masked_Elsewhere_Stmt,
    f03.Forall_Construct_Stmt,
    f03.Associate_Stmt,
    f03.Select_Type_Stmt,
    f03.Type_Guard_Stmt,
    f08.Block_Stmt,
)
"""The statements a construct owns: its header, the ELSE IF and CASE
selectors between its arms. The arms' own statements are rendered one by one
and answer for themselves."""


def wide_locals_named(node: Any, wide: Any) -> list[str]:
    """The names of ``wide`` (lower-case locals) a statement references, in
    name order.

    A construct answers for its own statements only (``CONSTRUCT_HEADS``); a
    simple statement for all of it. A component name (``s%o``) and an
    argument keyword (``f(o=1)``) name no local and are passed over."""
    children = getattr(node, "children", None) or ()
    if isinstance(node, (f03.Name, str)):
        parts: list[Any] = [node]
    elif any(isinstance(child, CONSTRUCT_HEADS) for child in children):
        parts = [child for child in children if isinstance(child, CONSTRUCT_HEADS)]
    else:
        parts = [node]
    found: set[str] = set()
    for part in parts:
        skipped: set[int] = set()
        for ref in walk(part, f03.Data_Ref):
            for item in ref.children[1:]:
                head = item.children[0] if isinstance(item, f03.Part_Ref) else item
                skipped.add(id(head))
        for spec in walk(part, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            skipped.add(id(spec.children[0]))
        for name in walk(part, f03.Name):
            key = str(name).lower()
            if key in wide and id(name) not in skipped:
                found.add(key)
    return sorted(found)


def allocated_dtype(dtype: Any) -> str:
    """The NumPy dtype an array declared ``dtype`` is built as.

    A declared type this table cannot spell -- a kind the frontend could not
    resolve, a base type it marked UNKNOWN -- is refused, not built as
    float64. An array of the wrong type is a translation that runs and
    answers wrong: a ``complex(kind = core_rknd)`` function result came out
    ``np.zeros(..., dtype=np.float64)`` and the gate, unable to compare a
    complex, never said so (#20).
    """
    spelled = ALLOCATED_DTYPES.get(str(dtype))
    if spelled is None:
        raise NoRule(f"array of declared type {dtype!r}: no NumPy dtype spells it")
    return spelled


"""Declared dtype -> the dtype an ``allocate`` requests. Anything else gets
``np.float64``, which is what the declaration meant if it said nothing --
except a derived type, which is not a dtype at all; see ``derived_array``."""


def derived_array(type_name: str, extents: list[str], known: dict[str, Any]) -> str | None:
    """An array of a derived type, as an object array already filled.

    ``np.empty(dtype=object)`` would hold ``None``s, and the first
    ``x(i)%c = ...`` against one is an AttributeError -- Fortran has the
    elements existing the moment the array does. Returns ``None`` for a type
    nothing here defines, which leaves the caller to say so its own way.
    """
    if type_name not in known:
        return None
    count = extents[0] if len(extents) == 1 else f"np.prod(({', '.join(extents)}))"
    return f"np.array([_make_{type_name}() for _ in range({count})], dtype=object)"


UNIT_NAME = re.compile(r"[a-z_]\w*")
ELEMENT_UNIT = re.compile(r"([a-z_]\w*)\s*\((.*)\)", re.S)

A_EDIT = re.compile(r"(?<![a-z])a(?![a-z])")
"""An ``A`` edit descriptor in a format's text: ``a``, ``a6``, ``2a6``."""


def _format_text(format_: Any) -> str:
    """A literal format's descriptors, lowercased, with any quoted strings
    inside it blanked out; empty for a format that is not a literal."""
    if not isinstance(format_, f03.Char_Literal_Constant):
        return ""
    text = str(format_.children[0]).strip("'\"").lower()
    return re.sub(r"'[^']*'|\"[^\"]*\"", " ", text)


IO_STATEMENTS = (
    f03.Write_Stmt,
    f03.Read_Stmt,
    f03.Print_Stmt,
    f03.Open_Stmt,
    f03.Close_Stmt,
    f03.Inquire_Stmt,
    f03.Rewind_Stmt,
    f03.Backspace_Stmt,
    f03.Endfile_Stmt,
    f03.Flush_Stmt,
    f03.Wait_Stmt,
)
"""The statements that move records rather than numbers.

One that the rules cannot spell -- IOSTAT= on a WRITE, an implied-do item,
an internal READ from a character array -- is deferred as itself: its own
block at the top level,
a refusal in place inside a construct (``_io_statement``). It never takes
the loop or the branch around it, whose numbers do not depend on the
record it moved.
"""

SYSTEM_SUBROUTINES = intrinsics.SUBROUTINE - {"move_alloc", "mvbits"}
"""Intrinsic subroutines whose answer comes from the system rather than
from their arguments: the clock, the command line, the environment, the
random generator. No translation reproduces what they wrote, so a call is
deferred the way an I/O statement is."""

PROCESS_CALLS = frozenset({"exit", "abort", "flush"})

MPI_ONE_RANK: dict[str, tuple[str, ...]] = {
    # The MPI library's Fortran bindings (``use mpi`` / ``mpif.h``), by the
    # role of each positional argument: ``out`` an INTEGER the call defines
    # (a request, a rank), ``ierror`` the status code, ``type`` the datatype
    # (a named one: a pair type, ``MPI_2DOUBLE_PRECISION`` of MINLOC, is two
    # values per count), ``-`` an argument the one-rank answer does not read
    # (op, communicator, root).
    "mpi_comm_rank": ("-", "rank", "ierror"),
    "mpi_comm_size": ("-", "size", "ierror"),
    "mpi_barrier": ("-", "ierror"),
    "mpi_bcast": ("buf", "count", "type", "-", "-", "ierror"),
    "mpi_allreduce": ("send", "recv", "count", "type", "-", "-", "ierror"),
    "mpi_reduce": ("send", "recv", "count", "type", "-", "-", "-", "ierror"),
    "mpi_allgather": ("send", "count", "type", "recv", "-", "-", "-", "ierror"),
    "mpi_gather": ("send", "count", "type", "recv", "-", "-", "-", "-", "ierror"),
    "mpi_scatter": ("send", "-", "-", "recv", "count", "type", "-", "-", "ierror"),
    "mpi_send": ("buf", "count", "type", "peer", "tag", "-", "ierror"),
    "mpi_isend": ("buf", "count", "type", "peer", "tag", "-", "request", "ierror"),
    "mpi_recv": ("buf", "count", "type", "peer", "tag", "-", "-", "ierror"),
    "mpi_irecv": ("buf", "count", "type", "peer", "tag", "-", "request", "ierror"),
    "mpi_wait": ("request", "-", "ierror"),
    "mpi_waitall": ("count", "requests", "-", "ierror"),
}
"""The MPI calls ``Statements.mpi_ranks == 1`` answers."""
"""GNU extensions called as subroutines with a fixed meaning: ``call
exit(status)`` and ``call abort()`` end the program like STOP, ``call
flush(unit)`` is the FLUSH statement. Taken only when the tree declares no
procedure of that name."""

FORMAT_SUPPORTED = re.compile(
    r"\(\s*(?:(?:\d*\s*(?:I\d+(?:\.\d+)?|F\d+\.\d+"
    r"|E[SN]?\d+\.\d+(?:E\d+)?|G\d+\.\d+|A(?:\d+)?|L\d+|\d*X|/"
    r"|'[^']*'|\"[^\"]*\"))\s*(?:,\s*)?)*\)",
    re.I,
)
"""The edit descriptors ``_f_fmt_write`` and ``_f_read`` implement. A
formatted transfer using anything else is refused rather than silently
list-directed."""

READ_DTYPES = frozenset({"float64", "float32", "int32", "int64", "bool", "str"})
"""Item types ``_f_read`` can parse a field into. A derived type or a
complex is refused: guessing at its input form would put wrong numbers in
the right variables."""

OPEN_SPECS = frozenset({"FILE", "STATUS", "ACCESS", "FORM", "POSITION", "ACTION", "RECL"})
"""OPEN specifiers the runtime honours. Anything else -- ERR=, ASYNCHRONOUS=,
a CONVERT= the connection would have to reinterpret every record through --
is refused by name."""

INQUIRE_SPECS = frozenset(
    {
        "OPENED",
        "EXIST",
        "NAMED",
        "NAME",
        "NUMBER",
        "SIZE",
        "POS",
        "IOSTAT",
        "IOMSG",
        "FORM",
        "ACCESS",
        "ACTION",
        "POSITION",
        "SEQUENTIAL",
        "DIRECT",
        "FORMATTED",
        "UNFORMATTED",
        "RECL",
        "NEXTREC",
    }
)
"""INQUIRE output specifiers ``_f_inquire`` can answer."""


def sincos_pairs(subprogram: Any, register: Any, is_array: Any = None) -> frozenset[int]:
    """``id`` of the operands of the SIN and COS references GCC computes by
    one ``sincosf`` call.

    From ``-O1`` GCC's sincos pass (``execute_cse_sincos_1``) turns a SIN and
    a COS of the same SSA value into one ``sincos`` call -- and gfortran
    makes them ``const`` (``-fno-math-errno``), so the two loads of the
    operand are one value wherever no store comes between. WW3's w3sln1
    (``COSU = COS(USDIR)``, ``SINU = SIN(USDIR)``) and w3iope
    (``... * COS(UD(IS(1)))`` in WNDX's statement, ``SIN(UD(IS(1)))`` in
    WNDY's) call ``sincosf``. Taken here only where it is certain: the same
    operand text in one statement or in a run of sibling assignments whose
    targets are scalars ``register`` says live in registers (a local, not
    SAVE, not an array), none of them a name of the operand; any other
    statement ends the run, and so does a statement that calls a function
    (``is_array`` says which references are not calls): the callee may
    write a memory operand, and GCC loads it again after the call."""
    paired: set[int] = set()

    def references(node: Any) -> list[tuple[str, str, Any, set[str]]]:
        found = []
        for ref in walk(node, f03.Intrinsic_Function_Reference):
            name = str(ref.children[0]).lower()
            if name not in ("sin", "cos"):
                continue
            args = list(getattr(ref.children[1], "children", ()) or ())
            if len(args) != 1 or isinstance(args[0], f03.Actual_Arg_Spec):
                continue
            text = re.sub(r"\s+", "", str(args[0])).lower()
            found.append((name, text, args[0], set(names_in(args[0]))))
        return found

    def calls(statement: Any) -> bool:
        """Whether the statement references a function that is not an
        intrinsic (an unknown name counts as one)."""
        if any(True for _ in walk(statement, f03.Function_Reference)):
            return True
        return any(
            not (is_array is not None and is_array(str(ref.children[0]).lower()))
            for ref in walk(statement, f03.Part_Ref)
        )

    def run(statements: list[Any]) -> None:
        open_: dict[str, tuple[list[tuple[str, Any]], set[str]]] = {}

        def close(texts: list[str]) -> None:
            for text in texts:
                calls, _ = open_.pop(text)
                if {kind for kind, _ in calls} == {"sin", "cos"}:
                    paired.update(id(arg) for _, arg in calls)

        for statement in statements:
            if isinstance(statement, f03.Assignment_Stmt) and not calls(statement):
                for kind, text, arg, names in references(statement.children[2]):
                    open_.setdefault(text, ([], names))[0].append((kind, arg))
                target = statement.children[0]
                local = isinstance(target, f03.Name) and register(str(target).lower())
                if local:
                    assigned = str(target).lower()
                    close([t for t, (_, names) in open_.items() if assigned in names])
                else:
                    close(list(open_))
                continue
            close(list(open_))
            content = getattr(statement, "content", None)
            if content:
                run(list(content))
        close(list(open_))

    for part in walk(subprogram, f03.Execution_Part):
        run(list(part.content))
        break
    return frozenset(paired)


def _loops_whose_index_is_read_after(subprogram: Any) -> set[int]:
    """The DO constructs whose loop variable a later statement reads before
    anything redefines it -- where Fortran's completion value (one step past
    the end) and Python's (the last value) differ and are observed.

    A later DO over the same variable, or an assignment to it, redefines it
    first and closes the question; ``i`` and ``k`` are reused by most loops
    of a module, and an ``else`` on every one of them would be noise. The
    search loops that read their index (CLUBB's ``lscale_width_vert_avg``)
    are what this finds."""
    from recast.fortran.interface import names_in, node_span

    def index_of(statement: Any) -> str | None:
        control = walk(statement, f03.Loop_Control)
        if control and control[0].children[1] is not None:
            return str(control[0].children[1][0]).lower()
        return None

    constructs = (
        f03.If_Construct,
        f03.Case_Construct,
        f03.Block_Nonlabel_Do_Construct,
        f03.Block_Label_Do_Construct,
        f03.Where_Construct,
    )

    def nesting(node: Any) -> int:
        depth = 0
        parent = getattr(node, "parent", None)
        while parent is not None:
            if isinstance(parent, constructs):
                depth += 1
            parent = getattr(parent, "parent", None)
        return depth

    arm_breaks = (
        f03.Else_Stmt,
        f03.Else_If_Stmt,
        f03.End_If_Stmt,
        f03.Case_Stmt,
        f03.End_Select_Stmt,
        f03.End_Do_Stmt,
        f03.Elsewhere_Stmt,
        f03.End_Where_Stmt,
    )

    def arm_end(node: Any) -> int | None:
        """The last line of the branch ``node`` sits in: up to the next
        else/case/end of its enclosing construct."""
        parent = getattr(node, "parent", None)
        if parent is None:
            return None
        siblings = list(getattr(parent, "content", None) or getattr(parent, "children", None) or ())
        after = False
        for sibling in siblings:
            if sibling is node:
                after = True
                continue
            if after and isinstance(sibling, arm_breaks):
                item = getattr(sibling, "item", None)
                span = getattr(item, "span", None) if item is not None else None
                return span[0] - 1 if span else None
        _, end = node_span(parent)
        return end

    header = walk(subprogram, (f03.Subroutine_Stmt, f03.Function_Stmt))
    dummies: set[str] = set()
    if header:
        dummy_list = header[0].children[2]
        dummies = {str(d).lower() for d in getattr(dummy_list, "items", ()) or ()}

    marked: set[int] = set()
    for loop in walk(subprogram, (f03.Block_Nonlabel_Do_Construct, f03.Block_Label_Do_Construct)):
        do_statement = walk(loop, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt))
        variable = index_of(do_statement[0]) if do_statement else None
        _, end_line = node_span(loop)
        if variable is None or end_line is None:
            continue
        if variable in dummies:
            # The caller reads it after the call, whatever this body does.
            marked.add(id(loop))
            continue
        depth = nesting(loop)
        skip_until = end_line
        for statement in walk(subprogram):
            item = getattr(statement, "item", None)
            span = getattr(item, "span", None) if item is not None else None
            if not span or span[0] <= skip_until:
                continue
            # A redefinition closes the question only where it is certain
            # to run before any read: at the loop's own nesting or above.
            # One inside an IF arm, or in an enclosing loop's later pass,
            # hides a read in the sibling arm (ledger #32 row 10).
            certain = nesting(statement) <= depth
            if isinstance(statement, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt)):
                if index_of(statement) == variable:
                    # A later ``do`` over the same variable is judged by its
                    # *construct*'s nesting, not the header statement's: the
                    # header always sits one level inside its own construct, so
                    # ``nesting(statement)`` would read a sibling loop as deep
                    # and never let it close the question. The construct at this
                    # loop's level or above certainly redefines the index before
                    # the read; one inside an IF arm does not.
                    construct = getattr(statement, "parent", statement)
                    if nesting(construct) <= depth:
                        break  # redefined by the next loop over it
                    # A deeper loop over the same variable: what its body
                    # reads is its own index. Resume after it.
                    _, inner_end = node_span(construct)
                    skip_until = inner_end or span[0]
                    continue
                # Another loop's header may still read it in its bounds
                # (``do k_avg = k_avg_lower, k_avg_upper``): checked below.
            if isinstance(statement, f03.Assignment_Stmt):
                target = statement.children[0]
                if isinstance(target, f03.Name) and str(target).lower() == variable:
                    if certain:
                        break  # redefined by assignment
                    if variable in names_in(statement.children[2]):
                        marked.add(id(loop))  # ``j = j + 1`` in one arm: read first
                        break
                    # A deeper ``j = 0`` defines it for the rest of its own
                    # arm; a sibling arm may still read the loop's value.
                    skip_until = arm_end(statement) or span[0]
                    continue
            if variable in names_in(statement):
                marked.add(id(loop))
                break
    return marked


def _base_name(designator: Any) -> str | None:
    """The variable a designator names: ``a`` of ``a``, ``a(i)``, ``a%b(i)``."""
    while isinstance(designator, (f03.Part_Ref, f03.Data_Ref)):
        designator = designator.children[0]
    return str(designator).lower() if isinstance(designator, f03.Name) else None


def _write_unit(write: Any) -> Any:
    """The unit a WRITE names, as it is spelled."""
    for spec in walk(write.children[0], f03.Io_Control_Spec):
        keyword, value = spec.children
        if keyword is None or str(keyword).upper() == "UNIT":
            return value
    return None


def _subscripts_of(designator: Any) -> Any:
    """A ``Part_Ref``'s subscript list, or ``None`` for anything else."""
    return designator.children[1] if isinstance(designator, f03.Part_Ref) else None


def _spelled(node: Any) -> str | None:
    """Source text compared as text: blanks and case do not make it differ."""
    return None if node is None else str(node).lower().replace(" ", "")


def goto_targets(node: Any) -> set[str]:
    """Every label a jump under ``node`` may land on.

    A plain ``goto L``, each label of a computed ``goto (L1, L2), i`` and the
    three of an arithmetic ``if (e) L1, L2, L3``.
    """
    reached = {str(goto.children[0]) for goto in walk(node, f03.Goto_Stmt)}
    for computed in walk(node, f03.Computed_Goto_Stmt):
        reached.update(str(label) for label in computed.children[0].children)
    for arithmetic in walk(node, f03.Arithmetic_If_Stmt):
        reached.update(str(label) for label in arithmetic.children[1:])
    return reached


@dataclass
class RegionEvents:
    """Where the goto regions of one statement sequence open and close.

    ``before[i]`` are the events to emit before statement ``i``, in order:
    ``("close", L)`` ends the innermost open region, ``("try", L)`` opens a
    forward region and ``("loop", L)`` a backward one. ``after[i]`` holds
    the ``("endloop", L)`` that ends a backward region after statement
    ``i``. Regions nest properly, so a close always ends the innermost open
    region.

    A sequence the regions do not cover is one flat dispatch instead
    (``flat_dispatch``): ``("dispatch", V)`` before its first statement,
    ``("step", L)`` before each label it lands on, ``("enddispatch", V)``
    after its last statement, and ``stops`` maps each label to its
    statement's index.
    """

    before: dict[int, list[tuple[str, str]]] = field(default_factory=dict)
    after: dict[int, list[tuple[str, str]]] = field(default_factory=dict)
    stops: dict[str, int] = field(default_factory=dict)


def covers(
    events: RegionEvents, labelled: dict[int, str], targets: dict[int, set[str]], count: int
) -> bool:
    """Whether every jump to a label of the sequence sits in that label's region.

    A goto whose label has no region open around it is the one ``jump``
    refuses. Labels of an enclosing or a nested sequence are not this one's.
    """
    own = set(labelled.values())
    active: list[str] = []
    for at in range(count):
        for kind, label in events.before.get(at, ()):
            if kind == "close":
                active.pop()
            else:
                active.append(label)
        if (targets.get(at, set()) & own) - set(active):
            return False
        for _ in events.after.get(at, ()):
            active.pop()
    return True


def flat_dispatch(
    labelled: dict[int, str], targets: dict[int, set[str]], count: int, var: str
) -> RegionEvents:
    """The whole sequence as one resume-index dispatch.

    Labels that interleave -- a forward jump over a label a later goto
    loops back to, a computed goto used as a return address into a shared
    tail -- do not nest as regions. Every label jumped to becomes a stop:
    the statements from each stop to the next run under ``if V <= i``,
    inside one ``while True``/``try`` whose handler sets ``V`` to the stop
    of the label raised and restarts. Falling through runs the next stop's
    statements, because ``V`` is still at most their index. The nesting is
    three blocks however many labels there are.
    """
    reached = set().union(*targets.values()) if targets else set()
    stops = {label: at for at, label in sorted(labelled.items()) if label in reached}
    events = RegionEvents(stops=stops)
    events.before.setdefault(0, []).append(("dispatch", var))
    for label, at in stops.items():
        if at > 0:
            events.before.setdefault(at, []).append(("step", label))
    events.after.setdefault(count - 1, []).append(("enddispatch", var))
    return events


def plan_regions(
    labelled: dict[int, str],
    targets: dict[int, set[str]],
    consumed: set[str],
    count: int,
    max_depth: int,
) -> RegionEvents:
    """Structure the gotos of a sequence of ``count`` statements as regions.

    ``labelled`` maps a statement's index to the label it carries -- on any
    statement, since ``40 result = 0.0`` is ``40 continue`` followed by the
    assignment -- and ``targets`` the labels jumped to from under each
    statement. The rule, applied to every sub-range in turn:

    * a label with a ``goto`` to it *later* in the range, or from inside the
      labelled statement itself, spans a loop: from the label to the last
      such goto. ``1 if (khi-klo > 1) then ... goto 1 endif`` (Numerical
      Recipes' bisection in Duo's splint) is a loop of that one statement.
      A label inside another label's loop belongs to that loop's body and
      is planned there.
    * of the labels left, one with a ``goto`` to it *earlier* in the range
      is an early exit: everything before it is wrapped in a ``try`` whose
      handler catches that label, and the label's statement follows. The
      outermost region belongs to the last such label, so the scan runs
      from the end. A label jumped to from both sides is a loop with an
      entry: the ``try`` before it lands on the loop's first iteration.
    * otherwise the lowest loop is taken: ``while True`` around its span,
      the goto restarting it, and the rest of the range after it.

    Labels taken here are added to ``consumed``; past ``max_depth`` nested
    regions nothing more is formed and the gotos left refuse.
    """
    events = RegionEvents()

    def jumps(label: str, low: int, high: int) -> list[int]:
        return [at for at in range(low, high) if label in targets.get(at, ())]

    def plan(low: int, high: int, depth: int) -> None:
        if depth > max_depth:
            return
        here = {at: label for at, label in labelled.items() if low <= at < high}
        here = {at: label for at, label in here.items() if label not in consumed}
        loops = {}
        for at, label in here.items():
            back = jumps(label, at, high)
            if back:
                loops[at] = back[-1]

        def from_label(at: int, high: int, depth: int) -> None:
            """The range from a taken label on: its loop, if it heads one."""
            if at not in loops:
                plan(at, high, depth)
                return
            events.before.setdefault(at, []).append(("loop", here[at]))
            events.after.setdefault(loops[at], []).append(("endloop", here[at]))
            plan(at, loops[at] + 1, depth + 1)
            plan(loops[at] + 1, high, depth)

        for at in sorted(here, reverse=True):
            label = here[at]
            if not jumps(label, low, at):
                continue
            if any(start < at <= end for start, end in loops.items()):
                continue
            consumed.add(label)
            events.before.setdefault(low, []).append(("try", label))
            events.before.setdefault(at, []).append(("close", label))
            plan(low, at, depth + 1)
            from_label(at, high, depth)
            return
        for at in sorted(loops):
            consumed.add(here[at])
            plan(low, at, depth)
            from_label(at, high, depth)
            return

    plan(0, count, 0)
    return events


@dataclass
class Statements:
    """Render Fortran statements for one subprogram.

    Holds the state a statement can leave behind for a later one: the mask a
    WHERE puts over its body, the labels a ``do`` consumes as its exit, the
    bounds an ``allocate`` gives an array, the statement functions defined so
    far. All of it is per-subprogram, like the three layers this composes.
    """

    semantics: Semantics
    names: Names
    expressions: Expressions

    zero_step_trap: ClassVar[bool] = True
    """Whether a DO loop's run-time step goes through ``_f_do_step``, which
    ends the process the way the processor does on a zero step. A backend
    whose runtime carries no such helper (the njit one) says False and keeps
    the bare step."""

    externals: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Procedures with an audited shim in the externals module."""

    stub_procedures: frozenset[str] = frozenset()
    """Use-imported from a stubbed module (the frontend's list)."""

    stub_noops: frozenset[str] = frozenset()
    """The subset of ``stub_procedures`` that are subroutines reading their
    arguments only (the frontend's ``stub_noop_procedures``): a call is a
    ``pass``, its actuals noted as dropped reads, rather than a raise."""

    stub_loggers: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Those of ``stub_noops`` whose body writes a record to a unit (the
    frontend's ``stub_log_procedures``: ``{local: (module, name)}``). Under
    ``log_writes`` a call is made through the module's stand-in,
    ``_<module>.<name>(...)``: a host binds that name to the
    compiled subroutine, so the line lands in the program's log."""

    mpi_ranks: int = 0
    """``1``: the run is one MPI rank, and the MPI library's calls are
    answered as that rank's MPI answers them (``MPI_ONE_RANK``): its rank is
    0 of 1, a reduction or gather of one contribution is that contribution,
    a broadcast or barrier changes nothing, and a point-to-point message
    goes from the rank to itself -- a send to rank 0 completes the first
    posted receive of its tag, in posting order, as MPI's non-overtaking
    rule matches them; a peer other than 0 can only be ``MPI_PROC_NULL``,
    whose send and receive do nothing. ``0`` leaves the calls unported."""

    call_transforms: dict[str, Any] = field(default_factory=dict)
    """Callee -> a domain package's answer for it; see ``calls.CallSite``."""

    stubs: dict[str, str] = field(default_factory=dict)
    """Framework subroutine -> the statement that stands in for it.

    The statement-shaped half of the table whose function-shaped half lives on
    ``Expressions``: calls into a framework the translation does not carry.
    Supplied by the domain package that knows the framework.
    """

    poison_undefined: bool = False
    """NaN-fill a float array Fortran leaves undefined; see ``Subprograms``."""

    poison_integers: bool = False
    lane_nests: bool = True
    """Whether a DO nest that is a map and a sum is emitted over its lanes
    (``recast.transform.numpy.lanes``). Off where this emitter is the anchor
    of another lowering (JAX reads the loops), or its runtime has no lane
    helpers (``lane_nest_target``)."""

    lane_nest_target: ClassVar[bool] = True
    """Whether this backend's runtime carries the ``_f_lane*`` helpers; the
    njit one does not."""
    """The integer arm of the above, and off even when it is on."""

    buffer_out_arrays: bool = False
    """Apply the caller-buffer convention at call sites; see ``Subprograms``."""

    log_writes: bool = False
    """Whether a WRITE to a unit this body did not connect is emitted
    (``_f_log_write``) rather than dropped as a log. A standalone translation
    has no runtime to give the record to; a translation called from its own
    program does, and the record is part of the
    program's output there."""

    compiled_externals: bool = False
    """Whether a CALL without actual arguments of an external subroutine
    nothing in the tree defines is emitted as ``_f_external_call(name)``
    rather than deferred. Standalone the helper raises where the deferred
    site did; a host holding the program's compiled code (
    RRTMG's ``rrtmg_sw_ini`` over the k_g file's ``sw_kgbNN``) runs the
    compiled subroutine there."""

    vectorized_lines: frozenset[int] | None = None
    """The lines of this file's DO statements and array assignments that the
    reference compiler reported vectorized (gfortran's
    ``-fopt-info-vec-optimized``: the ``vectorized_loops`` config key), or
    ``None`` where no report was given. A real(4) intrinsic in such a loop is
    glibc's libmvec lane for the iterations of a full vector and libm's
    scalar routine for the epilogue (``_f4_fn(..., at=...)``)."""

    masks: list[str] = field(default_factory=list)
    """Enclosing WHERE masks. Fortran ANDs a nested WHERE into its outer one."""

    assigned_names: set[str] = field(default_factory=set)
    """Names this subprogram's body assigns to. Filled by ``scan``."""

    called_names: set[str] = field(default_factory=set)
    """Names this subprogram's body calls or subscripts. Filled by ``scan``."""

    index_read_after: set[int] = field(default_factory=set)
    """DO constructs (by node id) whose index a later statement reads.
    Filled by ``scan``. Fortran leaves a completed loop's index one step past
    the end; Python's ``for`` leaves the last value, so these loops get an
    ``else`` that sets the completion value."""

    exit_labels: dict[int, str] = field(default_factory=dict)
    """``id(do-construct)`` -> the label that means ``exit`` inside it."""

    formats: dict[str, str] = field(default_factory=dict)
    """The body's FORMAT statements, label -> format specification
    (``1 format(/,'tsolve::ERROR ...',i4)``). Filled by ``scan``: an I/O
    statement whose FMT is a label takes its text from here."""

    consumed_labels: set[str] = field(default_factory=set)
    """Labels a ``do`` or a region wrapper accounts for; their ``continue``
    statements emit as markers rather than as targets still owed a jump."""

    region_depth: int = 0
    """How many goto regions are open around the sequence being emitted."""

    dispatches: dict[str, dict[str, int]] = field(default_factory=dict)
    """Resume-index variable -> label -> index, for each flat dispatch planned
    (``flat_dispatch``); one variable per region depth."""

    nesting: int = 0
    """How many ``render`` calls are open: 1 at a subprogram's top level."""

    source_scope: Any = None
    """The frontend's ``Scope`` for this subprogram, built on first use: what
    an in-place deferral asks for the reads and writes of the statement it
    stands in for."""

    deferred_sites: list[str] = field(default_factory=list)
    """The reasons of the statements refused in place (``_deferred_in_place``)
    in the block just rendered, in source order. The subprogram renderer
    clears it per block and records a block that has any as a deferred
    site -- on the agent queue and in ``Candidate.deferred`` like a block
    the rules refused whole -- with the translated body kept."""

    wide_locals: dict[str, str] = field(default_factory=dict)
    """Locals declared past double precision (name -> dtype) that this body
    refuses where it names them rather than whole (``Subprograms`` decides
    which may be): a statement that references one is refused in place --
    its block at the top level -- and a construct whose own header does is
    refused as one statement. A statement that names none computes what the
    Fortran computes, whatever else the routine declares."""

    sequence_full: dict[str, str] = field(default_factory=dict)
    """Explicit-shape dummies the body sees as the leading elements of a
    longer actual (``Subprograms._sequence_view``): the dummy's name -> the
    name holding the whole actual, which is what goes back to the caller --
    it rebinds its own name to what the call returns."""

    active_labels: list[Any] = field(default_factory=list)
    dropped_reads: set[str] = field(default_factory=set)
    stub_noop_calls: set[str] = field(default_factory=set)
    """Subroutines of a stub module the block just rendered called and this
    translation answered with a no-op (``stub_noops``), for the block report."""
    not_ported: set[str] = field(default_factory=set)
    """Procedures of a stubbed module no stub answers, rendered as a raise in
    the block just rendered: a path the run does not take, kept so the
    branch around it survives -- and named, so the block report says the
    translation is not complete there rather than counting it mechanical
    and silent (ledger #32 row 7)."""

    @property
    def dispatch(self) -> dict[str, str]:
        """Type-bound calls on ``class(...)`` objects resolved to the declared
        type's implementation, ``obj%method -> module.procedure``; one table
        with the expression layer's, since either may resolve one."""
        return self.expressions.dispatch

    """Names read only in the arguments of a call a framework stub replaced
    in the block being rendered (``endrun(msg=trim(errCode)//...)`` is a
    bare ``raise``). The subprogram renderer takes them per block for the
    read/write protocol, which otherwise counts the source's reads of them
    against a target that never makes them."""
    """The loop-exit label (or ``None``) of each enclosing ``do``, innermost
    last, with ``("region", label)`` entries for open forward-goto regions.

    Every ``do`` pushes something: a ``goto`` deeper than the labeled do's own
    body would break the wrong loop, and the ``None`` on top blocks it.
    """

    construct_stack: list[tuple[str, str | None]] = field(default_factory=list)
    """``("do" | "block", construct-name-or-None)`` for each enclosing
    construct, outermost first.

    What an ``EXIT``/``CYCLE`` naming a construct has to consult. Kept apart
    from ``active_labels``, which answers a different question -- where a goto
    may land -- and whose entries are labels rather than construct names.
    """

    # -- entry points ---------------------------------------------------------

    def _subscripted(self, name: str) -> bool:
        """Whether ``name(...)`` is an array reference, not a call."""
        try:
            return bool(self.semantics.is_array(name))
        except Exception:  # an unknown name is not taken for an array
            return False

    def scan(self, subprogram: Any) -> None:
        """One pass over the body for the facts a later statement needs.

        Pairs every do-construct with an immediately-following labeled
        CONTINUE anywhere in the nesting tree -- inside such a loop, ``goto``
        to that label is exactly ``exit`` -- and records which names the body
        assigns and which it calls, which is what tells an F77 intrinsic
        declaration apart from a real local.
        """
        self.exit_labels = {}
        self.consumed_labels = set()
        self.formats = {
            str(int(str(f.item.label))): str(f.items[1]).strip()
            for f in walk(subprogram, f03.Format_Stmt)
            if getattr(f, "item", None) is not None and f.item.label is not None
        }
        self.index_read_after = _loops_whose_index_is_read_after(subprogram)
        if self.vectorized_lines is not None:
            # a vectorization report comes from an optimizing build, where
            # GCC's sincos pass runs (``sincos_pairs``)
            sub = self.semantics.subprogram
            dummies = {str(a.get("name", "")).lower() for a in sub.get("args") or ()}
            registers = {
                str(entry.get("name", "")).lower()
                for entry in sub.get("locals") or ()
                if not entry.get("dims")
                and not entry.get("array_spec")
                and not entry.get("saved")
                and entry.get("init_expr") is None
                and not entry.get("pointer")
            } - dummies
            self.expressions.sincos_operands = sincos_pairs(
                subprogram, registers.__contains__, self._subscripted
            )
        self.assigned_names = {
            str(a.children[0]).lower()
            for a in walk(subprogram, f03.Assignment_Stmt)
            if isinstance(a.children[0], f03.Name)
        }
        self.called_names = {
            str(c.children[0]).lower()
            for c in walk(
                subprogram,
                (
                    f03.Part_Ref,
                    f03.Function_Reference,
                    f03.Intrinsic_Function_Reference,
                    f03.Structure_Constructor,
                ),
            )
        }

        jumpers = (f03.Goto_Stmt, f03.Computed_Goto_Stmt, f03.Arithmetic_If_Stmt)

        def only_the_body_exits(do_node: Any, label: str) -> bool:
            """Whether every jump to ``label`` sits in this do's own body.

            A jump from outside the do makes the label a region label, not a
            loop exit; so does one from a loop nested inside it, since a
            ``break`` there would leave the wrong loop and the region's
            exception leaves them all.
            """
            inside = {id(j) for j in walk(do_node, jumpers)}
            nested = {
                id(j)
                for inner in walk(do_node, self.LOOP_CONSTRUCTS)
                if inner is not do_node
                for j in walk(inner, jumpers)
            }
            to_label = [j for j in walk(subprogram, jumpers) if label in goto_targets(j)]
            return bool(to_label) and all(id(j) in inside and id(j) not in nested for j in to_label)

        def descend(children: Any) -> None:
            # fparser hangs the *class* ``Int_Literal_Constant`` under a
            # ``Data_Edit_Desc`` (``i4.4`` in a FORMAT statement); it is not
            # a node, and iterating its ``children`` property raised
            # ``TypeError: 'property' object is not iterable`` -- which took
            # COSP's icarus down whole rather than deferring the one WRITE.
            nodes = [
                child for child in children if child is not None and not isinstance(child, type)
            ]
            for at, child in enumerate(nodes):
                if isinstance(child, self.LOOP_CONSTRUCTS) and at + 1 < len(nodes):
                    # The statement after the loop, whatever it is: a
                    # labelled ``40 result = 0.0`` is ``40 continue`` and the
                    # assignment, and a goto to it from the body is ``exit``.
                    label = self.label(nodes[at + 1])
                    if label and only_the_body_exits(child, label):
                        self.exit_labels[id(child)] = label
                        self.consumed_labels.add(label)
                if hasattr(child, "children") and not isinstance(
                    child, (f03.Name, f03.Int_Literal_Constant, f03.Real_Literal_Constant)
                ):
                    descend(child.children)

        descend(getattr(subprogram, "children", []))
        self._pointer_target_bounds(subprogram)

    def _pointer_target_bounds(self, subprogram: Any) -> None:
        """A local pointer subscripts like the arrays it is associated with.

        ``p => t`` without a bounds spec gives ``p`` the lower bounds of
        ``t`` when ``t`` is a whole array and one on every axis when it is a
        section (F2018 10.2.2.3): MFC's ``s_cb => x_cb`` over a grid
        allocated from ``-1 - buff_size``. The pointer's own ``(:)`` says
        nothing, so every association in the body is read first. Targets
        that agree give the pointer their lower bounds for the whole body;
        targets that disagree -- or one whose bounds are not known beside
        one known not to start at one -- leave the pointer refused where it
        is subscripted. Targets all known to start at one, or none known,
        leave the one-based reading as it was.
        """
        local = {
            str(entry.get("name", "")).lower()
            for entry in self.semantics.subprogram.get("locals") or ()
        }
        found: dict[str, list[Any]] = {}
        for statement in walk(subprogram, f03.Pointer_Assignment_Stmt):
            target, bounds, value = statement.children
            if bounds is not None or not isinstance(target, f03.Name):
                continue
            name = str(target).lower()
            own = (self.semantics.declaration(name) or {}).get("dims") or []
            if name not in local or not own or own == CONFLICTING_BOUNDS:
                continue
            if (
                isinstance(value, (f03.Intrinsic_Function_Reference, f03.Part_Ref))
                and str(value.children[0]).upper() == "NULL"
            ):
                continue
            found.setdefault(name, []).append((str(value), self._target_lowers(value, len(own))))
        for name, targets in found.items():
            known = [lowers for _, lowers in targets if lowers is not None]
            if not any(set(lowers) - {"1"} for lowers in known):
                continue
            if len(known) == len(targets) and all(lowers == known[0] for lowers in known):
                own = (self.semantics.declaration(name) or {}).get("dims") or []
                self.expressions.allocated_bounds[name] = [
                    {**dict(d), "lb": low} for d, low in zip(own, known[0], strict=True)
                ]
                continue
            spelled = "; ".join(
                f"{text}: {', '.join(lowers) if lowers else 'not known'}"
                for text, lowers in targets
            )
            self.expressions.pointer_conflicts[name] = (
                f"associated with targets whose lower bounds differ ({spelled})"
            )

    def _target_lowers(self, value: Any, rank: int) -> list[str] | None:
        """The lower bounds ``p => value`` gives ``p``, or None if not known.

        A whole array's are its declared or allocated ones (a conflicting
        record is ``?``, which agrees with nothing); a section's are one.
        """
        if isinstance(value, f03.Name):
            key = str(value).lower()
            dims = self.expressions.allocated_bounds.get(
                key, (self.semantics.declaration(key) or {}).get("dims")
            )
            if dims == CONFLICTING_BOUNDS:
                return ["?"] * rank
            if not dims or len(dims) != rank:
                return None
            return [str(d.get("lb", "1")) for d in dims]
        if isinstance(value, f03.Part_Ref) and walk(value, f03.Subscript_Triplet):
            return ["1"] * rank
        if isinstance(value, f03.Data_Ref):
            dims = self.expressions.selector_dims(value)
            if not dims or len(dims) != rank:
                return None
            lowers = [str(d.get("lb", "1")) for d in dims]
            return None if any(low.startswith(RUN_ORIGIN) for low in lowers) else lowers
        return None

    def render(self, node: Any, indent: int) -> list[str]:
        """One statement, as Python source lines.

        ``nesting`` counts how deep this call sits: 1 for a subprogram's own
        top-level statement, more for one inside a construct -- which is
        what an I/O statement's refusal consults to decide between deferring
        its block and refusing in place.
        """
        self.nesting += 1
        if self.vectorized_lines is not None and not isinstance(
            node, (f03.Block_Nonlabel_Do_Construct, f03.Block_Label_Do_Construct)
        ):
            # an array assignment the compiler vectorized computes its real(4)
            # intrinsics in libmvec's lanes; any other one, element by element.
            # gfortran reports a statement continued over several lines at a
            # later line than its first (COSP2's dsd: ``fc = (((D*1E-6)**(vu-1)
            # *exp(-1*D/D0)) / &`` at the continuation's line), so any line of
            # the statement counts; a construct's own expressions (a WHERE
            # mask) are its header statement's.
            content = getattr(node, "content", None)
            header = content[0] if content else node
            start, end = node_span(header)
            self.expressions.vector_statement = start is not None and any(
                line in self.vectorized_lines for line in range(start, (end or start) + 1)
            )
        try:
            return self._render(node, indent)
        finally:
            self.nesting -= 1

    def _render(self, node: Any, indent: int) -> list[str]:
        pad = "    " * indent
        if self.wide_locals:
            named = self._wide_locals_named(node)
            if named:
                spelled = ", ".join(f"{name} ({self.wide_locals[name]})" for name in named)
                reason = (
                    f"extended-precision local {spelled}: "
                    "this translation has no arithmetic wider than double precision"
                )
                return self._deferred_in_place(node, reason, pad)
        if isinstance(node, IO_STATEMENTS):
            return self._io_statement(node, indent)
        if isinstance(node, f03.Assignment_Stmt):
            return self._assignment(node, indent)
        if isinstance(node, f03.If_Stmt):
            # `if (c) action`: the action may be one that needs several lines
            # of its own -- a masked assignment, a stubbed call -- and they
            # all belong under the branch.
            condition, action = node.children
            hoisted, test = self._hoisted_condition(condition, indent)
            inner = self.render(action, 0)
            return [
                *hoisted,
                f"{pad}if {test}:",
                *(f"{pad}    {line}" for line in inner),
            ]
        if isinstance(node, f03.If_Construct):
            return self._if_construct(node, indent)
        if isinstance(node, f03.Case_Construct):
            return self._case_construct(node, indent)
        if isinstance(node, f03.Return_Stmt):
            return [f"{pad}return {self.returned_value()}"]
        if isinstance(node, (f03.Cycle_Stmt, f03.Exit_Stmt)):
            return self.exit_stmt(node, pad)
        if isinstance(node, f03.Goto_Stmt):
            return self._goto(node, pad)
        if isinstance(node, f03.Computed_Goto_Stmt):
            return self._computed_goto(node, pad)
        if isinstance(node, f03.Arithmetic_If_Stmt):
            return self._arithmetic_if(node, pad)
        if isinstance(node, f03.Continue_Stmt):
            label = self.label(node)
            if label in self.consumed_labels:
                return [f"{pad}pass  # {label} continue (break target)"]
            return [f"{pad}pass  # continue"]
        if isinstance(node, f03.Call_Stmt):
            return self._call(node, indent)
        if isinstance(
            node,
            (
                f03.Block_Nonlabel_Do_Construct,
                f03.Block_Label_Do_Construct,
                f03.Action_Term_Do_Construct,
            ),
        ):
            # The third is a labelled DO whose terminator is an action
            # statement rather than a CONTINUE -- F77 wrote them that way.
            return self._do_construct(node, indent)
        if isinstance(node, f03.Where_Stmt):
            return self._where_statement(node, indent)
        if isinstance(node, f03.Where_Construct):
            return self._where_construct(node, indent)
        if isinstance(node, f03.Allocate_Stmt):
            return self._allocate(node, indent)
        if isinstance(node, f03.Deallocate_Stmt):
            return self._deallocate(node, pad)
        if isinstance(node, f03.Pointer_Assignment_Stmt):
            return self._pointer_assignment(node, pad)
        if isinstance(node, f03.Nullify_Stmt):
            return self._nullify(node, pad)
        if isinstance(node, f03.Write_Stmt):
            return self._write(node, indent)
        if isinstance(node, f03.Format_Stmt):
            return [f"{pad}pass  # FORMAT statement (declarative)"]
        if isinstance(node, f03.Print_Stmt):
            return self._print(node, pad)
        if isinstance(node, (f03.Stop_Stmt, f08.Error_Stop_Stmt)):
            # ERROR STOP differs from STOP only in the exit status a compiler
            # is asked to produce; both end the program with the same message,
            # and nothing downstream of a SystemExit compares anything.
            message = ""
            if node.children and node.children[1]:
                message = str(node.children[1]).strip()
            keyword = "ERROR STOP" if isinstance(node, f08.Error_Stop_Stmt) else "STOP"
            return [f"{pad}raise SystemExit({message!r})  # {keyword}"]
        if isinstance(node, f03.Entry_Stmt):
            # A second entry point into a subprogram: F77's, deleted in F2018,
            # and the callers this translates reach the primary entry. The
            # statement itself does nothing where it stands.
            return [f"{pad}pass  # ENTRY (legacy)"]
        if isinstance(node, f03.Read_Stmt):
            return self._read(node, pad)
        if isinstance(node, f03.Open_Stmt):
            return self._open(node, pad)
        if isinstance(node, f03.Close_Stmt):
            return self._close(node, pad)
        if isinstance(
            node,
            (f03.Rewind_Stmt, f03.Backspace_Stmt, f03.Endfile_Stmt, f03.Flush_Stmt),
        ):
            return self._position(node, pad)
        if isinstance(node, f03.Inquire_Stmt):
            return self._inquire(node, pad)
        if isinstance(node, (f03.Forall_Construct, f03.Forall_Stmt)):
            return self._forall(node, indent)
        if isinstance(node, f03.Data_Stmt):
            # A DATA among the executable statements: F77 allowed it there,
            # and fparser leaves it where it found it.
            return self.data_statement(node, indent)
        if isinstance(node, f03.Associate_Construct):
            return self._associate(node, indent)
        if isinstance(node, f08.Block_Construct):
            return self._block(node, indent)
        kind = type(node).__name__
        if kind.startswith("Cpp_"):
            # A preprocessor directive that survived into the tree: it said
            # something to the compiler, nothing to the program.
            return [f"{pad}pass  # {kind} (preprocessor directive)"]
        raise NoRule(f"no statement rule for {kind}")

    MAX_REGION_DEPTH = 20
    """How deep goto regions may nest before they stop being formed.

    A subprogram whose labels interleave can nest a region per label, and the
    pipeline hit a case where widening them did not terminate. Past this the
    statements are emitted flat: any goto among them then refuses, which is a
    visible refusal rather than a translation that took minutes to produce.
    """

    def region_events(self, nodes: list[Any]) -> RegionEvents:
        """The goto regions of a statement sequence, as open/close events.

        See ``plan_regions``. The labels a ``do`` consumed as its exit are not
        region labels; the labels this plan takes are added to
        ``consumed_labels`` so a nested sequence does not plan them again.
        """
        labelled = {}
        targets = {}
        for at, node in enumerate(nodes):
            found = self.label(node)
            if found and found not in self.consumed_labels:
                labelled[at] = found
            reached = goto_targets(node)
            if reached:
                targets[at] = reached
        budget = self.MAX_REGION_DEPTH - self.region_depth
        taken = set(self.consumed_labels)
        events = plan_regions(labelled, targets, taken, len(nodes), budget)
        if budget < 0 or covers(events, labelled, targets, len(nodes)):
            self.consumed_labels |= taken
            return events
        # The regions leave a jump uncovered, or were cut at the budget: the
        # sequence is one flat dispatch instead, its labels taken by it.
        events = flat_dispatch(labelled, targets, len(nodes), f"_pc{self.region_depth}")
        self.consumed_labels |= set(events.stops)
        self.dispatches[f"_pc{self.region_depth}"] = events.stops
        return events

    def open_region(self, event: tuple[str, str], indent: int) -> list[str]:
        """The lines that open a region, and the label pushed for its body."""
        pad = "    " * indent
        kind, label = event
        if kind == "dispatch":
            # The marker first: a ``break``/``continue`` for a loop outside
            # would leave the dispatch's own ``while`` (``jump``,
            # ``exit_stmt``). Then every stop, reachable like a region label.
            stops = self.dispatches[label]
            self.active_labels.append(("dispatch", label))
            self.active_labels.extend(("region", stop) for stop in stops)
            self.region_depth += 1
            return [
                f"{pad}{label} = 0  # goto dispatch (labels {', '.join(stops)})",
                f"{pad}while True:",
                f"{pad}    try:",
                f"{pad}        if {label} <= 0:",
            ]
        self.active_labels.append(("region", label))
        self.region_depth += 1
        if kind == "loop":
            return [f"{pad}while True:  # backward-goto region (label {label})", f"{pad}    try:"]
        return [f"{pad}try:  # forward-goto region (label {label})"]

    def close_region(self, event: tuple[str, str], indent: int) -> list[str]:
        """The lines that close a region opened at ``indent``."""
        pad = "    " * indent
        kind, label = event
        if kind == "dispatch":
            stops = self.dispatches[label]
            del self.active_labels[-len(stops) - 1 :]
            self.region_depth -= 1
            table = ", ".join(f"'{stop}': {at}" for stop, at in stops.items())
            return [
                f"{pad}        break  # end of the dispatched sequence",
                f"{pad}    except _FGoto as _g:",
                f"{pad}        {label} = {{{table}}}.get(_g.args[0], -1)",
                f"{pad}        if {label} < 0:",
                f"{pad}            raise",
            ]
        self.active_labels.pop()
        self.region_depth -= 1
        if kind == "loop":
            return [
                f"{pad}        break  # natural exit",
                f"{pad}    except _FGoto as _g:",
                f"{pad}        if _g.args[0] != '{label}':",
                f"{pad}            raise",
                f"{pad}        pass  # {label} (loop restart)",
            ]
        return [
            f"{pad}except _FGoto as _g:",
            f"{pad}    if _g.args[0] != '{label}':",
            f"{pad}        raise",
            f"{pad}    pass  # {label} (region exit)",
        ]

    def step_region(self, event: tuple[str, str], indent: int, var: str) -> list[str]:
        """The guard of a dispatch stop, level with the one before it.

        ``var`` is the sequence's own dispatch, the innermost region it has
        open -- not whatever dispatch marker is innermost on
        ``active_labels``, which a nested render that refused may have left.
        """
        label = event[1]
        pad = "    " * (indent - 1)
        return [f"{pad}if {var} <= {self.dispatches[var][label]}:  # {label}"]

    @staticmethod
    def region_indent(event: tuple[str, str]) -> int:
        """How many levels a region's body sits below its opening."""
        return {"loop": 2, "dispatch": 3}.get(event[0], 1)

    def sequence(self, nodes: list[Any], indent: int) -> list[str]:
        """A statement sequence, structuring its goto regions.

        ``goto L`` jumping to a later ``L`` statement of the same sequence
        becomes a labelled exception raised out of any nesting depth and
        caught just before that statement; a ``goto L`` back to an earlier
        ``L`` statement restarts a ``while True`` that spans the label and
        the last such goto. Regions nest, and the outermost forward one
        belongs to the *last* matching label. The labelled statement itself
        is a statement like any other -- ``40 result = 0.0`` runs after the
        region it closes, ``5 if (values) t = a(init)`` opens the loop it
        heads -- so only a ``CONTINUE`` renders as a bare marker.
        """
        events = self.region_events(nodes)
        lines: list[str] = []
        open_regions: list[tuple[tuple[str, str], int]] = []
        depth = indent
        for at, node in enumerate(nodes):
            for event in events.before.get(at, ()):
                if event[0] == "close":
                    opened, outer = open_regions.pop()
                    lines.extend(self.close_region(opened, outer))
                    depth = outer
                elif event[0] == "step":
                    lines.extend(self.step_region(event, depth, open_regions[-1][0][1]))
                else:
                    lines.extend(self.open_region(event, depth))
                    open_regions.append((event, depth))
                    depth += self.region_indent(event)
            rendered = self.render(node, depth)
            lines.extend(rendered or [f"{'    ' * depth}pass"])
            for _ in events.after.get(at, ()):
                opened, outer = open_regions.pop()
                lines.extend(self.close_region(opened, outer))
                depth = outer
        return lines

    # -- assignment -----------------------------------------------------------

    def _assignment(self, node: Any, indent: int) -> list[str]:
        pad = "    " * indent
        target, _, value = node.children
        if (
            isinstance(target, f03.Name)
            and isinstance(value, (f03.Part_Ref, f03.Structure_Constructor))
            and str(value.children[0]).lower() in self.expressions.handle_producers
        ):
            # The right-hand side is a lookup that answers with a handle, so
            # the name it lands in holds one too.
            self.expressions.handles.add(self.names.symbol(str(target)))
        if isinstance(target, f03.Name) and self.semantics.derived_type_of(str(target)):
            # Assigning a whole derived type is a DEEP COPY in Fortran.
            return [
                f"{pad}{self.names.symbol(str(target))} = "
                f"_copy_derived({self.expressions.render(value)})"
            ]
        if isinstance(target, f03.Part_Ref):
            root = str(target.children[0]).lower()
            declaration = self.semantics.declaration(root)
            arguments = target.children[1].children if target.children[1] is not None else []
            if (
                declaration is not None
                and not declaration.get("dims")
                and arguments
                and all(isinstance(a, f03.Name) for a in arguments)
            ):
                # An old-style STATEMENT FUNCTION: a scalar declaration with
                # dummy arguments becomes a nested def, whose closure mirrors
                # host association.
                formals = ", ".join(pysafe(str(a).lower()) for a in arguments)
                self._define_statement_function(root)
                return [
                    f"{pad}def {pysafe(root)}({formals}):  # statement function",
                    f"{pad}    return {self.expressions.render(value)}",
                ]
        substring = self._substring_target(target)
        if substring is not None:
            # ``e(k:k) = v`` into a character scalar: a Python str is
            # immutable, so the name is rebound to the string with those
            # characters replaced (``_f_substr_set``); the rest is kept.
            name, low, high = substring
            return [
                f"{pad}{name} = _f_substr_set({name}, {low}, {high}, "
                f"{self.expressions.render(value)})"
            ]
        if self._function_with_outputs(value) is not None:
            # ``alpha = linmin(mode, ..., ldat%a, ...)``: the callee hands its
            # OUT/INOUT dummies back beside its result, so the statement is
            # a call whose first output is the target (``_call``).
            return self._call(value, indent, result=target)
        inners = self._function_output_operands(value)
        if inners:
            return self._hoist_function_outputs(node, inners, indent)
        rendered = self._assigned_value(target, value)
        if isinstance(target, f03.Data_Ref):
            parted = self.expressions.section_component(target)
            if parted is not None:
                # the component of each record of the section, defined in
                # array element order (a scalar to every record)
                records, path = parted
                return [f"{pad}_f_set_record_parts({records}, {path!r}, {rendered})"]
        return [f"{pad}{self.target(target)} = {rendered}"]

    def _assigned_value(self, target: Any, value: Any) -> str:
        """The right-hand side of ``target = value``, converted the way
        Fortran converts on assignment."""
        rendered = self.expressions.render(value)
        if (
            self.semantics.is_scalar_integer_target(target)
            and not self.semantics.is_integer(value)
            and not self._rhs_is_opaque(value)
        ):
            # Fortran converts on assignment: a REAL expression stored into an
            # INTEGER scalar truncates toward zero, the mapping INT already
            # has. Without this the Python name silently holds a float, and
            # every later use of it as an index or a count either drifts or
            # raises "cannot be interpreted as an integer" somewhere else.
            try:
                rank = self.semantics.rank(value)
            except Unanalyzable:
                rank = 0
            if rank == 0 and not self.semantics.is_logical_or_character(value):
                # Into the target's kind: an ``integer(8)`` holds what the
                # default-kind conversion would saturate at the int32 edge.
                wide = self.semantics.declared_dtype(target) == "int64"
                rendered = f"_f_int({rendered}, 8)" if wide else f"_f_int({rendered})"
        stored = self.semantics.declared_dtype(target)
        if stored in ("float32", "float64") and self.expressions.complex_kind(value) == "complex64":
            # a complex(4) value stored in a real is its real part (MieInt's
            # ``Dqxt = Tnp1*(A + B) + Dqxt``)
            rendered = f"np.real({rendered})"
        if stored == "float128" and not isinstance(target, (f03.Part_Ref, f03.Data_Ref)):
            # a real(16) scalar holds binary128 whatever the right-hand side's
            # kind: converted exactly, so the arithmetic it enters later is
            # the Fortran's (an array element converts on the store itself)
            rendered = f"_fq({rendered})"
        elif stored in ("float32", "float64") and self.expressions.binary128_valued(value):
            # a binary128 value stored into a narrower real: rounded once, as
            # gfortran rounds it
            rendered = f"_fq_real({rendered}, np.{stored})"
        elif stored == "float32" and not isinstance(target, (f03.Part_Ref, f03.Data_Ref)):
            # a real(4) scalar (a local, a dummy, the result, module state)
            # holds a binary32 whatever the right-hand side computed: rounded
            # once at the store, as gfortran stores it (an element of a
            # float32 array rounds on the store itself)
            rendered = f"_f4({rendered})"
        elif stored == "float32" and isinstance(target, f03.Data_Ref):
            # a real(4) component: the record holds what it is handed
            rendered = f"_f4({rendered})"
        elif (
            stored == "float64"
            and not isinstance(target, f03.Part_Ref)
            and self.expressions.float_kind(value) == "float32"
        ):
            # a real(4) value stored into a real(8) scalar is widened, exactly
            # (WW3's w3dist_r4: ``XT8 = XT``); held as the float32 it was, the
            # double arithmetic it then enters would be computed in single
            rendered = f"np.float64({rendered})"
        return self.fitted(target, rendered, value)

    def fitted(self, target: Any, rendered: str, value: Any = None) -> str:
        """A value stored into a fixed-length CHARACTER, padded or cut to it.

        A ``character(len=10)`` variable always holds ten characters: Fortran
        pads a shorter value with blanks and truncates a longer one on
        assignment (F2018 10.2.1.3). The Python string kept whatever it was
        given, so ``s = 'ab'`` then ``len(s)`` answered 2 where gfortran
        answers 10, and ``t = 'abcdef'`` into a ``len=3`` kept all six
        (FNP-D0021). Which stores are fitted, and to what, is
        ``fitted_length``'s: the read/write sets count what the length reads.

        An array value is fitted element by element -- ``a = b`` and
        ``a = ['ab', 'cd']`` into a ``len=4`` ``a`` stored the two-character
        strings as they were -- through ``np.frompyfunc``, which keeps the
        value's shape and evaluates it once.
        """
        length = self._spelled_length(fitted_length(target, value, self.semantics), target)
        if length is None:
            return rendered
        try:
            elementwise = value is not None and self.semantics.rank(value) > 0
        except Unanalyzable:
            elementwise = False
        if elementwise:
            return f"np.frompyfunc(lambda _fe: _fe.ljust({length})[:{length}], 1, 1)({rendered})"
        return f"({rendered}).ljust({length})[:{length}]"

    def _returned_length(self, formal: dict[str, Any], actual: Any) -> str | None:
        """``returned_length``, spelled: the length of the caller's CHARACTER
        ``actual`` that what an ``intent(out)`` ``len=*`` dummy hands back is
        fitted to, or ``None``.

        ``s = 'hello'`` in the callee is stored and returned as five
        characters, and the caller's ``character(len=8) :: s`` bound to it
        had ``len(s)`` 5 and ``s // '|'`` ``hello|`` where gfortran has 8
        and ``hello   |`` (FNP-D0021).
        """
        return self._spelled_length(returned_length(formal, actual, self.semantics), actual)

    def character_length(self, name: str) -> str | None:
        """The declared length of a CHARACTER variable, as Python, or ``None``.

        ``declared_length``, spelled: digits as they are, a named constant
        as this subprogram names it, an assumed length ``len=*`` as the
        length of the value the dummy was passed.
        """
        return self._spelled_length(declared_length(name, self.semantics), name)

    def _spelled_length(self, length: str | None, variable: Any) -> str | None:
        if length is None:
            return None
        if length.isdigit():
            return length
        if length == "*":
            return f"len({self.names.symbol(str(_base_name(variable) or variable))})"
        spelled = re.sub(r"[A-Za-z_]\w*", lambda m: self.names.symbol(m.group(0)), length)
        try:
            ast.parse(spelled, mode="eval")
        except SyntaxError:
            return None
        return spelled

    def _substring_target(self, target: Any) -> tuple[str, str, str] | None:
        """``(name, lo, hi)`` of a substring ``c(lo:hi)`` of a character
        scalar on the left of ``=``, the bounds rendered (``1`` and ``None``
        where they are left out); ``None`` for any other target."""
        if not isinstance(target, f03.Part_Ref):
            return None
        name = str(target.children[0]).lower()
        declaration = self.semantics.declaration(name)
        own = self.semantics.subprogram
        if declaration is None and own.get("kind") == "function" and own.get("result") == name:
            # A scalar result is on the function's record, not declared.
            declaration = {"dtype": own.get("result_dtype"), "dims": own.get("result_dims")}
        if declaration is None or declaration.get("dtype") != "str" or declaration.get("dims"):
            return None
        subscripts = target.children[1]
        if isinstance(subscripts, f03.Section_Subscript_List):
            if len(subscripts.children) != 1:
                return None
            subscripts = subscripts.children[0]
        if not isinstance(subscripts, f03.Subscript_Triplet) or subscripts.children[2] is not None:
            return None
        low, high = subscripts.children[0], subscripts.children[1]
        return (
            self.names.symbol(str(target.children[0]).lower()),
            "1" if low is None else self.expressions.render(low),
            "None" if high is None else self.expressions.render(high),
        )

    def _function_with_outputs(self, node: Any) -> dict[str, Any] | None:
        """The record of a function with source whose OUT/INOUT dummies the
        reference ``node`` has to carry back, or ``None`` for any other
        right-hand side (``function_outputs``)."""
        reference = self._binding_reference(node)
        if reference is not None:
            # ``x = obj%f(...)``: the binding's procedure, if it hands back
            # its passed object or another dummy.
            obj, method, items = reference
            try:
                bound = self.semantics.bound_call(obj, method, items)
            except Unanalyzable:
                return None
            record = bound.record
            if record is None or not function_outputs(record):
                return None
            if not supplies_outputs(record, supplied_dummies(record, items, bound.pass_index)):
                return None  # the result alone: an expression (``[0]``)
            return record
        if not isinstance(node, (f03.Part_Ref, f03.Function_Reference, f03.Structure_Constructor)):
            # fparser reads ``f(a, k=b)`` (a keyword actual) and ``f('c', x)``
            # as a structure constructor, the keyword one a Component_Spec:
            # the reference is what the name resolves to, a function here,
            # whichever way the parser guessed.
            return None
        name = str(node.children[0]).lower()
        if (
            self.semantics.is_array(name)
            or name in self.expressions.function_transforms
            or name in self.expressions.stubs
            or name in self.expressions.statement_functions
        ):
            return None
        items = list(node.children[1].children) if node.children[1] is not None else []
        if name in self.semantics.generics or (
            name not in self.semantics.procedures and name in self.semantics.companion_generics
        ):
            # Through a generic interface: the specific the actuals select,
            # as the CALL and the expression layer pick it.
            try:
                name = self.semantics.dispatch(name, items)
            except Unanalyzable:
                return None
        record = self.semantics.procedures.get(name)
        if record is None and name in self.expressions.remotes:
            record = self.semantics.procedures.get(self.expressions.remotes[name].name)
        if record is None or not function_outputs(record):
            return None
        if not supplies_outputs(record, supplied_dummies(record, items)):
            return None  # the result alone: an expression (``[0]``)
        return record

    def _binding_reference(self, node: Any) -> tuple[Any, str, list[Any]] | None:
        """``(object, binding, actuals)`` of a reference through a binding:
        ``call obj%m(...)`` and ``obj%f()`` (a Procedure_Designator), or
        ``obj%f(a, b)`` with a subscript-shaped list, which fparser reads as
        a Data_Ref whose last part names a binding, not a component, of the
        prefix's type -- ``this%prop%is_instantiated(errcode, errmsg)``."""
        children: Any = getattr(node, "children", None) or ()
        if children and isinstance(children[0], f03.Procedure_Designator):
            designator = children[0]
            items = list(children[1].children) if children[1] is not None else []
            return designator.children[0], str(designator.children[2]).lower(), items
        if not isinstance(node, f03.Data_Ref) or not isinstance(children[-1], f03.Part_Ref):
            return None
        prefix = list(children[:-1])
        if not all(isinstance(part, f03.Name) for part in prefix):
            return None
        method = str(children[-1].children[0]).lower()
        prefix_type = self.semantics.chain_type(prefix)
        if (
            prefix_type is None
            or self.semantics.component_of(prefix_type, method) is not None
            or self.semantics.binding_of(prefix_type, method) is None
        ):
            return None
        items = self._items(children[-1].children[1]) if children[-1].children[1] else []
        if len(prefix) == 1:
            return prefix[0], method, items
        text = ".".join(
            [self.names.symbol(str(prefix[0])), *(pysafe(str(p).lower()) for p in prefix[1:])]
        )
        return Designator(text, prefix_type), method, items

    LOGICAL_OPERANDS = (f03.Level_5_Expr, f03.Equiv_Operand, f03.Or_Operand, f03.And_Operand)
    """``.eqv.``, ``.or.``, ``.and.``, ``.not.``: an operand a processor need
    not evaluate once the others decide the value."""

    def _function_output_operands(self, value: Any) -> list[Any]:
        """The function references inside ``value`` that hand OUT/INOUT
        dummies back beside their results, in source order, or ``[]``.

        ``n = int(1 + start*rann(kk))`` (purr's ``ladr2``): Fortran forbids a
        function reference to affect or be affected by any other entity of
        its statement (F2018 10.1.4), so evaluating it first, into a
        temporary the expression then reads, is the same statement. With
        two or more (CARMA's ``ajt = d1(ir)*fpi(ir,wom,fx_vars) +
        d2(ir)*tau(ir,wom,fx_vars)``, both handing ``fx_vars`` back) the same
        rule makes their order immaterial in a conforming program: each is
        evaluated in source order, the order gfortran evaluates the
        operands. Not when one is under a logical operator, which the
        processor may leave unevaluated.
        """
        found: list[Any] = []

        def visit(node: Any, logical: bool) -> None:
            if node is not value and id(node) not in self.expressions.hoisted:
                if self._function_with_outputs(node) is not None:
                    found.append((node, logical))
                    return
            logical = logical or isinstance(node, self.LOGICAL_OPERANDS)
            for child in getattr(node, "children", ()) or ():
                if child is not None and not isinstance(child, (str, type)):
                    visit(child, logical)

        visit(value, False)
        if any(logical for _, logical in found):
            return []
        return [node for node, _ in found]

    def _hoist(self, inners: list[Any], indent: int) -> tuple[list[str], list[int]]:
        """Each reference of ``inners``, in order, evaluated into ``_fo<n>``
        with its dummies carried back; the keys it entered in
        ``expressions.hoisted``, for the caller to remove."""
        lines: list[str] = []
        keys: list[int] = []
        try:
            for inner in inners:
                temporary = f"_fo{len(self.expressions.hoisted)}"
                lines += self._call(inner, indent, result=temporary)
                self.expressions.hoisted[id(inner)] = temporary
                keys.append(id(inner))
        except BaseException:
            for key in keys:
                del self.expressions.hoisted[key]
            raise
        return lines, keys

    def _hoist_function_outputs(self, node: Any, inners: list[Any], indent: int) -> list[str]:
        """``_fo<n>`` = each reference of ``inners`` with its dummies carried
        back, then the assignment ``node`` reading them in their places."""
        lines, keys = self._hoist(inners, indent)
        try:
            return lines + self._assignment(node, indent)
        finally:
            for key in keys:
                del self.expressions.hoisted[key]

    def _hoisted_condition(self, condition: Any, indent: int) -> tuple[list[str], str]:
        """An IF's test with the function references in it that hand OUT
        dummies back evaluated first, into ``_fo<n>``: ``if
        (this%is_instantiated(errcode, errmsg)) then`` is the call, its
        dummies carried back, then ``if _fo0:``. The rule is the
        assignment's (``_function_output_operands``); the test itself may be
        the reference. An ELSE IF's test is not hoisted: it is evaluated
        only when the arms before it are not taken."""
        inners = (
            [condition]
            if self._function_with_outputs(condition) is not None
            else self._function_output_operands(condition)
        )
        if not inners:
            return [], self.expressions.render(condition)
        lines, keys = self._hoist(inners, indent)
        try:
            return lines, self.expressions.render(condition)
        finally:
            for key in keys:
                del self.expressions.hoisted[key]

    def _rhs_is_opaque(self, node: Any) -> bool:
        """Whether a stub, a domain transform or a foreign module decides the
        right-hand side's Python type, rather than Fortran typing.

        Those never take the integer conversion above. Wrapping one would be
        claiming Fortran typed it REAL, and nothing here typed it at all --
        the answer comes from a table this translation does not own.
        """
        while isinstance(node, f03.Parenthesis):
            node = node.children[1]
        if isinstance(node, f03.Name):
            name = str(node).lower()
            if name in self.names.use_parameters:
                # A use-imported constant the resolution typed REAL is a
                # REAL: CLUBB zeroes an INTEGER level with the tree's
                # ``zero`` and Fortran converts on assignment (#78). One it
                # typed INTEGER, or could not type, is left as it is.
                return self.names.use_parameter_types.get(name) != "real"
            return name in self.names.use_bindings
        if isinstance(
            node,
            (
                f03.Part_Ref,
                f03.Intrinsic_Function_Reference,
                f03.Function_Reference,
                f03.Structure_Constructor,
            ),
        ):
            name = str(node.children[0]).lower()
            if self.semantics.is_array(name):
                return False
            return (
                name in self.expressions.function_transforms
                or name in self.expressions.stubs
                or name in self.externals
                or name in self.names.use_bindings
                or name in self.semantics.companion_generics
                # The engine's member of the same category: a handle producer
                # is supplied by the domain package beside the stubs and the
                # transforms above, and what it returns is not a number at all.
                or name in self.expressions.handle_producers
            )
        return False

    def target(self, node: Any) -> str:
        """An assignment target, honouring Fortran's COPY semantics: a whole
        array (or whole array component) gets ``[...]`` so the assignment
        fills its storage rather than rebinding its name."""
        if isinstance(node, f03.Name):
            name = str(node).lower()
            if self.semantics.is_array(name) or self._aliases_an_array(name):
                return f"{self.names.symbol(name)}[...]"
            return self.names.symbol(name)
        if isinstance(node, f03.Part_Ref):
            # A subscripted name on the left is an array whatever this file
            # knows about it: nothing else can be assigned through. The
            # declaration is missing for a use-imported one, and refusing
            # there refused the assignment rather than the import.
            name = str(node.children[0]).lower()
            return self.expressions.subscript(name, node.children[1])
        if isinstance(node, f03.Data_Ref):
            rendered = self.expressions.written_ref(node)
            last = node.children[-1]
            if (
                isinstance(last, f03.Name)
                and len(node.children) == 2
                and isinstance(node.children[0], f03.Name)
            ):
                component = self.semantics.component(str(node.children[0]), str(last))
                if component and component.get("dims"):
                    return f"{rendered}[...]"
            elif isinstance(last, f03.Name):
                # A longer chain (``sym%cii%ioper = 1``): the last component's
                # record, followed link by link. A pointer or explicit-shape
                # array component is filled, as the one-link case above; an
                # allocatable one keeps the rebinding (Fortran reallocates it
                # to the right-hand side's shape).
                component = self.semantics._dataref_component(node)
                if component and component.get("dims") and not component.get("allocatable"):
                    return f"{rendered}[...]"
            return rendered
        raise NoRule(f"assignment target {type(node).__name__}")

    def _aliases_an_array(self, name: str) -> bool:
        """Whether ``name`` is an ASSOCIATE name whose selector is an array: a
        section (``k0 => co2calc_coeffs%k0(:)``), an array component or an
        array. Assigning to it whole defines the selector's elements (an
        associate name is never allocatable, so nothing reallocates), and
        the alias is bound to a view of them: ``k0 = exp(arg)`` was emitted
        ``k0 = _f_vexp(arg)``, rebinding the name, and MARBL's
        comp_co2calc_coeffs returned every coefficient unwritten."""
        return self._is_array_designator(self.semantics.aliases.get(name))

    def _is_array_designator(self, selector: Any) -> bool:
        """Whether an ASSOCIATE selector is an array variable or a section."""
        if selector is None:
            return False
        if isinstance(selector, f03.Name):
            return self.semantics.is_array(str(selector).lower())
        last = selector.children[-1] if isinstance(selector, f03.Data_Ref) else selector
        if isinstance(last, f03.Part_Ref):
            return bool(walk(last.children[1], f03.Subscript_Triplet))
        if isinstance(selector, f03.Data_Ref) and isinstance(last, f03.Name):
            if len(selector.children) == 2 and isinstance(selector.children[0], f03.Name):
                component = self.semantics.component(str(selector.children[0]), str(last))
            else:
                component = self.semantics._dataref_component(selector)
            return bool(component and component.get("dims"))
        return False

    def _define_statement_function(self, name: str) -> None:
        """From here on, ``name(...)`` is a local function, not an array."""
        self.semantics.statement_functions |= {name}
        self.expressions.statement_functions |= {name}

    # -- WHERE and FORALL -----------------------------------------------------

    def _mask_expression(self, node: Any) -> str:
        """WHERE masks are array-valued: ``.AND.``/``.OR.``/``.NOT.`` become
        ``&``/``|``/``~``."""
        saved = self.expressions.vector_boolean
        self.expressions.vector_boolean = True
        try:
            return self.expressions.render(node)
        finally:
            self.expressions.vector_boolean = saved

    def _effective_mask(self, local: str) -> str:
        return " & ".join([*self.masks, local]) if self.masks else local

    def _masked_assignment(self, mask: str, node: Any, indent: int) -> str:
        pad = "    " * indent
        target, _, value = node.children
        vector = self.expressions.vector_statement
        if self.vectorized_lines is not None:
            # gfortran reports every loop of a WHERE at its header's line, and
            # the masked assignment's loop is not among the vectorized ones:
            # its store is conditional, and SSE has no masked store (COSP2's
            # icarus_subcolumn: the mask loop at the header is vectorized,
            # ``tb = 1307.27/log(...)`` under it calls scalar ``logf``)
            self.expressions.vector_statement = False
        try:
            rendered = self.expressions.render(value)
        finally:
            self.expressions.vector_statement = vector
        if self.semantics.rank(value) > 0:
            rendered = f"({rendered})[{mask}]"
        return f"{pad}{self.target(target)}[{mask}] = {rendered}"

    def _where_statement(self, node: Any, indent: int) -> list[str]:
        pad = "    " * indent
        mask, assignment = node.children
        depth = len(self.masks)
        variable = "_wm" if depth == 0 else f"_wm{depth + 1}"
        return [
            f"{pad}{variable} = {self._mask_expression(mask)}",
            self._masked_assignment(self._effective_mask(variable), assignment, indent),
        ]

    def _where_construct(self, node: Any, indent: int) -> list[str]:
        pad = "    " * indent
        depth = len(self.masks)
        variable = "_wm" if depth == 0 else f"_wm{depth + 1}"
        # What no branch so far has claimed. Carried explicitly because a
        # masked ELSEWHERE narrows it: each one takes the elements its own
        # condition selects and leaves the rest to the branches after it.
        remaining = "_wn" if depth == 0 else f"_wn{depth + 1}"
        masked_elsewhere = any(
            isinstance(child, f03.Masked_Elsewhere_Stmt) for child in node.children if child
        )
        seen = 0
        lines: list[str] = []
        local = variable
        for child in node.children:
            if isinstance(child, f03.Where_Construct_Stmt):
                lines.append(f"{pad}{variable} = {self._mask_expression(child.children[0])}")
                if masked_elsewhere:
                    lines.append(f"{pad}{remaining} = (~{variable})")
            elif isinstance(child, f03.Masked_Elsewhere_Stmt):
                seen += 1
                condition = self._mask_expression(child.children[0])
                local = f"_we{depth}_{seen}"
                lines.append(f"{pad}{local} = ({remaining} & {condition})")
                lines.append(f"{pad}{remaining} = ({remaining} & (~{condition}))")
            elif isinstance(child, f03.Elsewhere_Stmt):
                local = remaining if masked_elsewhere else f"(~{variable})"
            elif isinstance(child, f03.End_Where_Stmt):
                pass
            elif isinstance(child, f03.Assignment_Stmt):
                lines.append(self._masked_assignment(self._effective_mask(local), child, indent))
            elif isinstance(child, (f03.Where_Construct, f03.Where_Stmt)):
                self.masks.append(local)  # Fortran nested WHERE:
                try:  # the inner mask ANDs the outer one
                    lines.extend(self.render(child, indent))
                finally:
                    self.masks.pop()
            else:
                raise NoRule(f"WHERE body {type(child).__name__}")
        return lines

    def _forall(self, node: Any, indent: int) -> list[str]:
        """FORALL: every value computed before any is stored.

        A FORALL is not the nested loops it looks like. For each assignment
        of its body, Fortran evaluates the right-hand side -- and the target's
        subscripts -- for every active combination of the index values
        first, and only then assigns (F2018 11.1.7.4.3); each assignment of
        a construct completes over the whole index set before the next one
        starts; and the scalar mask picks the active combinations once, up
        front. Written as loops, ``forall (i = 2:n) a(i) = a(i-1)`` read the
        ``a(i-1)`` the previous trip had just stored and smeared ``a(1)``
        across the array, and the mask of ``forall (i = 1:n, a(i) > 0)`` was
        dropped outright (FNP-D0002, FNP-D0003).

        The loops are still what is emitted wherever they mean the same
        thing -- no reference in the construct reads an element some
        assignment of it stores, other than the very element the same trip
        stores -- with the mask as an ``if`` around the body. Everywhere else
        the active combinations are listed first (``_fa``), each assignment's
        values gathered over them beside the combination they belong to
        (``_fv``) and then stored; a body that is not all assignments has no
        such form and is refused.
        """
        header = walk(node, f03.Forall_Header)[0]
        if isinstance(node, f03.Forall_Stmt):
            body = [c for c in node.children if c is not None and c is not header]
        else:
            body = [
                c
                for c in node.children
                if not isinstance(c, (f03.Forall_Construct_Stmt, f03.End_Forall_Stmt))
            ]
        mask = header.children[1] if len(header.children) > 1 else None
        triplets = walk(header, f03.Forall_Triplet_Spec)
        # An index has the construct's scope (F2018 19.4): a variable of its
        # name outside is neither read nor changed by it. As the Python local
        # of that name, ``i = 100; forall (i = 2:n) ...; k = i`` left ``k`` at
        # the last index, 4, where gfortran gives 100. Within the construct
        # the name is spelled as an index of its own, the way an ASSOCIATE
        # name is spelled as its selector; the bounds are rendered first, and
        # may not name the construct's own indices anyway.
        indices = {
            lowered: f"_fi_{lowered}" for lowered in (str(t.children[0]).lower() for t in triplets)
        }
        loops = []
        for triplet in triplets:
            variable = indices[str(triplet.children[0]).lower()]
            low = self.expressions.render(triplet.children[1]) if triplet.children[1] else "1"
            high = self.expressions.render(triplet.children[2])
            step = ""
            stop = f"({high}) + 1"
            if triplet.children[3] is not None:
                rendered = self.expressions.render(triplet.children[3])
                step = f", {rendered}"
                # ``range`` stops short of its stop edge, which lies past
                # ``high`` in the direction of the step: ``forall (i = n:1:-1)``
                # as ``range(n, 1 + 1, -1)`` never visited ``i = 1``. A step
                # spelled as an integer literal settles the direction here;
                # any other waits for its value.
                literal = re.fullmatch(r"([+-]?)\d+", str(triplet.children[3]).replace(" ", ""))
                if literal is None:
                    stop = f"({high}) + (1 if ({rendered}) > 0 else -1)"
                elif literal.group(1) == "-":
                    stop = f"({high}) - 1"
            loops.append((variable, f"range({low}, {stop}{step})"))
        associations = self.names.associations
        shadowed = {name: associations.get(name) for name in indices}
        associations.update(indices)
        try:
            return self._forall_lines(body, mask, loops, indent)
        finally:
            for name, outer in shadowed.items():
                if outer is None:
                    associations.pop(name, None)
                else:
                    associations[name] = outer

    def _forall_lines(
        self, body: list[Any], mask: Any, loops: list[tuple[str, str]], indent: int
    ) -> list[str]:
        """A FORALL's loops, or its gathered values, over ``loops``' indices."""
        if not self._forall_depends(body, mask):
            lines = []
            for depth, (variable, span) in enumerate(loops):
                lines.append(f"{'    ' * (indent + depth)}for {variable} in {span}:")
            inner = indent + len(loops)
            if mask is not None:
                lines.append(f"{'    ' * inner}if {self.expressions.render(mask)}:")
                inner += 1
            for statement in body:
                lines.extend(self.render(statement, inner))
            return lines

        if not all(isinstance(s, f03.Assignment_Stmt) for s in body):
            kinds = sorted(
                {type(s).__name__ for s in body if not isinstance(s, f03.Assignment_Stmt)}
            )
            raise NoRule(
                f"FORALL whose values depend on its own stores, with a body of {', '.join(kinds)}"
            )
        pad = "    " * indent
        names = ", ".join(variable for variable, _ in loops)
        combination = names if len(loops) == 1 else f"({names})"
        generators = " ".join(f"for {variable} in {span}" for variable, span in loops)
        condition = f" if {self.expressions.render(mask)}" if mask is not None else ""
        lines = [f"{pad}_fa = [{combination} {generators}{condition}]"]
        for statement in body:
            target, _, value = statement.children
            if self._function_with_outputs(value) is not None or (
                isinstance(target, f03.Name) and self.semantics.derived_type_of(str(target))
            ):
                raise NoRule("FORALL assigning a derived type or through a function's outputs")
            base = _base_name(target)
            if base is not None and any(
                str(name).lower() == base for name in walk(_subscripts_of(target), f03.Name)
            ):
                raise NoRule(f"FORALL whose target {base!r} is subscripted by its own elements")
            value_text = self._assigned_value(target, value)
            if self._forall_stores_sections(target, value):
                # A section of an array is a view of it, not its values:
                # ``a(i, :) = a(i-1, :)`` gathered views of the rows it then
                # stored into, and each store changed what the next trip's
                # "value" held (1 1 1 1 where gfortran gives 1 1 2 3).
                value_text = f"np.array({value_text})"
            lines.append(f"{pad}_fv = [({combination}, {value_text}) for {combination} in _fa]")
            lines.append(f"{pad}for {combination}, _fe in _fv:")
            lines.append(f"{pad}    {self.target(target)} = _fe")
        return lines

    def _forall_stores_sections(self, target: Any, value: Any) -> bool:
        """Whether a gathered FORALL assignment stores arrays, not elements.

        The target settles it: Fortran lets only a scalar be stored into an
        element, and indexing an element out of an array is already a
        value. A target whose rank cannot be settled falls back on the
        value's, and when neither can be the assignment is refused rather
        than gathered as what may be a view.
        """
        for node in (target, value):
            try:
                return self.semantics.rank(node) > 0
            except Unanalyzable:
                continue
        raise NoRule(f"FORALL assigning {target}, whose rank cannot be settled")

    @staticmethod
    def _forall_depends(body: list[Any], mask: Any) -> bool:
        """Whether a FORALL's loops would read something its own stores changed.

        The loops agree with FORALL when every reference to a stored array --
        in a right-hand side, a target's subscripts, the mask -- names the
        element the same trip stores: the same subscripts, spelled the same,
        as the one assignment that stores that array. ``a(i) = 2*a(i)`` reads
        only what this trip is about to overwrite; ``a(i) = a(i-1)`` reads
        what the previous one wrote. Anything this cannot see that way -- a
        whole-array or component reference to a stored name, two assignments
        storing one array under different subscripts -- is a dependence.
        """
        assignments = [a for statement in body for a in walk(statement, f03.Assignment_Stmt)]
        stored: dict[str, str | None] = {}
        for assignment in assignments:
            target = assignment.children[0]
            base = _base_name(target)
            if base is None:
                return True
            spelled = _spelled(_subscripts_of(target)) if isinstance(target, f03.Part_Ref) else None
            if base in stored and stored[base] != spelled:
                stored[base] = None
            else:
                stored.setdefault(base, spelled)
        if not stored:
            return False
        read = [mask] if mask is not None else []
        for assignment in assignments:
            read.append(assignment.children[2])
            read.append(_subscripts_of(assignment.children[0]))
        for expression in read:
            if expression is None:
                continue
            references = walk(expression, (f03.Name, f03.Part_Ref, f03.Data_Ref))
            for reference in [expression, *references]:
                if isinstance(reference, f03.Part_Ref):
                    base = str(reference.children[0]).lower()
                    if base in stored and (
                        stored[base] is None or _spelled(_subscripts_of(reference)) != stored[base]
                    ):
                        return True
                elif isinstance(reference, f03.Data_Ref):
                    if _base_name(reference) in stored:
                        return True
                elif isinstance(reference, f03.Name):
                    parent = getattr(reference, "parent", None)
                    heads = isinstance(parent, f03.Part_Ref) and parent.children[0] is reference
                    if (
                        str(reference).lower() in stored
                        and not heads
                        and not isinstance(parent, f03.Data_Ref)
                    ):
                        return True
        return False

    def _note_dropped_reads(self, items: list[Any]) -> None:
        """Every name in a stubbed call's actual arguments, keywords aside."""
        keywords = {str(a.children[0]).lower() for a in items if isinstance(a, f03.Actual_Arg_Spec)}
        for item in items:
            value = item.children[1] if isinstance(item, f03.Actual_Arg_Spec) else item
            for name in walk(value, f03.Name):
                if str(name).lower() not in keywords:
                    self.dropped_reads.add(str(name).lower())
            if isinstance(value, f03.Name) and str(value).lower() not in keywords:
                self.dropped_reads.add(str(value).lower())

    # -- allocation and pointers ----------------------------------------------

    def _allocate(self, node: Any, indent: int) -> list[str]:
        pad = "    " * indent
        lines = []
        # `allocate(x, source=e)` takes e's shape *and* its values;
        # `mold=e` takes the shape alone.
        template, copies = None, False
        options = node.children[2] if len(node.children) > 2 else None
        for option in self._items(options) if options is not None else []:
            children = list(getattr(option, "children", ()) or ())
            if len(children) == 2 and str(children[0]).upper() in ("SOURCE", "MOLD"):
                template = self.expressions.render(children[1])
                copies = str(children[0]).upper() == "SOURCE"
        if template is not None:
            for allocation in walk(node.children[1], (f03.Allocation, f03.Name)):
                target = (
                    allocation.children[0] if isinstance(allocation, f03.Allocation) else allocation
                )
                if not isinstance(target, f03.Name):
                    continue
                spelled = self.names.symbol(str(target).lower())
                value = (
                    f"np.array({template}, copy=True)" if copies else f"np.empty_like({template})"
                )
                lines.append(f"{pad}{spelled} = {value}")
            if lines:
                return lines
        for allocation in walk(node, f03.Allocation):
            target, shape = allocation.children[0], allocation.children[1]
            extents = []
            bounds = []
            lows = []
            for spec in walk(shape, f03.Allocate_Shape_Spec):
                low, high = spec.children
                if low is not None and str(low) != "1":
                    bounds.append({"lb": str(low), "ub": str(high)})
                    lows.append(self.expressions.render(low))
                    extent = f"({self.expressions.render(high)}) - ({lows[-1]}) + 1"
                else:
                    bounds.append({"lb": "1", "ub": str(high)})
                    lows.append("1")
                    extent = self.expressions.render(high)
                extents.append(self._allocated_extent(extent, low, high))
            run_bounded = False
            captures: list[str] = []
            if isinstance(target, f03.Name) and any(d["lb"] != "1" for d in bounds):
                key = str(target).lower()
                previous = self.expressions.allocated_bounds.get(key)
                # spelled apart (``- 1`` here, ``-1`` in the record another
                # module's ALLOCATE gave) is not a different bound
                disagrees = previous is not None and (
                    previous == CONFLICTING_BOUNDS  # type: ignore[comparison-overlap]
                    or [re.sub(r"\s+", "", d.get("source_lb", d["lb"])).lower() for d in previous]
                    != [re.sub(r"\s+", "", d["lb"]).lower() for d in bounds]
                )
                if disagrees and self.expressions.run_bounded_state(key):
                    # The module's own allocatable, allocated from different
                    # bases on different paths: this ALLOCATE's bounds are
                    # the ones in force once it runs, kept beside it.
                    run_bounded = True
                elif disagrees:
                    # The module-wide record already found two ALLOCATEs
                    # that disagree, or one no other subprogram can
                    # evaluate; this allocation cannot settle it either.
                    why = self.expressions.allocate_conflicts.get(key)
                    raise NoRule(
                        f"conflicting allocate lower bounds for {key}" + (f": {why}" if why else "")
                    )
                if not run_bounded:
                    # The bounds are the values the expressions have here, at
                    # the ALLOCATE (F2018 9.7.1.2): one the body can change
                    # later is held in a local, set again by every ALLOCATE
                    # of the array, a loop's included (FNP-D0049).
                    bounds, captures = self.expressions.capture_bounds(key, bounds, lows)
                    self.expressions.allocated_bounds[key] = bounds
            if isinstance(target, f03.Name):
                rendered = self.names.symbol(str(target))
            elif isinstance(target, f03.Data_Ref):
                # Spelled the way every other reference to the component is
                # -- the same renderer, so a component named after a Python
                # keyword (WW3's ``wadats(imod)%as``) gets the same
                # ``pysafe`` suffix here as in the assignments that follow,
                # and an element of an array of derived type gets its
                # subscript rather than a call-shaped ``wadats(imod)``.
                rendered = self.expressions.render(target)
            else:
                raise NoRule(f"allocate target {type(target).__name__}")
            shape_text = (
                f"({', '.join(extents)},)" if len(extents) == 1 else f"({', '.join(extents)})"
            )
            name = (
                str(target).lower().split("%")[-1]
                if isinstance(target, (f03.Name, f03.Data_Ref))
                else None
            )
            if isinstance(target, f03.Data_Ref):
                # A component (``obj%arr``, ``obj%a(i)%arr``) is built at the
                # type its own type's table declares it, resolved through
                # every level: a record array at the allocated shape for a
                # derived type, the dtype table's spelling otherwise. One the
                # table cannot spell (a real past double) keeps the float64
                # every component had before, and the line says so.
                component = self._component_record(target)
                derived = DERIVED_TYPE.match(str((component or {}).get("dtype", "")))
                if derived is not None:
                    type_name = derived.group(1).lower()
                    factory = (
                        f"_make_{type_name}"
                        if type_name in self.semantics.types
                        else "_new_derived"
                    )
                    lines.append(f"{pad}{rendered} = _derived_records({factory}, {shape_text})")
                    continue
                note, dtype = "", "np.float64"
                if component is not None:
                    try:
                        dtype = allocated_dtype(component["dtype"])
                    except REFUSED:
                        note = f"  # declared {component['dtype']}: no NumPy dtype, kept float64"
                lines.append(f"{pad}{rendered} = {undefined_array(self, shape_text, dtype)}{note}")
                if (
                    component is not None
                    and len(target.children) == 2
                    and any(d["lb"] != "1" for d in bounds)
                    and (component.get("pointer") or component.get("allocatable"))
                ):
                    # ``allocate(nns%n1(0:nns%nlvl))``: a deferred-shape
                    # component's lower bounds are this ALLOCATE's, kept beside
                    # it on the record (what LBOUND and a boundary that gives
                    # the record back to Fortran read)
                    lowers = [
                        self.expressions.render(spec.children[0])
                        if spec.children[0] is not None
                        else "1"
                        for spec in walk(shape, f03.Allocate_Shape_Spec)
                    ]
                    holder = self.expressions.render(target.children[0])
                    member_lb = f"({', '.join(lowers)},)"
                    member = str(name).strip()
                    lines.append(f"{pad}_f_set_component_lb({holder}, {member!r}, {member_lb})")
                continue
            declaration = self.semantics.declaration(name) if name else None
            derived = DERIVED_TYPE.match(str((declaration or {}).get("dtype", "")))
            filled = (
                derived_array(derived.group(1).lower(), extents, self.semantics.types)
                if derived
                else None
            )
            if filled is not None:
                lines.append(f"{pad}{rendered} = {filled}")
                lines.extend(pad + capture for capture in captures)
                continue
            # A declared name is built as it was declared or refused; one
            # with no declaration here keeps the float64 the pipeline gave it.
            # Another module's array may carry its kind unresolved
            # (``UNKNOWN_REAL_KIND(wp)``, its record made without the kinds
            # module): the kind name resolves through this unit's kinds, as a
            # read of it does (COSP2's cosp_init allocates mod_cosp_config's
            # real(wp) ``modis_histTau`` and ``vgrid_z``).
            declared = declaration["dtype"] if declaration else None
            if str(declared).startswith("UNKNOWN_REAL_KIND("):
                declared = self.expressions._real_kind_of(declared) or declared
            dtype = allocated_dtype(declared) if declaration else "np.float64"
            lines.append(f"{pad}{rendered} = {undefined_array(self, shape_text, dtype)}")
            lines.extend(pad + capture for capture in captures)
            if run_bounded:
                lowers = [
                    self.expressions.render(spec.children[0])
                    if spec.children[0] is not None
                    else "1"
                    for spec in walk(shape, f03.Allocate_Shape_Spec)
                ]
                key = self.expressions.state_bound_key(str(target))
                lines.append(f"{pad}_f_set_state_lb({key!r}, ({', '.join(lowers)},))")
            if isinstance(target, f03.Data_Ref) and len(target.children) == 2:
                # A component whose lower bounds only the run knows keeps the
                # ones this ALLOCATE gives it, beside it on the object: every
                # reference to it subtracts them (``_component_dims``).
                member = target.children[1]
                member_name = str(
                    member.children[0] if isinstance(member, f03.Part_Ref) else member
                ).lower()
                dims = self.expressions._component_dims(target, 1, member_name) or []
                if any(str(d.get("lb", "")).startswith(RUN_ORIGIN) for d in dims):
                    lowers = [
                        self.expressions.render(spec.children[0])
                        if spec.children[0] is not None
                        else "1"
                        for spec in walk(shape, f03.Allocate_Shape_Spec)
                    ]
                    holder = self.expressions.render(target.children[0])
                    lines.append(
                        f"{pad}_f_set_component_lb({holder}, {member_name!r}, "
                        f"({', '.join(lowers)},))"
                    )
        if not lines:
            # `allocate(x)` with no shape: a scalar allocatable, which for a
            # derived type is the object coming into existence.
            for item in self._items(node.children[1]):
                if isinstance(item, f03.Name):
                    lines.append(f"{pad}{self.names.symbol(str(item))} = _new_derived()")
                elif isinstance(item, f03.Data_Ref):
                    lines.append(f"{pad}{self.expressions.render(item)} = _new_derived()")
        if not lines:
            raise NoRule("allocate without shape specs")
        return lines

    def _allocated_extent(self, extent: str, low: Any, high: Any) -> str:
        """One axis's extent in an ALLOCATE shape, kept off zero's far side.

        ``allocate(a(lo:hi))`` with ``hi < lo`` allocates an array of zero
        size on that axis (F2018 9.7.1.2), as ``allocate(a(n))`` does with
        ``n < 0``. The shape was the bare ``(hi) - (lo) + 1``, and NumPy
        refuses a negative dimension outright: ``allocate(a(-n:n))`` with
        ``n = -1`` raised ValueError where gfortran has an empty ``a``
        (FNP-D0050). So the extent is clamped at zero. Not where it cannot
        go below it: integer literals that bound a non-negative extent, and
        an upper bound on an axis based at one that is an inquiry never
        below zero (``allocate(b(size(a)))``).
        """
        upper = self.semantics.integer_literal(high)
        lower = 1 if low is None or str(low) == "1" else self.semantics.integer_literal(low)
        if upper is not None and lower is not None and upper - lower + 1 >= 0:
            return extent
        if (
            lower == 1
            and isinstance(high, f03.Intrinsic_Function_Reference)
            and str(high.children[0]).lower() in NON_NEGATIVE_INQUIRIES
        ):
            return extent
        return f"max(0, {extent})"

    def _component_record(self, reference: Any) -> dict[str, Any] | None:
        """The type-table record of the last component of ``a%b(i)%c``.

        The root's declaration names its type; each component's record in
        that type's table names the next one's. ``None`` where any level is
        not a derived type this unit's tables define."""
        root, *parts = reference.children
        head = root.children[0] if isinstance(root, f03.Part_Ref) else root
        declared = self.semantics.declaration(str(head).lower())
        dtype = str((declared or {}).get("dtype", ""))
        if declared is None and self.semantics.derived_type_of(str(head)):
            # a function's scalar record result (w3nnsc's ``nns``) has no
            # declaration of its own here; its type is the result's
            dtype = str(self.semantics.subprogram.get("result_dtype") or "")
        record: dict[str, Any] | None = None
        for part in parts:
            match = DERIVED_TYPE.match(dtype)
            if match is None:
                return None
            name = str(part.children[0] if isinstance(part, f03.Part_Ref) else part).lower()
            record = self.semantics.types.get(match.group(1).lower(), {}).get(name)
            if not record:
                return None
            dtype = str(record.get("dtype", ""))
        return record

    def _deallocate(self, node: Any, pad: str) -> list[str]:
        # Allocatable tracking: the object goes back to None (the
        # ``allocated()``/``associated()`` mirror), a variable or a record's
        # component (CISM's ``deallocate(model%geometry%tracers)`` before it
        # allocates them again with another extent).
        lines = []
        objects = node.children[0]
        for item in objects.children if hasattr(objects, "children") else [objects]:
            if isinstance(item, f03.Name):
                lines.append(f"{pad}{self.names.symbol(str(item))} = None")
            elif isinstance(item, f03.Data_Ref):
                lines.append(f"{pad}{self.expressions.render(item)} = None")
        if not lines:
            lines.append(f"{pad}pass  # deallocate of derived components")
        return lines

    def _pointer_assignment(self, node: Any, pad: str) -> list[str]:
        target, bounds, value = node.children
        if bounds is not None:
            return self._remapped_pointer(target, bounds, value, pad)
        rendered = self._pointer_target(target)
        if (
            isinstance(value, (f03.Intrinsic_Function_Reference, f03.Part_Ref))
            and str(value.children[0]).upper() == "NULL"
        ):
            return [f"{pad}{rendered} = None  # ptr => null()"]
        return [f"{pad}{rendered} = {self.expressions.render(value)}  # ptr alias (view)"]

    def _remapped_pointer(self, target: Any, bounds: Any, value: Any, pad: str) -> list[str]:
        """``this%p(lb:) => t`` (new lower bounds) and ``this%p(l1:u1, l2:u2)
        => t`` (new bounds and shape over the first elements of ``t``, which
        is simply contiguous or of rank one): COSP2's ``cosp_simulator``
        points an output it was not given at its own buffer,
        ``cospOUT%isccp_meanalbedocld(ij:ik) => out1D_1``,
        ``cospOUT%isccp_fq(ij:ik, 1:numISCCPTauBins, 1:numISCCPPresBins) =>
        out1D_6``. The component is bound to a view of ``t`` in the new shape
        (``_f_remap``; one no view spells fails by name), its lower bounds
        kept beside it on the record as an ALLOCATE's are, and the tree marks
        it run-bounded so a reference through it reads them
        (``run_bound_components``). A plain name keeps the refusal: nothing
        holds a local pointer's bounds."""
        if not isinstance(target, f03.Data_Pointer_Object):
            # ``p(0:) => a`` / ``p(1:2, 1:2) => a(1:4)``: the pointer takes
            # new bounds or a new shape, which a plain alias does not carry.
            raise NoRule("pointer assignment with a bounds spec or bounds remapping")
        scope, _, component = target.children
        holder = self._pointer_target(scope)
        member = str(component).strip().lower()
        items = list(bounds.children)
        lowers = [self.expressions.render(item.children[0]) for item in items]
        rendered = self.expressions.render(value)
        if isinstance(bounds, f03.Bounds_Remapping_List):
            extents = [
                f"int({self.expressions.render(item.children[1])}) - int({lower}) + 1"
                for item, lower in zip(items, lowers, strict=True)
            ]
            rendered = f"_f_remap({rendered}, ({', '.join(extents)},))"
        return [
            f"{pad}{holder}.{pysafe(member)} = {rendered}  # ptr remapped (view)",
            f"{pad}_f_set_component_lb({holder}, {member!r}, ({', '.join(lowers)},))",
        ]

    def _pointer_target(self, target: Any) -> str:
        """The left side of ``=>`` as an assignment target.

        A component target -- ``this%next => first``, ``obj%slots(k)%p => x``
        -- is fparser's ``Data_Pointer_Object(scope, '%', name)``: three
        children with the ``%`` in the middle, the shape of a binary
        operator, which the expression renderer refused as ``operator '%'``.
        It is an attribute of the rendered scope, the way ``a%b = x`` is.
        """
        if isinstance(target, f03.Name):
            return self.names.symbol(str(target))
        if isinstance(target, f03.Data_Pointer_Object):
            scope, _, component = target.children
            return f"{self._pointer_target(scope)}.{pysafe(str(component).lower())}"
        return self.expressions.render(target)

    def _nullify(self, node: Any, pad: str) -> list[str]:
        objects = node.children[1]
        lines = []
        for item in objects.children if hasattr(objects, "children") else [objects]:
            if isinstance(item, f03.Name):
                lines.append(f"{pad}{self.names.symbol(str(item))} = None")
            else:
                lines.append(f"{pad}{self.expressions.render(item)} = None  # nullify")
        return lines

    # -- I/O ------------------------------------------------------------------

    def _write(self, node: Any, indent: int) -> list[str]:
        """An INTERNAL write -- the unit is a character variable -- assigns
        that variable. An external one is split by which unit it writes to:
        a unit an OPEN in this body connected to a file gets ``_f_write``,
        which puts the records in the file the translated OPEN created;
        everything else (``*``, a bare unit number, a unit the caller
        connected) is a log and stays the ``pass`` it has always been.

        The split is what a subprogram whose only product is its file needs.
        Stubbing ``saveppm``'s writes did not lose detail from the
        translation, it lost the translation: the emitted routine opened a
        file, wrote nothing to it and returned, and no differential can
        compare that against anything."""
        pad = "    " * indent
        control, items = node.children
        specifiers = list(control.children) if hasattr(control, "children") else []
        unit = format_ = None
        advance = None
        record_bound = True
        position = 0
        for specifier in specifiers:
            keyword, value = specifier.children
            key = str(keyword).upper() if keyword is not None else None
            if key in ("IOSTAT", "ERR", "REC"):
                raise NoRule(f"write with {key}= control")
            if key == "ADVANCE":
                # ADVANCE='no' says the record does not end here, which is a
                # property of the file the statement writes: it is carried to
                # ``_f_write``. An *internal* write has one record and nowhere
                # to carry it, so it is refused further down rather than
                # quietly ignored.
                advance = self.expressions.render(value)
                record_bound = str(value).strip("'\"").lower() != "no"
            if key == "UNIT" or (key is None and position == 0):
                unit = value
            elif key == "FMT" or (key is None and position == 1):
                format_ = value
            position += 1
        name = str(unit).strip().lower() if unit is not None else "*"
        if isinstance(unit, f03.Name) and name in self.names.associations:
            # ``associate (c => s); write (c, '(i4)') n`` writes ``s``: the
            # name is spelled as its selector (``written_through``), and it
            # is the selector's declaration that says the unit is internal.
            # Read by the name's, which is none, the write was a log and
            # the store was dropped.
            through = self._write_through(node, unit, name, items, format_, record_bound, pad)
            if through is not None:
                return through
        declaration = self.semantics.declaration(name) if UNIT_NAME.fullmatch(name) else None
        subprogram = self.semantics.subprogram
        # A character function's result is an internal unit too: ``write(str,
        # '(i0)') i`` is how ``str`` returns anything at all, and the result
        # variable is declared by the function statement rather than by a
        # declaration ``Semantics`` has a record for.
        internal = (declaration is not None and declaration.get("dtype") == "str") or (
            name == subprogram.get("result") and subprogram.get("result_dtype") == "str"
        )
        target = pysafe(name)
        # An element of a character array (Duo's ``write(printout(ilevel),
        # fmt)``) is one internal record too, and the WRITE assigns it. A
        # whole array or a section is a file of several records: not this.
        element = ELEMENT_UNIT.fullmatch(name)
        if not internal and element is not None:
            base = self.semantics.declaration(element.group(1))
            if (
                base is not None
                and base.get("dtype") == "str"
                and base.get("dims")
                and ":" not in element.group(2)
            ):
                internal = True
                target = self.expressions.render(unit)
        if internal:
            if not record_bound:
                raise NoRule("internal write with ADVANCE= control")
            self._refuse_implied_do(node)
            record = self._internal_record(unit, items, format_)
            return [f"{pad}{target} = {record}"]
        if name not in set(subprogram.get("file_units") or ()):
            if self.log_writes:
                return self._log_write(node, unit, format_, items, advance, pad)
            return [f"{pad}pass  # write({name},...) log — no dataflow"]
        self._refuse_implied_do(node)
        rendered_items = [
            self.expressions.render(item)
            for item in (items.children if hasattr(items, "children") else [items])
            if item is not None
        ]
        settings = "" if advance is None else f", advance={advance}"
        return [
            f"{pad}_f_write({self.expressions.render(unit)}, "
            f"{self._io_format(format_, 'WRITE')}, [{', '.join(rendered_items)}]{settings})"
        ]

    def _internal_record(self, unit: Any, items: Any, format_: Any) -> str:
        """The record an internal write puts in ``unit``, blank-padded to its
        length."""
        arguments = ", ".join(
            self.expressions.render(item)
            for item in (items.children if hasattr(items, "children") else [items])
        )
        spelled = str(format_).strip() if format_ is not None else "*"
        record = f"_f_list_write({arguments})"
        if spelled != "*":
            # A formatted internal write: the FMT decides the layout, so the
            # list-directed shim would be a silently wrong string (#16). The
            # format need not be a literal -- ``_f_fmt_write`` parses it where
            # it stands, which is where a dummy argument carrying one is
            # known -- but a literal is checked here, while the descriptors
            # are still in front of the emitter.
            fmt = self._io_format(format_, "formatted internal write")
            record = f"_f_fmt_write({fmt}, {arguments})"
        # The record fills the variable, blank-padded to its length.
        length = self._spelled_length(fitted_length(unit, None, self.semantics), unit)
        if length is not None:
            record = f"({record}).ljust({length})[:{length}]"
        return record

    def _write_through(
        self,
        node: Any,
        unit: Any,
        name: str,
        items: Any,
        format_: Any,
        record_bound: bool,
        pad: str,
    ) -> list[str] | None:
        """A WRITE whose unit is an ASSOCIATE name spelled as its selector:
        an internal write to the selector's variable, ``None`` for a unit
        number, or refused.

        A CHARACTER variable or an element of a CHARACTER array is an
        internal unit, and gets the record. An integer variable is a unit
        number, and the write the log it always was. A component could be
        either, and is refused rather than guessed at.
        """
        construct = associated_by(node, name)
        selector = associations(construct)[name] if construct is not None else None
        declaration = self.semantics.declaration(_base_name(selector) or "") or {}
        if isinstance(selector, f03.Name) and not self.semantics.is_character(selector):
            return None
        if not isinstance(selector, (f03.Name, f03.Part_Ref)) or declaration.get("dtype") != "str":
            raise NoRule(f"WRITE to ASSOCIATE name {name}, whose selector {selector} is not typed")
        if not record_bound:
            raise NoRule("internal write with ADVANCE= control")
        record = self._internal_record(selector, items, format_)
        return [f"{pad}{self.expressions.render(unit)} = {record}"]

    def _log_write(
        self, node: Any, unit: Any, format_: Any, items: Any, advance: str | None, pad: str
    ) -> list[str]:
        """A WRITE to a unit the caller connected (or ``*``), under
        ``log_writes``: ``_f_log_write(unit, fmt, lambda: [items])``. The
        items are a thunk, so a runtime that takes no record (the standalone
        default) evaluates nothing the dropped statement did not. ``*`` is
        ``None``: the runtime's own output unit, whatever its number.

        A WRITE whose format or items the emitter cannot spell is
        ``_f_log_dropped(reason)``: where a runtime takes the records, that
        is a deferred site reached, never a record quietly missing."""
        spelled = str(unit).strip()
        try:
            self._refuse_implied_do(node)
            target = "None" if spelled == "*" else self.expressions.render(unit)
            fmt = self._io_format(format_, "WRITE")
            rendered = [
                self.expressions.render(item)
                for item in (items.children if hasattr(items, "children") else [items])
                if item is not None
            ]
        except NoRule as why:
            return [f"{pad}_f_log_dropped({f'write({spelled.lower()}, ...): {why}'!r})"]
        settings = "" if advance is None else f", advance={advance}"
        return [f"{pad}_f_log_write({target}, {fmt}, lambda: [{', '.join(rendered)}]{settings})"]

    def _print(self, node: Any, pad: str) -> list[str]:
        """PRINT writes a record to standard output and *reads* its item
        list. The stub this replaces told a read/write gate that nothing was
        read, which is the same silent drop READ and INQUIRE refuse over."""
        format_, items = node.children
        self._refuse_implied_do(node)
        arguments = [self._io_format(format_, "PRINT")]
        arguments += [
            self.expressions.render(item)
            for item in (items.children if hasattr(items, "children") else [items])
            if item is not None
        ]
        return [f"{pad}_f_print({', '.join(arguments)})"]

    def _io_format(self, format_: Any, statement: str) -> str:
        """The FMT= of an I/O statement, as the runtime takes it: ``None``
        for list-directed, a checked literal, or an expression evaluated
        where it stands."""
        if format_ is None:
            return "None"
        spelled = str(format_).strip()
        if spelled == "*":
            return "None"
        if isinstance(format_, f03.Char_Literal_Constant):
            text = str(format_)[1:-1]
            if not FORMAT_SUPPORTED.fullmatch(text.strip()):
                raise NoRule(f"{statement}: unsupported edit descriptor in {text!r}")
            return repr(text)
        if spelled.isdigit():
            # A statement label naming one of the body's FORMAT statements
            # (``write(lun, 1)`` / ``1 format(/,'tsolve::ERROR ...',i4)``):
            # its specification, checked as a literal is. A label the body
            # does not define (a FORMAT in a host, or none) stays refused.
            labelled = self.formats.get(str(int(spelled)))
            if labelled is None:
                raise NoRule(f"{statement} with a labelled FORMAT ({spelled})")
            if not FORMAT_SUPPORTED.fullmatch(labelled):
                raise NoRule(f"{statement}: unsupported edit descriptor in FORMAT {spelled}")
            return repr(labelled)
        return self.expressions.render(format_)

    @staticmethod
    def _io_specifiers(container: Any) -> list[tuple[str | None, Any]]:
        """``[(KEYWORD or None, value), ...]`` of one specifier list."""
        if container is None:
            return []
        children = container.children if hasattr(container, "children") else [container]
        specs = []
        for child in children:
            keyword, value = child.children
            specs.append((str(keyword).upper() if keyword is not None else None, value))
        return specs

    def _io_target(self, value: Any) -> str:
        """A specifier that writes: rendered as an assignment target."""
        if isinstance(value, f03.Name):
            return self.names.symbol(str(value))
        return self.expressions.render(value)

    def _read(self, node: Any, pad: str) -> list[str]:
        """READ: one call that returns the iostat and every item it read.

        Translated rather than stubbed because every item in the list is a
        write, and the values have to come from the file the Fortran reads.
        """
        control, _label, items = node.children
        if control is None:
            raise NoRule("READ from the standard input")
        unit = format_ = None
        advance = None
        position_ = None
        iostat = None
        for position, (key, value) in enumerate(self._io_specifiers(control)):
            if key == "UNIT" or (key is None and position == 0):
                unit = value
            elif key == "FMT" or (key is None and position == 1):
                format_ = value
            elif key == "ADVANCE":
                advance = self.expressions.render(value)
            elif key == "POS":
                # Stream access: where in the file to read from, counted in
                # bytes from one. The runtime seeks there first, so this is
                # the statement's own read of whatever computed the offset.
                position_ = self.expressions.render(value)
            elif key == "IOSTAT":
                iostat = self._io_target(value)
            else:
                raise NoRule(f"READ with {key}= control")
        if unit is None:
            raise NoRule("READ with no unit")
        internal = self._internal_unit(unit)
        targets, specs = [], []
        stores: list[str] = []
        listed = list(items.children if hasattr(items, "children") else [items])
        for at, item in enumerate(listed):
            if isinstance(item, f03.Io_Implied_Do):
                if iostat is not None:
                    raise NoRule("READ with an implied-do item")
                target, spec, stores = self._read_implied_do(item, listed[:at], internal, pad)
                if at != len(listed) - 1:
                    # its values are stored after the statement, and an item
                    # after it could read one of them as a bound or subscript
                    raise NoRule("READ with an implied-do item")
            else:
                target, spec = self._read_item(item)
            targets.append(target)
            specs.append(spec)
        if not targets:
            raise NoRule("READ with no item list")
        if internal and (advance is not None or position_ is not None):
            raise NoRule("internal READ with ADVANCE= or POS= control")
        if (
            internal
            and A_EDIT.search(_format_text(format_))
            and any(not spec.startswith("('str'") for spec in specs)
        ):
            # ``read(hname, '(a6)') ta(j)``: six characters moved into a
            # REAL's storage, a bit pattern the runtime cannot spell as a
            # value. Refused rather than translated into a run-time raise.
            raise NoRule("internal READ: A edit descriptor into a numeric item")
        settings = "" if advance is None else f", advance={advance}"
        settings += "" if position_ is None else f", pos={position_}"
        if iostat is not None:
            # IOSTAT= makes a failed statement a status, not an abort, and a
            # failed statement leaves its items as they were: the runtime
            # gets their current values to hand back. A thunk, not the
            # values, so an item this READ is the first to define costs
            # nothing (``_f_read_kept``). The read/write gate knows the
            # keyword for what it is: a value kept, not a read the source
            # makes.
            kept = [t[: -len("[...]")] if t.endswith("[...]") else t for t in targets]
            settings += f", strict=False, held=lambda: ({', '.join(kept)},)"
        shim = "_f_read_internal" if internal else "_f_read"
        call = (
            f"{shim}({self.expressions.render(unit)}, {self._io_format(format_, 'READ')}, "
            f"[{', '.join(specs)}]{settings})"
        )
        return [f"{pad}{', '.join([iostat or '_', *targets])} = {call}", *stores]

    def _read_implied_do(
        self, item: Any, before: list[Any], internal: bool, pad: str
    ) -> tuple[str, str, list[str]]:
        """``(a(e(i)), i = lo, hi[, st])`` as the last item of a READ.

        The statement takes the implied DO's values as one item of
        ``trips`` values (``_rd``), and they are stored element by element
        after it, with the do-variable stepped as the implied DO steps it:
        ``lo`` before the first, ``lo + trips * st`` after the last, which is
        its value once the statement completes. A bound this statement reads
        itself (``read(u) nw, (a(i), i = 1, nw)``) is known only once the
        item before it is converted: the count is then a function of the
        items before it, called with their values. One object, not a nested
        implied DO, an element of an array: any other shape is refused."""
        objects, loop = item.children
        listed = list(objects.children if hasattr(objects, "children") else [objects])
        if len(listed) != 1 or not isinstance(listed[0], f03.Part_Ref):
            raise NoRule("READ with an implied-do item")
        element = listed[0]
        variable, lo, hi, st = loop.children
        index = str(variable).lower()
        if walk(element, f03.Io_Implied_Do) or self.semantics.rank(element) != 0:
            raise NoRule("READ with an implied-do item")
        bounds = [b for b in (lo, hi, st) if b is not None]
        named = {str(n).lower() for b in bounds for n in walk(b, f03.Name)}
        previous = [str(b).lower() if isinstance(b, f03.Name) else None for b in before]
        others = {str(b.children[0]).lower() for b in before if isinstance(b, f03.Part_Ref)}
        if named & others or index in named:
            raise NoRule("READ with an implied-do item")
        _target, spec = self._read_item(element)
        render = self.expressions.render
        trips = f"_f_io_trips({render(lo)}, {render(hi)}, {render(st) if st is not None else '1'})"
        if named & {p for p in previous if p}:
            if internal:
                raise NoRule("READ with an implied-do item")
            params = [self.names.symbol(p) if p else f"_rdp{k}" for k, p in enumerate(previous)]
            trips = f"lambda {', '.join(params)}: {trips}"
        dtype, _count, width = spec[1:-1].split(", ")
        symbol = self.names.symbol(index)
        step = render(st) if st is not None else "1"
        stores = [
            f"{pad}{symbol} = {render(lo)}",
            f"{pad}for _rdv in _rd:",
            f"{pad}    {render(element)} = _rdv",
            f"{pad}    {symbol} = ({symbol} + {step})",
        ]
        return "_rd", f"({dtype}, {trips}, {width})", stores

    def _internal_unit(self, unit: Any) -> bool:
        """Whether a READ's unit is an internal file: a character scalar.

        A character variable, a substring of one (``read(str(1:n), *) x``)
        or an element of a character array is one record, read as itself.
        A character *array* is a file of one record per element; that shape
        is refused by name rather than read as its first element.
        """
        base = unit.children[0] if isinstance(unit, f03.Part_Ref) else unit
        if not isinstance(base, f03.Name):
            return False
        declared = self.semantics.declaration(str(base).lower())
        if declared is None or declared.get("dtype") != "str":
            return False
        dims = declared.get("dims") or []
        if isinstance(unit, f03.Name):
            scalar = not dims
        elif not dims:
            scalar = (
                True  # a substring of a character scalar, which the rank helper takes for a section
            )
        else:
            subscripts = list(unit.children[1].children)
            scalar = len(subscripts) == len(dims) and not any(
                isinstance(s, f03.Subscript_Triplet) for s in subscripts
            )
        if not scalar:
            raise NoRule("internal READ: the unit is a character array")
        return True

    def _read_item(self, item: Any) -> tuple[str, str]:
        """``(assignment target, item spec)`` for one input item.

        The spec is ``(dtype, count, width)``: how the runtime parses the
        field, how many values the item takes, and the declared character
        length an ``A`` descriptor needs. An array item reads its own extent
        to know the count, which is what the source side records too.
        """
        if isinstance(item, f03.Name):
            name = str(item).lower()
        elif isinstance(item, f03.Part_Ref):
            name = str(item.children[0]).lower()
        else:
            raise NoRule(f"READ item {str(item)!r} is not a variable")
        declared = self.semantics.declaration(name)
        if declared is None:
            raise NoRule(f"READ into {name!r}, which is not declared here")
        dtype = str(declared.get("dtype"))
        if dtype not in READ_DTYPES:
            raise NoRule(f"READ into {name!r}, of type {dtype}")
        length = str(declared.get("char_len") or "").strip()
        width = length if length.isdigit() else ("1" if dtype == "str" and not length else "None")
        rendered = (
            self.names.symbol(name) if isinstance(item, f03.Name) else self.expressions.render(item)
        )
        if self.semantics.rank(item) == 0:
            return rendered, f"({dtype!r}, None, {width})"
        target = f"{rendered}[...]" if isinstance(item, f03.Name) else rendered
        return target, f"({dtype!r}, np.size({rendered}), {width})"

    def _open(self, node: Any, pad: str) -> list[str]:
        """OPEN: a connection the READs below it read through.

        ``newunit=`` and ``iostat=`` are writes, so this is not a stub; the
        rest of the specifiers are passed to the runtime as they stand.
        """
        arguments: dict[str, str] = {}
        unit = "None"
        newunit = iostat = None
        for position, (key, value) in enumerate(self._io_specifiers(node.children[1])):
            if key == "UNIT" or (key is None and position == 0):
                unit = self.expressions.render(value)
            elif key == "NEWUNIT":
                newunit = self._io_target(value)
            elif key == "IOSTAT":
                iostat = self._io_target(value)
            elif key in OPEN_SPECS:
                if key == "STATUS" and str(value).strip("'\"").lower() == "scratch":
                    raise NoRule("OPEN with STATUS='SCRATCH'")
                arguments[key.lower()] = self.expressions.render(value)
            else:
                raise NoRule(f"OPEN with {key}= specifier")
        spelled = ", ".join(
            [unit, arguments.pop("file", "None")]
            + [f"{key}={value}" for key, value in sorted(arguments.items())]
            + ([] if iostat is None else ["strict=False"])
        )
        if newunit is None and iostat is None:
            return [f"{pad}_f_open({spelled})"]
        return [f"{pad}{iostat or '_'}, {newunit or '_'} = _f_open({spelled})"]

    def _close(self, node: Any, pad: str) -> list[str]:
        arguments, iostat = self._unit_and_iostat(node.children[1], "CLOSE", {"STATUS"})
        return self._unit_call("_f_close", arguments, iostat, pad)

    def _position(self, node: Any, pad: str) -> list[str]:
        """REWIND, BACKSPACE, ENDFILE, FLUSH: the file position is state the
        READs around them read, so each one moves it for real."""
        shim = f"_f_{type(node).__name__[:-5].lower()}"
        if node.children[0] is not None and not hasattr(node.children[0], "items"):
            return [f"{pad}{shim}({self.expressions.render(node.children[0])})"]
        arguments, iostat = self._unit_and_iostat(node.children[1], type(node).__name__[:-5], set())
        return self._unit_call(shim, arguments, iostat, pad)

    def _unit_and_iostat(
        self, container: Any, statement: str, allowed: set[str]
    ) -> tuple[list[str], str | None]:
        """The unit, the specifiers ``allowed``, and the IOSTAT= target."""
        arguments: list[str] = []
        iostat = None
        for position, (key, value) in enumerate(self._io_specifiers(container)):
            if key == "UNIT" or (key is None and position == 0):
                arguments.insert(0, self.expressions.render(value))
            elif key == "IOSTAT":
                iostat = self._io_target(value)
            elif key in allowed:
                arguments.append(f"{key.lower()}={self.expressions.render(value)}")
            else:
                raise NoRule(f"{statement} with {key}= specifier")
        if not arguments:
            raise NoRule(f"{statement} with no unit")
        return arguments, iostat

    @staticmethod
    def _unit_call(shim: str, arguments: list[str], iostat: str | None, pad: str) -> list[str]:
        if iostat is not None:
            arguments.append("strict=False")
            return [f"{pad}{iostat} = {shim}({', '.join(arguments)})"]
        return [f"{pad}{shim}({', '.join(arguments)})"]

    def _inquire(self, node: Any, pad: str) -> list[str]:
        """INQUIRE: one assignment per output specifier.

        Every specifier but UNIT= and FILE= is a write, which is why this was
        refused rather than stubbed; a specifier the runtime can answer is
        now translated, and one it cannot is still refused by name.
        """
        if node.children[1] is not None or node.children[2] is not None:
            raise NoRule("INQUIRE(IOLENGTH=...)")
        unit = "None"
        file = "None"
        outputs: list[tuple[str, str]] = []
        for position, (key, value) in enumerate(self._io_specifiers(node.children[0])):
            if key == "UNIT" or (key is None and position == 0):
                unit = self.expressions.render(value)
            elif key == "FILE":
                file = self.expressions.render(value)
            elif key in INQUIRE_SPECS:
                outputs.append((key.lower(), self._io_target(value)))
            else:
                raise NoRule(f"inquire writes {key}=")
        if not outputs:
            raise NoRule("inquire with no output specifier")
        return [f"{pad}{target} = _f_inquire({unit}, {file}, {key!r})" for key, target in outputs]

    # -- I/O and system calls the rules cannot spell ---------------------------

    @staticmethod
    def _refuse_implied_do(node: Any) -> None:
        """An implied-do item where the items are carried -- a file this
        body opened, an internal unit, a READ's targets, a PRINT -- has no
        rule, and is refused by its shape: spelling ``(y(i), i = 1, n)`` into
        the reason made every site its own family. A log write lists what it
        likes: nothing of it is carried, so nothing of it is refused (WW3's
        array printers list implied-dos in ``write(nds, ...)``)."""
        if walk(node, f03.Io_Implied_Do):
            raise NoRule(f"{type(node).__name__[:-5].upper()} with an implied-do item")

    def _io_statement(self, node: Any, indent: int) -> list[str]:
        """An I/O statement, or its deferral under the rule's own reason.

        The rule for what the statement does is the method for its kind;
        what happens when that rule refuses is decided here, once, for all
        of them. The reason is the refusal's own words -- what the agent
        hook is offered and what ``Candidate.deferred`` records, so a
        handler sees which edit descriptor or which specifier stopped the
        rule. A translator error on a shape the rule never met, which used
        to take the unit down whole, is a refusal too, named by its type.
        At the top level the statement's own block is deferred; inside a
        construct it is refused in place (``_deferred_in_place``) so that
        the loop or branch around it still translates.
        """
        pad = "    " * indent
        statement = type(node).__name__[:-5].upper()
        try:
            # By isinstance rather than by exact class: fparser's 2008 grammar
            # subclasses some of these (OPEN with NEWUNIT=).
            if isinstance(node, f03.Write_Stmt):
                return self._write(node, indent)
            if isinstance(node, f03.Read_Stmt):
                return self._read(node, pad)
            if isinstance(node, f03.Print_Stmt):
                return self._print(node, pad)
            if isinstance(node, f03.Open_Stmt):
                return self._open(node, pad)
            if isinstance(node, f03.Close_Stmt):
                return self._close(node, pad)
            if isinstance(node, f03.Inquire_Stmt):
                return self._inquire(node, pad)
            if isinstance(node, f03.Wait_Stmt):
                raise NoRule("WAIT (asynchronous I/O)")
            return self._position(node, pad)
        except REFUSED as refusal:
            reason = str(refusal)
        except Exception as error:  # a refusal, never a crash
            reason = f"{statement} statement: translator error ({type(error).__name__})"
        return self._deferred_in_place(node, reason, pad)

    def _wide_locals_named(self, node: Any) -> list[str]:
        """The ``wide_locals`` a statement references (``wide_locals_named``)."""
        return wide_locals_named(node, self.wide_locals)

    def _deferred_in_place(self, node: Any, reason: str, pad: str) -> list[str]:
        """Refuse ``node`` where it stands, or defer its block.

        At the top level the statement is its own block and the block is
        deferred (``NoRule``). Inside a construct the statement becomes a
        call of ``_f_deferred``, which raises on that path and leaves the
        rest of the construct running -- and which reads what the statement
        read and is assigned to what it wrote, so the read/write gate sees
        the same dataflow the source has. The block is still a deferred
        site: ``deferred_sites`` carries the reason to the subprogram
        renderer, which records the block on the agent queue (offered to
        the hook, listed in ``Candidate.deferred``) with this body kept in
        place of the ``raise`` a whole-block deferral emits.
        """
        if self.nesting <= 1:
            raise NoRule(reason)
        try:
            reads, writes = self._source_rwset(node)
        except Exception as error:  # fall back to deferring the block
            raise NoRule(
                f"{reason}; its dataflow could not be read ({type(error).__name__})"
            ) from error
        if reason not in self.deferred_sites:
            self.deferred_sites.append(reason)
        arguments = ", ".join([repr(reason), *(self.names.symbol(name) for name in sorted(reads))])
        call = f"_f_deferred({arguments})"
        if not writes:
            return [f"{pad}{call}"]
        targets = ", ".join(self.names.symbol(name) for name in sorted(writes))
        return [f"{pad}{targets} = {call}"]

    def _source_rwset(self, node: Any) -> tuple[set[str], set[str]]:
        """The frontend's own reads and writes of one statement."""
        from recast.fortran.interface import subprogram_key
        from recast.fortran.rwset import rwset, scope_for

        if self.source_scope is None:
            self.source_scope = scope_for(
                self.semantics.module,
                subprogram_key(self.semantics.subprogram),
                externals=self.externals,
            )
        return rwset(node, self.source_scope)

    def _system_call(self, node: Any, name: str, pad: str) -> list[str]:
        """``call cpu_time(t)``, ``call date_and_time(values=v)``: deferred
        the way an I/O statement is, under ``system call <name> has no rule``."""
        return self._deferred_in_place(node, f"system call {name!r} has no rule", pad)

    def _system_clock(self, items: list[Any], pad: str) -> list[str]:
        """``call system_clock(count, count_rate, count_max)``: the standard
        leaves all three to the processor, so the host's monotonic clock is
        as much SYSTEM_CLOCK as the original's -- read at a rate fixed per
        kind of the argument it is stored in (``_f_system_clock``). Two runs
        of the original differ there too; a clock value that reaches an
        output is compared like any other, and differs."""
        slots = ("count", "count_rate", "count_max")
        bound: dict[str, Any] = {}
        for position, item in enumerate(items):
            if isinstance(item, f03.Actual_Arg_Spec):
                bound[str(item.children[0]).lower()] = item.children[1]
            elif position < len(slots):
                bound[slots[position]] = item
        lines = []
        for slot in slots:
            if slot in bound:
                dtype = self.semantics.declared_dtype(bound[slot]) or "int32"
                target = self.expressions.render(bound[slot])
                lines.append(f"{pad}{target} = _f_system_clock({slot!r}, {dtype!r})")
        return lines or [f"{pad}pass  # call system_clock() -- nothing asked"]

    def _cpu_time(self, items: list[Any], pad: str) -> list[str]:
        """``call cpu_time(time)``: TIME is assigned a processor-dependent
        approximation to the processor time in seconds (F2018 16.9.57), so
        the host's process CPU clock is as much CPU_TIME as the original's,
        stored at the kind of the argument (``_f_cpu_time``). Two runs of the
        original differ there too; a clock value that reaches an output is
        compared like any other, and differs."""
        if len(items) != 1:
            raise NoRule(f"cpu_time with {len(items)} arguments")
        (item,) = items
        if isinstance(item, f03.Actual_Arg_Spec):
            if str(item.children[0]).lower() != "time":
                raise NoRule(f"cpu_time keyword {item.children[0]}")
            item = item.children[1]
        dtype = self.semantics.declared_dtype(item)
        subprogram = self.semantics.subprogram
        if (
            dtype is None
            and isinstance(item, f03.Name)
            and subprogram.get("kind") == "function"
            and subprogram.get("result") == str(item).lower()
        ):
            dtype = subprogram.get("result_dtype")  # a scalar result is no declaration
        if dtype not in ("float32", "float64"):
            raise NoRule(f"cpu_time into {item} of dtype {dtype}")
        target = self.expressions.render(item)
        return [f"{pad}{target} = _f_cpu_time({dtype!r})"]

    def _stub_log_call(self, name: str, items: list[Any], pad: str) -> list[str]:
        """A call of a stubbed module's subroutine that writes a log record
        and nothing the caller sees (``stub_loggers``), made through the
        module's stand-in: ``_<module>.<name>(actuals, keyword=actual)``.
        Every dummy is intent(in), so nothing comes back; a keyword keeps
        the dummy's name (``pysafe``), as the binding reads it."""
        module, remote = self.stub_loggers[name]
        rendered = []
        for item in items:
            if isinstance(item, f03.Actual_Arg_Spec):
                keyword = pysafe(str(item.children[0]).lower())
                rendered.append(f"{keyword}={self.expressions.render(item.children[1])}")
            else:
                rendered.append(self.expressions.render(item))
        return [f"{pad}_{module}.{pysafe(remote)}({', '.join(rendered)})  # {name}: log record"]

    def _mpi_one_rank(self, name: str, items: list[Any], pad: str) -> list[str]:
        """An MPI library call, answered as one rank answers it
        (``mpi_ranks``; the roles in ``MPI_ONE_RANK``). A buffer is passed
        as the array it is (a receive is completed in place, possibly at a
        later send or wait), a scalar buffer comes back by assignment."""
        roles = MPI_ONE_RANK[name]
        if any(isinstance(item, f03.Actual_Arg_Spec) for item in items):
            raise NoRule(f"call {name}: keyword arguments to an MPI routine")
        if len(items) != len(roles):
            raise NoRule(f"call {name}: {len(items)} arguments, the binding has {len(roles)}")
        arg = {role: item for role, item in zip(roles, items, strict=True) if role != "-"}
        self._note_dropped_reads([i for r, i in zip(roles, items, strict=True) if r == "-"])

        def r(role: str) -> str:
            return self.expressions.render(arg[role])

        def text(role: str) -> str:
            return str(arg[role]).strip().lower()

        if "type" in arg:
            datatype = text("type")
            if not re.fullmatch(r"mpi_\w+", datatype):
                # a derived datatype (MPI_TYPE_CONTIGUOUS, ...): its size is
                # the program's to say, not this table's
                raise NoRule(f"call {name}: datatype {datatype} is not a named MPI type")
        count = r("count") if "count" in arg else ""
        if "type" in arg and text("type").startswith("mpi_2"):
            count = f"2 * ({count})"

        out = [f"{pad}# call {name}: MPI at one rank"]
        if name in ("mpi_comm_rank", "mpi_comm_size"):
            role = "rank" if name == "mpi_comm_rank" else "size"
            out.append(f"{pad}{r(role)} = {0 if role == 'rank' else 1}")
        elif name in ("mpi_allreduce", "mpi_reduce", "mpi_allgather", "mpi_gather", "mpi_scatter"):
            if text("send") != "mpi_in_place":
                out.append(f"{pad}{r('recv')} = _f_mpi_copy({r('send')}, {r('recv')}, {count})")
        elif name in ("mpi_send", "mpi_isend"):
            call = f"_f_mpi_send({r('buf')}, {count}, {r('peer')}, {self._mpi_tag(arg)})"
            out.append(f"{pad}{r('request')} = {call}" if "request" in arg else f"{pad}{call}")
        elif name in ("mpi_recv", "mpi_irecv"):
            call = f"_f_mpi_irecv({r('buf')}, {count}, {r('peer')}, {self._mpi_tag(arg)})"
            if name == "mpi_irecv":
                out.append(f"{pad}{r('request')} = {call}")
            else:
                out.append(f"{pad}_f_mpi_wait({call})")
        elif name == "mpi_wait":
            out.append(f"{pad}_f_mpi_wait({r('request')})")
        elif name == "mpi_waitall":
            out.append(f"{pad}for _f_req in np.ravel({r('requests')})[: {count}]:")
            out.append(f"{pad}    _f_mpi_wait(_f_req)")
        # mpi_bcast, mpi_barrier: nothing changes at one rank
        out.append(f"{pad}{r('ierror')} = 0")
        return out

    def _mpi_tag(self, arg: dict[str, Any]) -> str:
        """A message tag; ``MPI_ANY_TAG`` (a constant of the library the
        translation does not carry) matches any."""
        if str(arg["tag"]).strip().lower() == "mpi_any_tag":
            return "None"
        return self.expressions.render(arg["tag"])

    def _process_call(self, name: str, items: list[Any], pad: str) -> list[str]:
        """``call exit(status)`` / ``call abort()`` end the program the way
        STOP does; ``call flush(unit)`` is the FLUSH statement."""
        if name == "flush":
            if not items:
                return [f"{pad}pass  # call flush() -- every unit, no dataflow"]
            return [f"{pad}_f_flush({self.expressions.render(items[0])})"]
        status = self.expressions.render(items[0]) if items else "''"
        return [f"{pad}raise SystemExit({status})  # call {name}"]

    # -- control flow ---------------------------------------------------------

    def _goto(self, node: Any, pad: str) -> list[str]:
        return self.jump(str(node.children[0]), pad)

    def jump(self, label: str, pad: str) -> list[str]:
        """``goto label`` from where the emitter stands.

        Three shapes structure: the label right after the innermost loop's
        ``end do`` is ``break``; the innermost labelled DO's own terminator
        is ``continue``; a label of an open region -- any enclosing sequence
        that structured it, at any depth -- is the region's exception. The
        loop shapes look at the innermost loop only: a ``break`` from a
        nested loop would leave the wrong one, which is why ``scan`` leaves
        such a label to the regions.
        """
        loops = [
            entry
            for entry in self.active_labels
            if not (isinstance(entry, tuple) and entry[0] == "region")
        ]
        if self._in_dispatch():
            # A ``break``/``continue`` here would leave the dispatch's own
            # ``while``, not the loop the label belongs to.
            loops = []
        cycle = None
        if loops and isinstance(loops[-1], tuple):
            cycle = loops[-1][1]
            loops.pop()
        exit_label = loops[-1] if loops else None
        if exit_label is not None and exit_label == label:
            return [f"{pad}break  # goto {label} == exit (label follows end do)"]
        if cycle == label:
            return [f"{pad}continue  # goto {label} == cycle (labeled-DO terminator)"]
        if ("region", label) in self.active_labels:
            # The exception escapes any nesting depth inside the region.
            return [f"{pad}raise _FGoto('{label}')  # goto {label}"]
        raise NoRule(
            f"goto {label} is not a loop-exit pattern "
            f"(label {label} is not the statement after the innermost loop, "
            "its labelled-DO terminator, or a later or earlier statement of an "
            "enclosing sequence)"
        )

    def _in_dispatch(self) -> bool:
        """Whether a flat dispatch is open inside the innermost loop."""
        for entry in reversed(self.active_labels):
            if isinstance(entry, tuple) and entry[0] == "region":
                continue
            return isinstance(entry, tuple) and entry[0] == "dispatch"
        return False

    def _computed_goto(self, node: Any, pad: str) -> list[str]:
        """``goto (L1, L2, L3), i``: the i-th label, nothing when i is out
        of range -- an ``if``/``elif`` chain over the same three jump shapes,
        each label resolved as a ``goto`` to it would be."""
        labels = [str(label) for label in node.children[0].children]
        selector = self.expressions.render(node.children[1])
        lines: list[str] = []
        for at, label in enumerate(labels, start=1):
            keyword = "if" if at == 1 else "elif"
            lines.append(f"{pad}{keyword} {selector} == {at}:  # computed goto")
            lines.extend(self.jump(label, pad + "    "))
        return lines

    def _arithmetic_if(self, node: Any, pad: str) -> list[str]:
        """``if (e) L1, L2, L3``: to L1 when e is negative, L2 when zero,
        L3 when positive -- a three-way ``goto``."""
        expression = self.expressions.render(node.children[0])
        negative, zero, positive = (str(label) for label in node.children[1:])
        lines = [f"{pad}_aif = {expression}  # arithmetic IF"]
        for head, label in (
            ("if _aif < 0:", negative),
            ("elif _aif == 0:", zero),
            ("else:", positive),
        ):
            lines.append(f"{pad}{head}")
            lines.extend(self.jump(label, pad + "    "))
        return lines

    def _if_construct(self, node: Any, indent: int) -> list[str]:
        pad = "    " * indent
        lines: list[str] = []
        arm: list[Any] = []
        opened = False
        for child in node.children:
            if isinstance(child, f03.If_Then_Stmt):
                if child.children[0] is not None:
                    hoisted, test = self._hoisted_condition(child.children[0], indent)
                    lines.extend(hoisted)
                    lines.append(f"{pad}if {test or 'True'}:")
                else:
                    lines.append(f"{pad}if {self._condition(child)}:")
                opened = True
            elif isinstance(child, f03.Else_If_Stmt):
                self._flush(lines, arm, indent)
                lines.append(f"{pad}elif {self._condition(child)}:")
            elif isinstance(child, f03.Else_Stmt):
                self._flush(lines, arm, indent)
                lines.append(f"{pad}else:")
            elif isinstance(child, f03.End_If_Stmt):
                self._flush(lines, arm, indent)
            else:
                arm.append(child)
        if not opened:
            raise NoRule("if construct without If_Then_Stmt")
        return lines

    def _flush(self, lines: list[str], arm: list[Any], indent: int) -> None:
        """One arm of a branching construct, as a sequence of its own.

        Through ``sequence`` rather than statement by statement, so a goto
        whose label sits in the same arm forms its region there.
        """
        pad = "    " * indent
        if arm:
            lines.extend(self.sequence(arm, indent + 1))
            arm.clear()
        elif lines and lines[-1].endswith(":"):
            lines.append(f"{pad}    pass")

    # -- DATA ------------------------------------------------------------------

    def data_statement(self, node: Any, indent: int) -> list[str]:
        """``data a, b /1.0, 2.0/``: the initial values, as assignments.

        DATA sits in the specification part and is a *static* initialisation,
        so the assignments belong at the top of the body, before anything can
        read the names. Only literal values and literal subscripts are taken:
        a parameter name here would have to be resolved in an order this
        stage does not track, and a computed subscript is not static.
        """
        pad = "    " * indent
        lines: list[str] = []
        for group in walk(node, f03.Data_Stmt_Set):
            objects = [o for o in group.children[0].children if o is not None]
            # Plain names and integer-literal subscripts pair one-for-one with
            # the values and are emitted below. An implied-do or a section
            # target does not: it stands for a run of elements, so the list has
            # to be flattened before anything can be paired with it.
            direct = True
            for target in objects:
                if isinstance(target, f03.Name):
                    continue
                if isinstance(target, f03.Part_Ref):
                    if any(
                        not isinstance(s, f03.Int_Literal_Constant)
                        for s in self._items(target.children[1])
                    ):
                        direct = False
                    continue
                direct = False
            if not direct:
                lines.extend(
                    self._data_expanded(pad, objects, self._data_values(group.children[1]))
                )
                continue
            values = self._data_values(group.children[1])
            at = 0
            for target in objects:
                indexed = isinstance(target, f03.Part_Ref)
                raw = str(target.children[0] if indexed else target).lower()
                name = self.names.symbol(raw)
                if indexed:
                    if at >= len(values):
                        raise NoRule("DATA has fewer values than objects")
                    where = ", ".join(
                        f"{int(str(s).split('_')[0])} - 1" for s in self._items(target.children[1])
                    )
                    lines.append(f"{pad}{name}[{where}] = {self._data_typed(values[at], raw)}")
                    at += 1
                elif self.semantics.is_array(raw):
                    if len(objects) > 1:
                        raise NoRule("DATA list mixes an array with other objects")
                    remaining = [self._data_typed(v, raw) for v in values[at:]]
                    at = len(values)
                    lines.append(self._data_whole_array(pad, raw, name, remaining))
                else:
                    if at >= len(values):
                        raise NoRule("DATA has fewer values than objects")
                    lines.append(f"{pad}{name} = {self._data_typed(values[at], raw)}")
                    at += 1
        return lines or [f"{pad}pass  # DATA (empty)"]

    def _data_whole_array(self, pad: str, raw: str, name: str, values: list[str]) -> str:
        """``data icb /.../`` for the whole of ``icb``: the values fill it in
        array element order, which is column-major.

        A rank-1 array is one flat run. For rank N, written flat, RRTMG's
        ``icb(nbndlw, 0:2)`` raised ``could not broadcast (48,) into (16, 3)``
        on the first call and, had the counts happened to agree, would have
        filled the transpose of the table. The values are laid out here, at
        translation, as the nested literal NumPy reads row-major -- so the
        emitted line names nothing but the array, exactly as the DATA does.
        (Spelling the shape instead, ``.reshape((NB, 3), order='F')``, read
        a name the Fortran statement does not, and the read/write gate
        refused the block.) An extent the declaration gives as literals is
        taken from it; one extent that is not is what the value count
        leaves, since Fortran requires the two to agree. The dtype is the
        declared one: a DATA'd integer table is an integer table.
        """
        declared = self.semantics.declaration(raw)
        dims = (declared or {}).get("dims") or []
        dtype = allocated_dtype(declared["dtype"]) if declared else "np.float64"
        if len(dims) <= 1:
            return f"{pad}{name}[:] = np.array([{', '.join(values)}], dtype={dtype})"
        extents = self._data_extents(raw, dims, len(values))
        strides = [1]
        for extent in extents[:-1]:
            strides.append(strides[-1] * extent)

        def nested(offset: int, axis: int) -> str:
            if axis == len(extents):
                return values[offset]
            items = [nested(offset + i * strides[axis], axis + 1) for i in range(extents[axis])]
            return f"[{', '.join(items)}]"

        return f"{pad}{name}[...] = np.array({nested(0, 0)}, dtype={dtype})"

    @staticmethod
    def _data_extents(raw: str, dims: list[dict[str, Any]], count: int) -> list[int]:
        """The declared extents of a whole-array DATA object, as integers."""
        extents: list[int | None] = []
        for dim in dims:
            lower = str(dim.get("lb") or "1").strip()
            upper = str(dim.get("ub") or "").strip()
            literal = re.fullmatch(r"-?\d+", lower) and re.fullmatch(r"-?\d+", upper)
            extents.append(int(upper) - int(lower) + 1 if literal else None)
        unknown = [axis for axis, extent in enumerate(extents) if extent is None]
        if len(unknown) > 1:
            raise NoRule(
                f"DATA for {raw!r}: {len(unknown)} extents are not literal; the values "
                "cannot be laid out"
            )
        known = 1
        for extent in extents:
            known *= extent if extent is not None else 1
        if unknown:
            if known == 0 or count % known:
                raise NoRule(f"DATA for {raw!r}: {count} values do not fill the declared shape")
            extents[unknown[0]] = count // known
        found = [extent for extent in extents if extent is not None]
        product = 1
        for extent in found:
            product *= extent
        if product != count:
            raise NoRule(
                f"DATA value count mismatch for {raw!r} ({product} elements, {count} values)"
            )
        return found

    def _data_literal_int(self, node: Any, env: dict[str, int], default: int | None = None) -> int:
        """A DATA bound or subscript, as an integer. Literals and the enclosing
        implied-do's variable only -- anything else is not a static bound."""
        if node is None:
            if default is None:
                raise NoRule("DATA bound missing")
            return default
        if isinstance(node, f03.Int_Literal_Constant):
            return int(str(node).split("_")[0])
        if isinstance(node, f03.Name) and str(node).lower() in env:
            return env[str(node).lower()]
        if isinstance(node, f03.Name):
            # an integer named constant of the scope (CARMA setupckern's
            # ``(data_e(ip, 1), ip=1, NP_DATA)``, ``NP_DATA = 21``): its literal
            declared = self.semantics.declaration(str(node).lower())
            parameters = (
                *self.semantics.subprogram.get("local_parameters", ()),
                *self.semantics.module.get("module_parameters", ()),
            )
            text = str((declared or {}).get("init_expr") or "").strip()
            if (
                declared is not None
                and any(p is declared for p in parameters)
                and str(declared.get("dtype")) in ("int32", "int64")
                and re.fullmatch(r"[+-]?\d+(_\w+)?", text)
            ):
                return int(text.split("_")[0])
        raise NoRule(f"DATA non-literal bound {node}")

    def _data_declared_axis(self, name: str, axis: int) -> tuple[int, int]:
        """The declared ``(lb, ub)`` of one axis of ``name``, for a DATA
        section that leaves an edge implied. Literal bounds only: a
        declaration sized by a parameter is not resolved here."""
        dims = (self.semantics.declaration(name) or {}).get("dims")
        if dims is None or axis >= len(dims):
            raise NoRule(f"DATA section of {name!r}: dims unknown")
        lb = str(dims[axis].get("lb") or "1").strip()
        ub = str(dims[axis].get("ub") or "").strip()
        if not re.fullmatch(r"-?\d+", lb) or not re.fullmatch(r"-?\d+", ub):
            raise NoRule(f"DATA section of {name!r}: declared bounds {lb}:{ub} not literal")
        return int(lb), int(ub)

    def _data_targets(
        self, objects: list[Any], env: dict[str, int] | None = None
    ) -> list[tuple[str, tuple[int, ...] | None]]:
        """A DATA object list flattened to ``(name, one-based index or None)``
        in definition order, expanding implied-dos and literal-bound sections.

        The order is the whole point: DATA pairs its objects with its values
        positionally, and an implied-do stands for as many objects as it has
        iterations.
        """
        env = env or {}
        out: list[tuple[str, tuple[int, ...] | None]] = []
        for target in objects:
            if target is None:
                continue
            if isinstance(target, f03.Name):
                out.append((str(target).lower(), None))
            elif isinstance(target, f03.Part_Ref):
                name = str(target.children[0]).lower()
                expanded: list[list[int]] = [[]]
                for axis, subscript in enumerate(self._items(target.children[1])):
                    if isinstance(subscript, f03.Subscript_Triplet):
                        lower, upper, step = subscript.children
                        # ``data k(:) /.../``: an edge left implied is the
                        # declared bound of that axis, literal in the
                        # declaration or not static at all.
                        declared = (
                            self._data_declared_axis(name, axis)
                            if lower is None or upper is None
                            else (None, None)
                        )
                        low = self._data_literal_int(lower, env, declared[0])
                        high = self._data_literal_int(upper, env, declared[1])
                        by = self._data_literal_int(step, env, 1)
                        values = list(range(low, high + (1 if by > 0 else -1), by))
                    else:
                        values = [self._data_literal_int(subscript, env)]
                    expanded = [[*e, v] for e in expanded for v in values]
                out.extend((name, tuple(e)) for e in expanded)
            elif isinstance(target, f03.Data_Implied_Do):
                inner, variable, lower, upper, step = target.children
                low = self._data_literal_int(lower, env)
                high = self._data_literal_int(upper, env)
                by = self._data_literal_int(step, env, 1)
                name = str(variable).lower()
                for iteration in range(low, high + (1 if by > 0 else -1), by):
                    out.extend(self._data_targets(self._items(inner), {**env, name: iteration}))
            else:
                raise NoRule(f"DATA object {type(target).__name__}: {target}")
        return out

    def _data_expanded(self, pad: str, objects: list[Any], values: list[str]) -> list[str]:
        """Flattened DATA targets, emitted as fills.

        A run that is contiguous in the last dimension becomes one slice
        assignment rather than one statement per element -- which is what a
        400-element lookup table needs to stay readable.
        """
        targets = self._data_targets(objects)
        if len(targets) != len(values):
            raise NoRule(
                f"DATA value count mismatch ({len(targets)} targets, {len(values)} values)"
            )
        values = [self._data_typed(v, t) for (t, _), v in zip(targets, values, strict=True)]

        def origins(name: str, rank: int) -> list[int]:
            dims = (self.semantics.declaration(name) or {}).get("dims")
            if dims is None or len(dims) != rank:
                raise NoRule(f"DATA dims unknown for {name!r}")
            found = []
            for dim in dims:
                text = str(dim.get("lb") or "1")
                if not re.fullmatch(r"-?\d+", text):
                    raise NoRule(f"DATA non-literal lower bound for {name!r}")
                found.append(int(text))
            return found

        lines: list[str] = []
        at = 0
        while at < len(targets):
            name, index = targets[at]
            if index is None:
                raise NoRule("DATA whole-array mixed with indexed")
            end = at + 1
            while end < len(targets):
                following, next_index = targets[end]
                previous = targets[end - 1][1]
                if following != name or next_index is None or previous is None:
                    break
                if next_index[:-1] != index[:-1] or next_index[-1] != previous[-1] + 1:
                    break
                end += 1
            lower = origins(name, len(index))
            leading = ", ".join(str(v - lb) for v, lb in zip(index[:-1], lower[:-1], strict=True))
            start = index[-1] - lower[-1]
            spelled = self.names.symbol(name)
            if end - at == 1:
                where = (leading + ", " if leading else "") + str(start)
                lines.append(f"{pad}{spelled}[{where}] = {values[at]}")
            else:
                where = (leading + ", " if leading else "") + f"{start}:{start + (end - at)}"
                declared = self.semantics.declaration(name)
                dtype = allocated_dtype(declared["dtype"]) if declared else "np.float64"
                lines.append(
                    f"{pad}{spelled}[{where}] = "
                    f"np.array([{', '.join(values[at:end])}], dtype={dtype})"
                )
            at = end
        return lines

    @staticmethod
    def _items(node: Any) -> list[Any]:
        children = getattr(node, "children", None)
        return [c for c in (children if children is not None else [node]) if c is not None]

    def _data_values(self, node: Any) -> list[str]:
        """The value list, flat, with each ``N*value`` repeat written out."""
        values: list[str] = []
        for item in self._items(node):
            if isinstance(item, f03.Data_Stmt_Value):
                repeat_node, value = item.children
                try:
                    repeat = int(str(repeat_node).split("_")[0])
                except (TypeError, ValueError):
                    # A named constant as the count: known to the compiler,
                    # not to this stage, which does not evaluate parameters.
                    # Spelled as the pipeline spells it: the caller already
                    # writes "DATA " in front of the reason, so a reason that
                    # begins with the word again reads "DATA DATA".
                    raise NoRule(f"data_repeat({repeat_node})") from None
                values.extend([self._data_value(value)] * repeat)
            else:
                values.append(self._data_value(item))
        return values

    def _data_value(self, node: Any) -> str:
        """One DATA value. Literals only, signed or not."""
        if isinstance(node, (f03.Real_Literal_Constant, f03.Int_Literal_Constant)):
            return self.names.literal(node)
        if isinstance(node, (f03.Signed_Real_Literal_Constant, f03.Signed_Int_Literal_Constant)):
            text = str(node)
            try:
                return self.names.literal(node)
            except NoRule:
                # The hoisting saw the magnitude; fparser reads the sign as
                # part of the literal only in some positions.
                unsigned = self.names.literals.get(text.lstrip("-+"))
                if unsigned is None:
                    raise
                return f"-{unsigned}" if text.startswith("-") else unsigned
        if isinstance(node, (f03.Hex_Constant, f03.Octal_Constant, f03.Binary_Constant)):
            return boz_value(node)
        raise NoRule(f"DATA value {type(node).__name__}: {node}")

    def _data_typed(self, value: str, raw: str) -> str:
        """A DATA value as the object ``raw`` it initializes takes it.

        A BOZ constant initializes an integer only, with the value whose
        bits it spells at the integer's size (F2018 5.4.3.2, 16.3.3):
        padded with zeros or cut from the left, and read as a two's
        complement pattern, as the processor stores it -- gfortran's
        ``data k/Z'FFFFFFFF'/`` is -1 for a default integer."""
        if not isinstance(value, BozValue):
            return value
        declared = self.semantics.declaration(raw) or {}
        dtype = str(declared.get("dtype"))
        width = re.fullmatch(r"int(\d+)", dtype)
        if width is None:
            raise NoRule(f"BOZ DATA value {value} for {raw!r} of type {dtype}: not an integer")
        size = int(width.group(1))
        bits = value.bits & ((1 << size) - 1)
        return str(bits - (1 << size) if bits >> (size - 1) else bits)

    def _condition(self, node: Any) -> str:
        """An IF's condition. fparser reports it as ``None`` for a construct
        whose test it could not attach; the branch still has to open."""
        rendered = self.expressions.render(node.children[0]) if node.children[0] else ""
        return rendered or "True"

    def _case_construct(self, node: Any, indent: int) -> list[str]:
        pad = "    " * indent
        select = node.children[0]
        selector = self.expressions.render(select.children[0])
        character = self.semantics.is_character(select.children[0])
        lines: list[str] = []
        arm: list[Any] = []
        first = True
        for child in node.children[1:]:
            if isinstance(child, f03.Case_Stmt):
                if not first:
                    self._flush(lines, arm, indent)
                chosen = child.children[0]
                if chosen is None or getattr(chosen, "children", (None,))[0] is None:
                    # `case default` with nothing before it: there is no `if`
                    # for an `else` to attach to.
                    if first:
                        lines.append(f"{pad}if True:  # SELECT CASE default-only")
                        first = False
                    else:
                        lines.append(f"{pad}else:")
                else:
                    # Each item of the value list, rendered whole: walking the
                    # leaves under it read ``case (0, -1)`` as ``0`` and ``1``,
                    # the unary minus being a node above the literal, and the
                    # translation took the wrong branch of a solver switch
                    # (CLM-ml's FluxProfileSolution).
                    value_list = chosen.children[0]
                    items = (
                        list(value_list.children)
                        if hasattr(value_list, "children")
                        else [value_list]
                    )
                    conditions = []
                    for value in items:
                        if isinstance(value, f03.Case_Value_Range):
                            # ``case (lo:hi)``, either end open: the selector
                            # is inside the closed range. Rendering the leaves
                            # read ``1:2`` as the two values 1 and 2 -- right
                            # by accident there, wrong for ``case (1:3)``.
                            # Spelling and refusals follow the pipeline's #44
                            # fix (840c3f2): a character range queues there --
                            # Python's collation is not Fortran's -- and each
                            # comparison keeps its own parentheses.
                            low, high = value.children
                            ends = [e for e in (low, high) if e is not None]
                            if character or any(
                                isinstance(e, f03.Char_Literal_Constant) for e in ends
                            ):
                                raise NoRule("case value range (character)")
                            bounds = []
                            if low is not None:
                                bounds.append(f"({self.expressions.render(low)} <= {selector})")
                            if high is not None:
                                bounds.append(f"({selector} <= {self.expressions.render(high)})")
                            if not bounds:
                                raise NoRule("case value range (unbounded)")
                            conditions.append("(" + " and ".join(bounds) + ")")
                            continue
                        if character or isinstance(value, f03.Char_Literal_Constant):
                            conditions.append(
                                f"_fstr_eq({selector}, {self.expressions.render(value)})"
                            )
                        else:
                            conditions.append(f"({selector} == {self.expressions.render(value)})")
                    keyword = "if" if first else "elif"
                    lines.append(f"{pad}{keyword} {' or '.join(conditions) or 'True'}:")
                    first = False
            elif isinstance(child, f03.End_Select_Stmt):
                self._flush(lines, arm, indent)
            else:
                arm.append(child)
        return lines

    # -- named EXIT and CYCLE -------------------------------------------------

    LOOP_CONSTRUCTS = (
        f03.Block_Nonlabel_Do_Construct,
        f03.Block_Label_Do_Construct,
        f03.Action_Term_Do_Construct,
    )

    @staticmethod
    def construct_name(node: Any) -> str | None:
        """The label a construct was opened with -- ``col:`` of ``col: do ...``.

        fparser hangs it off the *reader line* rather than the statement's
        children, which is why it is easy to translate a whole corpus without
        noticing it is there.
        """
        item = getattr(node, "item", None)
        name = getattr(item, "name", None)
        return str(name).lower() if name else None

    def opening_name(self, node: Any) -> str | None:
        """The construct name of a DO or BLOCK construct node."""
        opener = walk(node, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt, f08.Block_Stmt))
        return self.construct_name(opener[0]) if opener else None

    def exit_stmt(self, node: Any, pad: str) -> list[str]:
        """``EXIT``/``CYCLE``, named or not.

        Unnamed, or naming the loop it already sits in, this is Python's own
        ``break``/``continue``. Naming an *outer* loop it is not: ``break``
        leaves one loop, and the statement means to leave two. The engine
        emitted the bare keyword for every form, so ``cycle col`` from inside
        an inner loop continued the inner one -- a program that still runs,
        still terminates, and is wrong in a way no structural check sees.
        """
        is_exit = isinstance(node, f03.Exit_Stmt)
        keyword = "break" if is_exit else "continue"
        target = node.children[1] if len(node.children) > 1 else None
        if self._in_dispatch():
            statement = "EXIT" if is_exit else "CYCLE"
            raise NoRule(f"{statement} inside a goto dispatch of its loop's body")
        if target is None:
            return [f"{pad}{keyword}"]
        name = str(target).lower()
        crossed_a_loop = False
        for kind, construct in reversed(self.construct_stack):
            if kind == "block":
                if construct != name:
                    continue
                if not is_exit:
                    raise NoRule(f"CYCLE names a BLOCK construct ({name})")
                return [f"{pad}raise _FBlockExit({name!r})"]
            if construct != name:
                crossed_a_loop = True
                continue
            if not crossed_a_loop:
                # The loop it names is the one it is in: plain, and this is
                # the overwhelmingly common case -- a named loop with an
                # unnamed body reads better and costs nothing.
                return [f"{pad}{keyword}"]
            raiser = "_FLoopExit" if is_exit else "_FLoopCycle"
            return [f"{pad}raise {raiser}({name!r})"]
        raise NoRule(f"{keyword.upper()} names {name!r}, which encloses nothing here")

    def _cross_loop_targets(self, node: Any, name: str | None) -> tuple[bool, bool]:
        """Whether anything under a *nested* loop leaves or cycles ``name``.

        Only those need a catcher. A named loop whose EXITs all sit in its own
        body emits exactly what it emitted before, so a corpus that never
        crosses a loop boundary is byte-identical either way.
        """
        if not name:
            return False, False
        inner = [c for c in walk(node, self.LOOP_CONSTRUCTS) if c is not node]
        if not inner:
            return False, False
        exits = cycles = False
        for stmt in walk(node, (f03.Exit_Stmt, f03.Cycle_Stmt)):
            target = stmt.children[1] if len(stmt.children) > 1 else None
            if target is None or str(target).lower() != name:
                continue
            if not any(any(s is stmt for s in walk(loop, type(stmt))) for loop in inner):
                continue
            if isinstance(stmt, f03.Exit_Stmt):
                exits = True
            else:
                cycles = True
        return exits, cycles

    def _do_construct(self, node: Any, indent: int) -> list[str]:
        """A DO construct, with catchers for whatever crosses it.

        An EXIT that names this loop from inside a nested one wraps the whole
        loop, so the loop is what is left; a CYCLE wraps the *body*, so the
        header runs again. Both re-raise a name that is not this loop's,
        which is what lets them nest. Neither is emitted unless something
        actually crosses a loop boundary to reach this one.
        """
        name = self.opening_name(node)
        self.construct_stack.append(("do", name))
        try:
            exits, cycles = self._cross_loop_targets(node, name)
            cycle_name = name if cycles else None
            if not exits and not cycles and self.lane_nests and self.lane_nest_target:
                lanes = lane_nest(self, node, indent)
                if lanes is not None:
                    return lanes
            if not exits:
                return self._do_construct_inner(node, indent, cycle_name)
            pad = "    " * indent
            return [
                f"{pad}try:  # exit {name}",
                *self._do_construct_inner(node, indent + 1, cycle_name),
                f"{pad}except _FLoopExit as _le:",
                f"{pad}    if _le.args[0] != {name!r}:",
                f"{pad}        raise",
            ]
        finally:
            self.construct_stack.pop()

    def _do_construct_inner(
        self, node: Any, indent: int, cycle_name: str | None = None
    ) -> list[str]:
        pad = "    " * indent
        do_statement = walk(node, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt))[0]
        if not walk(do_statement, f03.Loop_Control):
            # `do` with no control at all: an unbounded loop something inside
            # leaves, which in Fortran is an EXIT or a goto past the END DO.
            return [f"{pad}while True:", *self._loop_body(node, indent, cycle_name)]
        control = walk(do_statement, f03.Loop_Control)
        if not control:
            raise NoRule("do while / infinite do")
        # Loop_Control children: (while-condition, (variable, [lo, hi, step]), ...)
        if control[0].children[0] is not None:
            lines = [f"{pad}while {self.expressions.render(control[0].children[0])}:"]
            body = []
            for child in node.children:
                if isinstance(child, (f03.Nonlabel_Do_Stmt, f03.End_Do_Stmt)):
                    continue
                body.extend(self.render(child, indent + 1))
            lines.extend(self._caught_cycle(body or [f"{pad}    pass"], indent, cycle_name))
            return lines
        if control[0].children[1] is None:
            raise NoRule("do with a loop control that is neither a count nor a condition")
        variable, bounds = control[0].children[1]
        bounds = list(bounds)
        low = self.expressions.render(bounds[0])
        high = self.expressions.render(bounds[1])
        step = self.expressions.render(bounds[2]) if len(bounds) > 2 else None
        name = pysafe(str(variable).lower())
        # Fortran leaves the index one step past the last iteration when the
        # loop runs to completion (and at its start value when it never
        # runs); Python leaves it at the last iteration. Where the body
        # reads the index afterwards -- ``do j=1,n; if (...) exit; end do;
        # k = j-1``, hfti's pseudorank -- the loop gets an ``else`` that sets
        # the completion value. The bounds are evaluated once, at entry: a
        # body that writes a name they use gets them held in temporaries.
        hoisted: list[str] = []
        # The step's spelling decides the range's stop edge below, so it is
        # judged as written even when its value is held in a temporary.
        spelled_step = step
        if id(node) in self.index_read_after:
            written = self._written_in_body(node)
            if any(str(n).lower() in written for b in bounds for n in walk(b, f03.Name)):
                held = {"lo": low, "hi": high, "st": step}
                for key, text in held.items():
                    if text is not None:
                        hoisted.append(f"{pad}_do{key}_{name} = {text}")
                low, high = f"_dolo_{name}", f"_dohi_{name}"
                step = f"_dost_{name}" if step is not None else None
            # One unified completion, whatever the step: the trip count times
            # the step, past the low bound. ``increment`` is the step or 1, so
            # a unit-step loop is ``(low) + max(0, high - low + 1) * (1)`` --
            # the same ``max(0, ...)`` form as a stepped one, never negative.
            increment = step if step is not None else "1"
            trips = f"max(0, (({high}) - ({low}) + ({increment})) // ({increment}))"
            completion = f"({low}) + {trips} * ({increment})"
            tail = [f"{pad}else:", f"{pad}    {name} = {completion}"]
        else:
            tail = []
        lane, lane_variant = self.expressions.lane, self.expressions.lane_variant
        if (
            step is None
            and self.vectorized_lines is not None
            and node_span(do_statement)[0] in self.vectorized_lines
        ):
            # a loop the compiler vectorized: each iteration's position in
            # its vectors, for the real(4) intrinsics of the body; what the
            # body changes decides which of them invariant motion hoists
            self.expressions.lane = (name, low, high)
            self.expressions.lane_variant = _loop_variant_names(node, do_statement)
        elif self.vectorized_lines is not None:
            self.expressions.lane = None
        if step is None:
            head = f"{pad}for {name} in range({low}, {high} + 1):"
        else:
            text = (spelled_step or step).lstrip("(").lstrip()
            if text.startswith("-") and not any(c.isalpha() or c == "_" for c in text[1:2]):
                # A literal negative step: the stop edge is known at compile time.
                head = f"{pad}for {name} in range({low}, {high} - 1, {step}):"
            elif re.fullmatch(r"-?\d+", text):
                sign = "-" if text.startswith("-") else "+"
                head = f"{pad}for {name} in range({low}, {high} {sign} 1, {step}):"
            else:
                # A variable step: the direction, and so the stop edge, is
                # only known at run time -- and so is a zero step, which the
                # processor traps on (``_f_do_step``) where ``range`` raises.
                taken = f"_f_do_step({step})" if self.zero_step_trap else step
                head = (
                    f"{pad}for {name} in range({low}, "
                    f"({high}) + (1 if ({step}) > 0 else -1), {taken}):"
                )
        try:
            body = self._loop_body(node, indent, cycle_name)
        finally:
            self.expressions.lane = lane
            self.expressions.lane_variant = lane_variant
        return [*hoisted, head, *body, *tail]

    @staticmethod
    def _written_in_body(node: Any) -> set[str]:
        """Names a DO body may assign: assignment targets and call actuals."""
        written: set[str] = set()
        for child in node.children:
            if isinstance(child, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt, f03.End_Do_Stmt)):
                continue
            for statement in walk(child, f03.Assignment_Stmt):
                target = statement.children[0]
                base = (
                    target
                    if isinstance(target, f03.Name)
                    else next(iter(walk(target, f03.Name)), None)
                )
                if base is not None:
                    written.add(str(base).lower())
            for call in walk(child, f03.Call_Stmt):
                written.update(str(n).lower() for n in walk(call, f03.Name))
        return written

    def _caught_cycle(self, body: list[str], indent: int, cycle_name: str | None) -> list[str]:
        """A loop body, wrapped so a CYCLE naming *this* loop reaches its header."""
        if not cycle_name:
            return body
        pad = "    " * (indent + 1)
        return [
            f"{pad}try:",
            *(f"    {line}" for line in body),
            f"{pad}except _FLoopCycle as _lc:",
            f"{pad}    if _lc.args[0] != {cycle_name!r}:",
            f"{pad}        raise",
        ]

    def _loop_body(self, node: Any, indent: int, cycle_name: str | None = None) -> list[str]:
        """The statements between the DO and its END DO, at one more indent."""
        pad = "    " * indent
        # Every do pushes something, label or None: a goto from deeper than
        # this loop's own body must not break the wrong loop, and a None on
        # top is what stops it.
        self.active_labels.append(self.exit_labels.get(id(node)))
        # `do 100 i = ...` / `100 continue`: a goto to that terminator from
        # inside the body is a cycle, not an exit. From a loop nested in the
        # body it is not Python's ``continue`` either -- that would cycle
        # the inner loop -- so the terminator then stays in the body as the
        # labelled statement it is, and ``sequence`` closes a region on it
        # that any depth can reach.
        terminator = node.children[-1] if node.children else None
        cycle_label = (
            self.label(terminator)
            if walk(node, f03.Label_Do_Stmt) and isinstance(terminator, f03.Continue_Stmt)
            else None
        )
        keep_terminator = False
        if cycle_label:
            nested = [
                jump
                for inner_loop in walk(node, self.LOOP_CONSTRUCTS)
                if inner_loop is not node
                for jump in walk(
                    inner_loop,
                    (f03.Goto_Stmt, f03.Computed_Goto_Stmt, f03.Arithmetic_If_Stmt),
                )
            ]
            keep_terminator = any(cycle_label in goto_targets(jump) for jump in nested)
        if cycle_label and not keep_terminator:
            self.active_labels.append(("cycle", cycle_label))
        else:
            cycle_label = None
        inner = []
        started = False
        for child in node.children:
            if isinstance(child, (f03.Nonlabel_Do_Stmt, f03.Label_Do_Stmt)):
                started = True
                continue
            if isinstance(child, f03.End_Do_Stmt):
                break
            if (
                isinstance(child, f03.Continue_Stmt)
                and node.children
                and child is node.children[-1]
                and not keep_terminator
            ):
                continue  # a labeled do's own `NNN continue` terminator
            if started:
                inner.append(child)
        try:
            body = self.sequence(inner, indent + 1)
        finally:
            if cycle_label:
                self.active_labels.pop()
            self.active_labels.pop()
        return self._caught_cycle(body or [f"{pad}    pass"], indent, cycle_name)

    def _associate(self, node: Any, indent: int) -> list[str]:
        """``associate (a => expr)``: the name is bound once, then read.

        A plain assignment is right for the reads and for writes through a
        whole-array or component target, which is what the physics corpora use it
        for -- the body sees the same object, a NumPy view or the structure
        itself. It is *not* right for a scalar variable written through the
        association: Fortran's ``t`` is another name for ``x``, so ``t = t +
        1`` stores to ``x``, and the local ``t = x`` it was bound as was
        rebound instead, leaving ``x`` as it was (FNP-D0015). Such a name is
        spelled as its selector for the body's duration and bound to nothing
        (``written_through`` decides where, for this and for the read/write
        sets). A write the translation still cannot carry to the selector --
        through the name of an expression, which Fortran does not allow
        either, of an element whose subscripts the body changes, or a
        whole-array store that would rebind a view -- is refused, as is a
        body that writes a scalar variable its snapshot would then disagree
        with.
        """
        pad = "    " * indent
        lines = []
        inherited: dict[str, Any] = {}
        aliased: dict[str, Any] = {}
        body_nodes = [
            child
            for child in node.children
            if not isinstance(child, (f03.Associate_Stmt, f03.End_Associate_Stmt))
        ]
        through = written_through(node, self.semantics)
        written = written_names(body_nodes)
        spelled: dict[str, str] = {}
        # A name the construct never uses (MARBL's ``POC =>
        # marbl_particulate_share%POC`` in marbl_ciso_interior_tendency_compute)
        # is not bound: its selector is no read, as the flat planner has it, and
        # evaluating it would reach a component nothing carries. A name inside
        # a component path after ``%`` is the component, not a use; anything
        # else -- a nested selector included -- is.
        used = names_used(node)
        for association in walk(node.children[0], f03.Association):
            alias, _, selector = association.children
            lowered = str(alias).lower()
            if lowered not in used:
                continue
            if lowered in through:
                spelled[lowered] = self.expressions.render(selector)
                aliased[lowered] = selector
                continue
            self._refuse_lost_association(lowered, selector, body_nodes, written)
            name = pysafe(lowered)
            lines.append(f"{pad}{name} = {self.expressions.render(selector)}")
            dims = self.expressions.selector_dims(selector)
            if dims:
                inherited[str(alias).lower()] = dims
            aliased[str(alias).lower()] = selector
        # The alias subscripts like its selector for the body's duration: a
        # component allocated from zero keeps its zero through the alias --
        # and is typed like it, so ``alias%method(...)`` resolves.
        bounds = self.expressions.allocated_bounds
        previous = {name: bounds.get(name) for name in inherited}
        bounds.update(inherited)
        aliases = self.semantics.aliases
        shadowed = {name: aliases.get(name) for name in aliased}
        aliases.update(aliased)
        associations = self.names.associations
        respelled = {name: associations.get(name) for name in spelled}
        associations.update(spelled)
        try:
            body = [line for child in body_nodes for line in self.render(child, indent)]
        finally:
            for name, before in previous.items():
                if before is None:
                    bounds.pop(name, None)
                else:
                    bounds[name] = before
            for name, before in shadowed.items():
                if before is None:
                    aliases.pop(name, None)
                else:
                    aliases[name] = before
            for name, outer in respelled.items():
                if outer is None:
                    associations.pop(name, None)
                else:
                    associations[name] = outer
        return lines + (body or [f"{pad}pass"])

    def _selects_a_view(self, selector: Any) -> bool:
        """Whether an ASSOCIATE selector is an array the name views."""
        if not isinstance(selector, (f03.Name, f03.Part_Ref, f03.Data_Ref)):
            return False
        subscripts = [
            item
            for part in [selector, *walk(selector, f03.Part_Ref)]
            if isinstance(part, f03.Part_Ref)
            for item in getattr(part.children[1], "children", ())
            if not isinstance(item, f03.Subscript_Triplet)
        ]
        try:  # a vector subscript selects a copy, not a view
            vector = any(self.semantics.rank(item) for item in subscripts)
        except Unanalyzable:
            return False
        return not vector and self._is_array_designator(selector)

    def _refuse_lost_association(
        self, alias: str, selector: Any, body: list[Any], written: set[str]
    ) -> None:
        """Refuse an association bound as a local that the body's writes
        would make disagree with its selector.

        Two ways that happens once ``written_through`` has respelled what it
        can. A store to the bare name rebinds the local -- whether the
        selector is an expression, which Fortran does not let be defined
        through its name at all, a component whose shape this cannot read, or
        an array whose view the store would replace. And a scalar variable
        the body changes, through the name or around it, while a subscript
        of the selector changes too, has no one spelling that is the element
        Fortran associated.
        """
        if (alias in written or _base_name(selector) in written) and scalar_variable(
            selector, self.semantics
        ):
            raise NoRule(
                f"ASSOCIATE name {alias} selects {selector}, whose subscripts the body changes"
            )
        # An array selector that is a NumPy view -- a whole array or component,
        # a section without a vector subscript -- is filled through the name
        # (``target``'s ``[...]``), as Fortran fills it.
        if not self._selects_a_view(selector) and any(
            isinstance(a.children[0], f03.Name) and str(a.children[0]).lower() == alias
            for statement in body
            for a in walk(statement, f03.Assignment_Stmt)
        ):
            raise NoRule(
                f"assignment to ASSOCIATE name {alias}, whose selector {selector} is not a "
                "scalar variable the store can be carried to"
            )
        # An internal WRITE to the name is the same store; one to an integer
        # is to a unit number, a log that stores nothing.
        if not self.semantics.is_integer(selector) and any(
            isinstance(unit, f03.Name) and str(unit).lower() == alias
            for statement in body
            for unit in (_write_unit(w) for w in walk(statement, f03.Write_Stmt))
        ):
            raise NoRule(
                f"WRITE to ASSOCIATE name {alias}, whose selector {selector} is not a "
                "scalar variable the store can be carried to"
            )

    def _block(self, node: Any, indent: int) -> list[str]:
        """``block ... end block``: its declarations, then its statements.

        The declarations become zero-initialised locals at the enclosing
        indent rather than a scope of their own. Python has no block scope, so
        a name declared here and also declared outside would collide -- which
        is a refusal the frontend's own local table would have to raise, and
        no source in the corpus does it.
        """
        pad = "    " * indent
        name = self.opening_name(node)
        # An ``EXIT`` naming this block has no Python construct to leave --
        # the body is inlined at the enclosing indent, so ``break`` would
        # bind to whatever loop happens to be outside it. The catcher is
        # emitted only when something actually names this block.
        exited = bool(name) and any(
            len(stmt.children) > 1
            and stmt.children[1] is not None
            and str(stmt.children[1]).lower() == name
            for stmt in walk(node, f03.Exit_Stmt)
        )
        body_indent = indent + 1 if exited else indent
        body_pad = "    " * body_indent
        self.construct_stack.append(("block", name))
        try:
            lines: list[str] = []
            for child in node.children:
                if isinstance(child, (f08.Block_Stmt, f08.End_Block_Stmt)):
                    continue
                if isinstance(child, f03.Specification_Part):
                    for declaration in walk(child, f03.Type_Declaration_Stmt):
                        lines.extend(self._block_declaration(declaration, body_pad))
                    continue
                lines.extend(self.render(child, body_indent))
        finally:
            self.construct_stack.pop()
        body = lines or [f"{body_pad}pass"]
        if not exited:
            return body
        return [
            f"{pad}try:  # exit {name}",
            *body,
            f"{pad}except _FBlockExit as _be:",
            f"{pad}    if _be.args[0] != {name!r}:",
            f"{pad}        raise",
        ]

    def _block_declaration(self, declaration: Any, pad: str) -> list[str]:
        """One declaration inside a BLOCK, as a zero-initialised local."""
        spelled = str(declaration.children[0]).upper()
        initial = "0"
        if "LOGICAL" in spelled:
            initial = "False"
        elif "CHARACTER" in spelled:
            initial = "''"
        elif "INTEGER" not in spelled:
            initial = "0.0"
        lines = []
        for entity in walk(declaration, f03.Entity_Decl):
            name = pysafe(str(entity.children[0]).lower())
            value = initial
            for child in entity.children:
                if isinstance(child, f03.Initialization):
                    value = self.expressions.render(child.children[1])
            if walk(entity, f03.Explicit_Shape_Spec_List):
                raise NoRule(f"array {name!r} declared inside a BLOCK")
            lines.append(f"{pad}{name} = {value}")
        return lines

    # -- calls ----------------------------------------------------------------

    def _procedure_dummy_interface(self, name: str) -> dict[str, Any] | None:
        """The interface record a call through dummy ``name`` binds against."""
        dummy = next(
            (a for a in self.semantics.subprogram["args"] if a["name"].lower() == name), None
        )
        if dummy is None:
            return None
        declared = self.semantics.declaration(name) or {}
        is_procedure = (
            dummy.get("dtype") in ("PROCEDURE", "UNDECLARED")
            or bool(declared.get("procedure"))
            or (not dummy.get("dims") and dummy.get("dtype") != "str")
        )
        if not is_procedure:
            return None
        interface = (self.semantics.module.get("interfaces") or {}).get(name)
        if interface is None:
            return None
        return {**interface, "name": name}

    def _bound(
        self, obj: Any, method: str, items: list[Any]
    ) -> tuple[str, dict[str, Any] | None, str, tuple[int | None, Any]]:
        """``obj%method(items)`` -> the procedure's name, its record, the
        alias prefix a sibling's is called through, and ``(pass_index,
        obj)`` for the argument binding.

        The type's module decides where the procedure is: this module's own
        is called bare, a translated sibling's through its alias. A record
        of ``None`` says the procedure is one this unit imports from a
        stubbed module, which the caller spells as the raise such a call
        gets; a binding that resolves to nothing reachable is refused, since
        a call to a name nothing defines is not a translation.
        """
        try:
            bound = self.semantics.bound_call(obj, method, items)
        except Unanalyzable as why:
            raise NoRule(str(why)) from None
        here = str(self.semantics.module.get("module", "")).lower()
        record = bound.record
        if bound.module == here:
            own = next(
                (s for s in self.semantics.module["subprograms"] if s["name"] == bound.name),
                None,
            )
            if own is None:
                raise NoRule(
                    f"type-bound call {obj}%{method}: {bound.name} is bound on type "
                    f"{bound.via!r} but this module defines no such procedure"
                )
            self._note_dispatch(obj, method, bound)
            return bound.name, own, "", (bound.pass_index, obj)
        remote = self.expressions.remotes.get(bound.name)
        if remote is not None:
            record = self.semantics.procedures.get(remote.name, record)
            if record is None:
                raise NoRule(
                    f"type-bound call {obj}%{method}: {bound.name} of module "
                    f"{bound.module!r} has no interface record here"
                )
            self._note_dispatch(obj, method, bound)
            return bound.name, record, remote.alias + ".", (bound.pass_index, obj)
        if bound.name in self.stub_procedures:
            return bound.name, None, "", (bound.pass_index, obj)
        raise NoRule(
            f"type-bound call {obj}%{method}: {bound.name} of module {bound.module!r} "
            "is not translated here"
        )

    def _note_dispatch(self, obj: Any, method: str, bound: Any) -> None:
        """Record a binding resolved on a ``class(...)`` object: the declared
        type's implementation was chosen, which is what the gate then judges
        (``notes["dispatch"]``). A ``type(...)`` object has no other choice
        and is not recorded."""
        declared = self.semantics.declared_class_of(obj)
        if declared is None:
            return
        self.dispatch.setdefault(
            f"{str(obj).lower()}%{method}",
            f"{bound.module}.{bound.name} (declared type {declared}"
            + (f", binding of {bound.via}" if bound.via != declared else "")
            + ")",
        )

    def _call(self, node: Any, indent: int, result: Any = None) -> list[str]:
        """A CALL statement -- or, with ``result``, an assignment whose
        right-hand side is a reference to a function that hands OUT/INOUT
        dummies back beside its result (``function_outputs``): ``result`` is
        the assignment's target, unpacked first, the dummies after it."""
        pad = "    " * indent
        reference = self._binding_reference(node)
        if reference is not None:
            obj, method, items = reference
        else:
            items = list(node.children[1].children) if node.children[1] is not None else []
        designator = node.children[0]
        passed: tuple[int | None, Any] | None = None
        if reference is not None:
            # ``call obj%method(...)``: a call to the module procedure the
            # object's declared type binds under ``method``, with the object
            # as the passed-object dummy (``Semantics.bound_call``). A
            # framework stub answers first, as for any other call.
            stub = self.stubs.get(f"{str(obj).lower()}.{method}")
            if stub is not None:
                self._note_dropped_reads(items)
                return [f"{pad}{stub}  # {obj}%{method} (infra stub)"]
            name, record, prefix, passed = self._bound(obj, method, items)
            callee = ""
            if record is None:
                # The binding's procedure is one the unit imports from a
                # stubbed module: the same raise a direct call to it gets,
                # and the branch around it stays.
                reason = f"{name}: procedure of a stubbed module, not ported"
                self.not_ported.add(name)
                return [f"{pad}raise NotImplementedError({reason!r})"]
        else:
            name = str(designator).lower()
            transform = self.call_transforms.get(name)
            if transform is not None:
                # A call whose meaning is a framework's: answered by the package
                # that knows the framework, before anything here is consulted.
                return list(
                    transform(
                        CallSite(
                            name=name,
                            indent=indent,
                            actuals=tuple(items),
                            keywords={
                                str(a.children[0]).lower(): a.children[1]
                                for a in items
                                if isinstance(a, f03.Actual_Arg_Spec)
                            },
                            render=self.expressions.render,
                            holds_handle=self.expressions.handles.add,
                        )
                    )
                )
            if name == "move_alloc":
                # `move_alloc(from, to)`: the array changes hands and the source
                # becomes unallocated, which is what `allocated()` mirrors.
                moved = [self.expressions.render(CallSite.bare(item)) for item in items]
                if len(moved) >= 2:
                    return [
                        f"{pad}{moved[1]} = {moved[0]}  # move_alloc",
                        f"{pad}{moved[0]} = None",
                    ]
            # A framework call with a stub is the stub, before anything else is
            # asked -- the pipeline consults its INFRA_STUBS ahead of generics,
            # companions and externals alike.
            stub = self.stubs.get(name)
            if stub is not None:
                self._note_dropped_reads(items)
                return [f"{pad}{stub}  # {name} (infra stub)"]
            if name in self.semantics.generics:
                name = self.semantics.dispatch(name, items)
            record = self.semantics.procedures.get(name)
            declared_here = (self.semantics.module.get("interfaces") or {}).values()
            if (
                record is not None
                and record not in self.semantics.module["subprograms"]
                and not any(record is declared for declared in declared_here)
            ):
                record = None  # a companion's; resolved below through remotes
            prefix = ""
            if record is None and name in self.semantics.companion_generics:
                name = self.semantics.dispatch(name, items)
                record = self.semantics.procedures.get(name)
                prefix = self.expressions.remotes[name].alias + "."
            elif record is None and name in self.expressions.remotes:
                remote = self.expressions.remotes[name]
                record = self.semantics.procedures.get(remote.name)
                name, prefix = remote.name, remote.alias + "."
            callee = ""
            if record is None:
                # A dummy procedure argument: the thing to call arrived as an
                # argument, and its abstract interface says what calling it
                # means. Bound like any other callee, but spelled with the
                # argument's own name -- ``fcn(...)``, the parameter -- rather
                # than with the interface's.
                interface = self.semantics.dummy_procedure(name)
                if interface is not None and interface["kind"] == "subroutine":
                    record, callee = interface, pysafe(name)
            if record is None:
                # A call through a procedure dummy, bound against the explicit
                # interface of the same name: ``external :: func`` in a solver,
                # ``call func(p, x, val)`` in its loop. The dummy is the Python
                # callable the caller passed; the interface says which actuals
                # come back.
                record = self._procedure_dummy_interface(name)
            if record is None and self.mpi_ranks == 1 and name in MPI_ONE_RANK:
                return self._mpi_one_rank(name, items, pad)
            if record is None:
                external = self.externals.get(name)
                if external and external.get("kind") == "subroutine":
                    return self._external_call(name, external, node, pad)
                if name == "system_clock":
                    return self._system_clock(items, pad)
                if name == "cpu_time":
                    return self._cpu_time(items, pad)
                if name in SYSTEM_SUBROUTINES:
                    return self._system_call(node, name, pad)
                if name in intrinsics.SUBROUTINE:
                    # Not an external -- the standard defines it, and every one of
                    # them writes an argument, so the ``pass`` the pipeline emits
                    # would drop a write. Refused under its own name so the work
                    # list says "the engine does not know this intrinsic" rather
                    # than "this tree is missing a library".
                    raise NoRule(f"intrinsic subroutine {name!r} has no rule")
                if name in self.stub_noops and self.log_writes and name in self.stub_loggers:
                    # The same subroutine when it writes a record to a unit
                    # (CISM's ``write_log`` into the model log): the line is
                    # the benchmark's output, which a hosted translation
                    # keeps. The call goes through the stand-in by name; the
                    # bridge binds that name to the compiled subroutine.
                    return self._stub_log_call(name, items, pad)
                if name in self.stub_noops:
                    # A subroutine of a stubbed module whose every dummy is
                    # intent(in), by the module's own record (CISM's
                    # ``write_log``): it reads what it is handed and writes
                    # nothing the caller sees, so doing nothing is its honest
                    # stand-in. The actuals are dropped reads for the read/write
                    # check, as for any statement stub.
                    self._note_dropped_reads(items)
                    self.stub_noop_calls.add(name)
                    return [f"{pad}pass  # {name}: subroutine of a stub module, reads only (no-op)"]
                if name in PROCESS_CALLS:
                    return self._process_call(name, items, pad)
                if name in self.stub_procedures:
                    # A procedure of a stubbed module that no statement stub
                    # answers (CLUBB's lapack_band_solvex: the LAPACK path the
                    # run does not take; a subroutine that writes an argument).
                    # A raise on the statement keeps the branch around it --
                    # deferring the block dropped the ``if ( method == lapack )``
                    # with it, and the candidate raised on the path the run
                    # *does* take.
                    reason = f"{name}: procedure of a stubbed module, not ported"
                    self.not_ported.add(name)
                    return [f"{pad}raise NotImplementedError({reason!r})"]
                if name in references.SUPPORTED:
                    # ``call dgbsv(...)`` with the name declared nowhere (ELM's
                    # BandDiagonalMod): an implicit external, resolved at link
                    # time. recast's reference implementation stands in -- the
                    # module emits it (``modules._reference_externals``) and the
                    # reference build compiles its Fortran twin -- and the call
                    # binds against LAPACK's argument list the way a call through
                    # an interface block without intents does: a bare call, the
                    # arrays updated in place.
                    record = references.interface(name)
            if record is None and self.compiled_externals and not items:
                # No actuals: nothing crosses but the call, and the program
                # links the subroutine the tree leaves out.
                return [f"{pad}_f_external_call({name!r})"]
            if record is None and self.compiled_externals:
                # Actuals, and no interface: a library routine the program
                # links (CARMA's ``call ZGESV(...)``), every actual by address.
                # One the bridge cannot carry is refused where it stands: in
                # a construct only its own path raises (CISM's ``if
                # (model%options%gthf == GTHF_COMPUTE) call calc_lithot(model)``
                # under glissade_tstep, never taken in halfar).
                try:
                    return self._compiled_external_call(name, items, pad)
                except NoRule as refusal:
                    return self._deferred_in_place(node, str(refusal), pad)
            if record is None:
                raise NoRule(f"call to external subroutine {name!r}")

        # Bind actuals to formals BY NAME for keyword arguments: Fortran
        # allows any trailing mix once a keyword appears.
        formal_names = [a["name"] for a in record["args"]]
        actuals: list[Any] = [None] * len(formal_names)
        # A type-bound call's object takes the passed-object dummy; the
        # spelled actuals take the formals around it, in order.
        open_slots = [at for at in range(len(formal_names)) if passed is None or at != passed[0]]
        if passed is not None and passed[0] is not None:
            actuals[passed[0]] = passed[1]
        position = 0
        for item in items:
            # A keyword actual of a function reference fparser read as a
            # structure constructor is a Component_Spec: the same keyword.
            if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
                keyword = str(item.children[0]).lower()
                if keyword not in formal_names:
                    raise NoRule(f"unknown keyword {keyword} in call {name}")
                actuals[formal_names.index(keyword)] = item.children[1]
            else:
                if position >= len(open_slots):
                    # A real mismatch names every entity the call could
                    # have meant: a same-named procedure in a sibling
                    # module is the usual reason the bound one is wrong.
                    elsewhere = self.semantics.also_defined_in(name)
                    bound_in = (self.semantics.procedure_origins.get(name) or ["?"])[0]
                    raise NoRule(
                        f"more actuals ({len(items)}) than "
                        f"formals ({len(open_slots)}) in call {name}"
                        + (
                            f" (bound to {bound_in}'s; also defined in {', '.join(elsewhere)})"
                            if elsewhere
                            else ""
                        )
                    )
                actuals[open_slots[position]] = item
                position += 1

        # Formal name -> rendered actual: sequence-association reshapes need
        # the callee's dimension names resolved to caller expressions.
        substitutions = self.expressions.substitutions(record, actuals)

        inputs: list[str] = []
        outputs: list[str] = []
        # Output positions whose actual is sequence-associated: what the
        # callee returns has the callee's shape, and the caller's memory is a
        # flat window onto it, so the value is laid out in Fortran's order
        # before it is copied back.
        flattened: set[int] = set()
        # Output positions stored into a CHARACTER variable of the caller's
        # that what comes back has to be fitted to (``_returned_length``).
        fits: dict[int, str] = {}
        for formal, actual in zip(record["args"], actuals, strict=True):
            if actual is None:  # an unsupplied optional
                if not formal["optional"]:
                    raise NoRule(f"missing required actual {formal['name']}")
                if self.is_optional_output(formal) or formal["intent"] == "INOUT":
                    # The return tuple has fixed length: the callee returns
                    # every OUT and INOUT dummy, optional ones included, so
                    # an absent optional INOUT (CLUBB's ``wpxp_cl_num`` on
                    # the passive-scalar call) has a slot to skip too.
                    outputs.append("_")
                continue
            if self.is_optional_output(formal):
                inputs.append(f"want_{formal['name']}={self._presence(actual)}")
            passes = formal["intent"] in ("IN", "INOUT", "UNKNOWN") or bool(
                formal.get("buffer") and self.buffer_out_arrays
            )
            if passes and not self.is_optional_output(formal):
                # A buffer formal is a parameter of the callee as well as one
                # of its returns: the callee writes into the storage this
                # caller owns, so the actual has to be passed in too.
                inputs.append(self._input_argument(formal, actual, substitutions, inputs))
            if record.get("bind_c") and formal["intent"] == "UNKNOWN" and not formal.get("value"):
                # A C routine's dummy declared without INTENT (QE's ``beefx(r, g,
                # e, dr, dg, addlda)``): it may define it, and there is no body to
                # say it does not, so a definable actual comes back as for INOUT
                # (F2018 8.5.10). An expression the routine may not define takes
                # the placeholder: the stand-in hands every such dummy back.
                if self._definable(actual):
                    outputs.append(self._output_target(formal, actual, substitutions)[0])
                else:
                    outputs.append("_")
                continue
            if formal["intent"] in ("OUT", "INOUT"):
                target, flat = self._output_target(formal, actual, substitutions)
                if flat:
                    flattened.add(len(outputs))
                length = self._returned_length(formal, actual)
                if length is not None and not flat and "[...]" not in target and "{}" not in target:
                    fits[len(outputs)] = length
                outputs.append(target)

        elemental = any("ELEMENTAL" in str(p).upper() for p in (record.get("prefixes") or []))
        broadcasts = False
        if elemental:
            for actual in actuals:
                if actual is None:
                    continue
                try:
                    if self.semantics.rank(actual) > 0:
                        broadcasts = True
                        break
                except REFUSED:
                    pass
        # Host association: an internal callee takes the host variables it
        # touches as extra trailing actuals, and hands back the ones it
        # changes after its declared outputs (``Statements.returned_value``).
        # A bare name as the target, an array included: the callee mutated
        # the caller's array in place and returns that same object, or
        # rebound its parameter to a new one, and rebinding here is right
        # either way.
        for host_var in record.get("host_vars") or ():
            inputs.append(self.names.symbol(host_var))
        for host_var in record.get("host_writes") or ():
            outputs.append(self.names.symbol(host_var))
        if result is not None:
            if record.get("host_writes"):
                raise NoRule(
                    f"internal function {name} writes host variable(s) "
                    f"{', '.join(record['host_writes'])}, which a function reference "
                    "cannot carry back"
                )
            # The result comes first in the callee's tuple; the outputs
            # bound above follow it, so their positions move up by one.
            outputs.insert(0, result if isinstance(result, str) else self.target(result))
            flattened = {position + 1 for position in flattened}
            fits = {position + 1: length for position, length in fits.items()}
            # A scalar result is stored as ``result = f(...)`` is anywhere
            # else: fitted to the target's length (``fitted``).
            length = self._spelled_length(fitted_length(result, node, self.semantics), result)
            if length is not None and scalar_variable(result, self.semantics):
                fits[0] = length
        # Python takes no positional argument after a keyword one, and
        # Fortran's optionals can leave a gap anywhere in the list.
        inputs = [a for a in inputs if "=" not in a] + [a for a in inputs if "=" in a]
        target = f"{prefix}{callee or pysafe(emit_name(record))}"
        if broadcasts:
            call = f"_f_ecall({target}, {', '.join(inputs)})"
        else:
            call = f"{target}({', '.join(inputs)})"
        if outputs:
            # A whole-array OUT actual is copied into the caller's buffer by
            # the runtime rather than assigned through ``[...]``: the callee
            # may return a narrower array than the buffer it was handed.
            def value(index: int, text: str) -> str:
                return f"np.ravel({text}, order='F')" if index in flattened else text

            def copy_out(target: str, text: str) -> str:
                # A target spelled with ``{}`` is a runtime write-back --
                # ``_f_seq_tail_out(a, start, {})`` -- that takes the value
                # itself, where a buffer target takes it through ``_f_copy_out``.
                if "{}" in target:
                    return f"{pad}{target.format(text)}"
                return f"{pad}_f_copy_out({target.replace('[...]', '')}, {text})"

            def copied(index: int, target: str) -> bool:
                return "[...]" in target or "{}" in target or index in flattened

            def fit(index: int, text: str) -> str:
                length = fits.get(index)
                return text if length is None else f"({text}).ljust({length})[:{length}]"

            has_array = any(copied(i, target) for i, target in enumerate(outputs))
            if has_array and len(outputs) == 1:
                return [copy_out(outputs[0], value(0, call))]
            if has_array or (fits and len(outputs) > 1):
                lines = [f"{pad}_out = {call}"]
                for i, target in enumerate(outputs):
                    if copied(i, target):
                        lines.append(copy_out(target, value(i, f"_out[{i}]")))
                    else:
                        lines.append(f"{pad}{target} = {fit(i, f'_out[{i}]')}")
                return lines
            if fits:
                return [f"{pad}{outputs[0]} = {fit(0, call)}"]
            return [f"{pad}{', '.join(outputs)} = {call}"]
        return [f"{pad}{call}"]

    def _definable(self, actual: Any) -> bool:
        """A variable, an element, a section or a component: an actual the
        callee may define. A named constant or an expression is not."""
        if isinstance(actual, f03.Name):
            return not self.semantics.is_constant(actual)
        if isinstance(actual, f03.Part_Ref):
            # ``a(i)`` of an array, not a function reference spelled alike
            return self.semantics.is_array(str(actual.children[0]).lower())
        return isinstance(actual, f03.Data_Ref)

    def _input_argument(
        self, formal: dict[str, Any], actual: Any, substitutions: dict[str, str], inputs: list[str]
    ) -> str:
        rendered = self.expressions.actual_argument(formal, actual, substitutions)
        keyword = formal["optional"] or any("=" in a for a in inputs)
        return f"{pysafe(formal['name'])}={rendered}" if keyword else rendered

    def _output_target(
        self, formal: dict[str, Any], actual: Any, substitutions: dict[str, str]
    ) -> tuple[str, bool]:
        """Where a callee's OUT argument lands, and whether it needs flattening."""
        if isinstance(actual, f03.Name):
            name = str(actual).lower()
            # A whole-array out actual: assign INTO the buffer, preserving
            # Fortran's aliasing semantics.
            if self.semantics.is_array(name):
                formal_dims = formal.get("dims") or []
                try:
                    rank = self.semantics.rank(actual)
                except REFUSED:
                    rank = None
                if formal_dims and rank is not None and rank != len(formal_dims):
                    # A whole array of another rank -- a matrix to ``c(*)``,
                    # a workspace to ``a(mda, n)``: the callee's array is the
                    # storage in column-major order, and lands back the same
                    # way, from the first cell -- not through ``_f_copy_out``,
                    # whose rank-mismatch path walks the buffer in C order.
                    return f"_f_seq_tail_out({self.names.symbol(name)}, 0, {{}})", False
                return f"{self.names.symbol(name)}[...]", False
            return self.names.symbol(name), False
        if isinstance(actual, f03.Part_Ref):
            name = str(actual.children[0]).lower()
            if formal.get("dims") and self.semantics.is_array(name):
                try:
                    rank = self.semantics.rank(actual)
                except REFUSED:
                    rank = None
                if rank == 0:
                    # An element passed where an array is expected: the callee
                    # writes the memory that follows it, not that one number.
                    return self.expressions.sequence_association_target(
                        actual, formal["dims"], substitutions
                    )
                if rank is not None and rank != len(formal["dims"]):
                    # A section of another rank -- CLUBB's ``sclrp2_solution(:,
                    # :, sclr)`` to the solver's ``xapxbp(ngrdcol, nzm, nrhs)``:
                    # the callee's array is the section's storage in
                    # column-major order and lands back the same way, through
                    # the view. Assigned as it came, a rank-3 result into a
                    # rank-2 section would not broadcast.
                    section = self.expressions.subscript(name, actual.children[1])
                    return f"_f_seq_tail_out({section}, 0, {{}})", False
            # Subscripted, so an array whatever this file was told about it.
            return (
                self.expressions.subscript(name, actual.children[1]),
                False,
            )
        if isinstance(actual, f03.Data_Ref):
            return self.expressions.written_ref(actual), False
        raise NoRule("out actual arg is not a variable/section")

    def _external_call(self, name: str, external: dict[str, Any], node: Any, pad: str) -> list[str]:
        """A call to a registered external: out positions come from the
        registry, whose shim signature mirrors the Fortran intent layout."""
        positional = []
        keywords = []
        if node.children[1] is not None:
            for item in node.children[1].children:
                if isinstance(item, f03.Actual_Arg_Spec):
                    # Registry shims take **kwargs: keywords pass through.
                    # Only safe for pure-IN keywords; an OUT keyword would
                    # need registry support, so those stay refused.
                    keyword, value = item.children
                    keywords.append(f"{str(keyword).lower()}={self.expressions.render(value)}")
                    continue
                positional.append(item)
        out_positions = set(external.get("out_positions", []))
        inputs, outputs = [], []
        for at, actual in enumerate(positional):
            if at in out_positions:
                if isinstance(actual, f03.Name):
                    name_ = str(actual).lower()
                    outputs.append(
                        f"{self.names.symbol(name_)}[...]"
                        if self.semantics.is_array(name_)
                        else self.names.symbol(name_)
                    )
                elif isinstance(actual, f03.Part_Ref) and self.semantics.is_array(
                    str(actual.children[0]).lower()
                ):
                    outputs.append(
                        self.expressions.subscript(
                            str(actual.children[0]).lower(), actual.children[1]
                        )
                    )
                elif isinstance(actual, f03.Data_Ref):
                    outputs.append(self.expressions.written_ref(actual))
                else:
                    raise NoRule(f"external out actual {name}[{at}]")
            else:
                inputs.append(self.expressions.render(actual))
        call = f"_ext.{name}({', '.join(inputs + keywords)})"
        if outputs:
            return [f"{pad}{', '.join(outputs)} = {call}"]
        return [f"{pad}{call}"]

    _BY_ADDRESS: ClassVar[frozenset[str]] = frozenset(
        {"int8", "int16", "int32", "int64", "float32", "float64", "complex64", "complex128", "bool"}
    )

    def _compiled_external_call(self, name: str, items: list[Any], pad: str) -> list[str]:
        """``call name(actuals)`` of an external no source defines, under
        ``compiled_externals``: ``_f_external_call(name, (dtype, actual),
        ..., back=(...))``. Without an interface every actual goes by
        address and the routine may write any of them: an array is its
        storage (the host passes the address, a copy in and out where the
        view is not contiguous), a scalar a one-element buffer whose value
        comes back -- to the variable, for a local or a dummy the caller
        sees written (``back``: the positions). A parameter, a literal, an
        expression or an intent(in) dummy is a value the routine may not
        write. Anything else (a CHARACTER or record actual, an array element
        or section, module or host state) has no rule here."""
        subprogram = self.semantics.subprogram
        local_names = {str(loc["name"]).lower() for loc in subprogram.get("locals") or ()}
        intents = {
            str(a["name"]).lower(): str(a.get("intent") or "").upper() for a in subprogram["args"]
        }
        constants = set(self.semantics.parameters) | {
            str(p["name"]).lower() for p in subprogram["local_parameters"]
        }
        parts: list[str] = []
        back: list[int] = []
        targets: list[str] = []
        for at, item in enumerate(items):
            if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
                raise NoRule(f"call to external subroutine {name!r}: keyword actual")
            dtype = self.semantics.declared_dtype(item)
            if dtype not in self._BY_ADDRESS:
                raise NoRule(f"call to external subroutine {name!r}: actual {item} of type {dtype}")
            if isinstance(item, f03.Name):
                actual = str(item).lower()
                if self.semantics.is_array(actual):
                    parts.append(f"({dtype!r}, {self.names.symbol(actual)})")
                    continue
                if actual in constants or intents.get(actual) == "IN":
                    parts.append(f"({dtype!r}, {self.expressions.render(item)})")
                    continue
                if actual in local_names or intents.get(actual) in ("OUT", "INOUT"):
                    symbol = self.names.symbol(actual)
                    parts.append(f"({dtype!r}, {symbol})")
                    back.append(at)
                    targets.append(symbol)
                    continue
                raise NoRule(f"call to external subroutine {name!r}: {actual} is not its own")
            if isinstance(item, (f03.Part_Ref, f03.Data_Ref)):
                raise NoRule(f"call to external subroutine {name!r}: actual {item} by address")
            parts.append(f"({dtype!r}, {self.expressions.render(item)})")
        call = f"_f_external_call({name!r}, {', '.join(parts)}"
        if not back:
            return [f"{pad}{call})"]
        return [f"{pad}{', '.join(targets)}, = {call}, back={tuple(back)!r})"]

    def _presence(self, actual: Any) -> str:
        """``present()`` of what is passed to an optional OUT: true for a
        value of the caller's own; the caller's own presence when the
        actual is one of its optional dummies handed on (CLUBB's
        xm_wpxp_solve passes ``rcond = rcond`` to band_solve, and takes the
        LAPACK diagnostic path only when *its* caller asked for rcond)."""
        if isinstance(actual, f03.Name):
            name = str(actual).lower()
            for declared in self.semantics.subprogram["args"]:
                if declared["name"].lower() == name and declared["optional"]:
                    if self.is_optional_output(declared):
                        return f"want_{name}"
                    return f"({self.names.symbol(name)} is not None)"
        return "True"

    @staticmethod
    def is_optional_output(formal: dict[str, Any]) -> bool:
        """Optional OUT, the ``want_<name>`` sentinel convention: a trailing
        keyword ``want_<name>=False`` carries ``present()``, and the value is
        ALWAYS in the fixed-length return tuple -- callers that did not ask
        ignore it via ``_``."""
        return bool(formal["optional"]) and formal["intent"] == "OUT"

    def returned_value(self) -> str:
        subprogram = self.semantics.subprogram
        if subprogram["kind"] == "function":
            # A function with a mandatory OUT/INOUT dummy hands it back
            # beside its result (``function_outputs``); the reference site
            # unpacks the tuple the way a CALL's is unpacked.
            carried = [
                self.sequence_full.get(pysafe(a["name"]), pysafe(a["name"]))
                for a in function_outputs(subprogram)
            ]
            return ", ".join([pysafe(subprogram["result"]), *carried])
        outputs = [
            self.sequence_full.get(pysafe(a["name"]), pysafe(a["name"]))
            for a in subprogram["args"]
            if a["intent"] in ("OUT", "INOUT")
        ]
        # Host association: a host variable this internal procedure changes
        # goes back the way an INOUT dummy does, after the declared outputs.
        # It arrived as a trailing parameter under its own name (see
        # ``Names.symbol``), so that is the name returned.
        outputs.extend(pysafe(hw) for hw in subprogram.get("host_writes") or ())
        if not outputs:
            return ""
        return ", ".join(outputs) if len(outputs) > 1 else outputs[0]

    def bound(self, text: str) -> str:
        """Declared bound text -> Python. Lives on the expression layer, which
        is where a bound's *origin* also has to go through it."""
        return self.expressions.bound(text)

    @staticmethod
    def label(node: Any) -> str | None:
        item = getattr(node, "item", None)
        found = getattr(item, "label", None) if item is not None else None
        if found:
            return str(found)
        # A construct carries its label on its first statement, not on itself:
        # `100 if (x) then` is an If_Construct whose If_Then_Stmt has the 100.
        first = node.children[0] if getattr(node, "children", None) else None
        item = getattr(first, "item", None) if first is not None else None
        found = getattr(item, "label", None) if item is not None else None
        return str(found) if found else None


def _loop_variant_names(loop: Any, do_statement: Any) -> frozenset[str]:
    """The names a DO loop changes: its index, every assignment's target, an
    inner loop's index, whatever a CALL or a READ inside may define. A real(4)
    intrinsic of none of them is the same in every iteration, and GCC's
    invariant motion computes it once before the loop (libm's scalar routine,
    not libmvec's lane)."""
    names: set[str] = set()
    for control in walk(loop, f03.Loop_Control):
        try:
            names.add(str(control.children[1][0]).lower())
        except (IndexError, TypeError):
            names.update(names_in(control))
    for stmt in walk(loop, (f03.Assignment_Stmt, f03.Pointer_Assignment_Stmt)):
        target = stmt.children[0]
        base = target if isinstance(target, f03.Name) else next(iter(walk(target, f03.Name)), None)
        if base is not None:
            names.add(str(base).lower())
    for stmt in walk(loop, (f03.Call_Stmt, f03.Read_Stmt, f03.Allocate_Stmt, f03.Deallocate_Stmt)):
        names.update(names_in(stmt))
    if not walk(do_statement, f03.Loop_Control):
        names.update(names_in(do_statement))
    return frozenset(names)
