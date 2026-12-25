"""Whole subprograms, assembled from the floors below.

The statement layer renders one statement; this one renders the function
around them, and everything it adds is about Fortran's model of a subprogram
rather than about any statement in it:

* The signature reorders arguments -- Fortran passes everything by
  reference, so an ``intent(out)`` argument is not a parameter at all but a
  slot in the return tuple, and an optional one becomes a ``want_<name>``
  keyword carrying ``present()``.
* The prologue exists because Fortran leaves things undefined that Python
  cannot: locals hold stack garbage until assigned, an ``intent(out)`` array
  arrives as raw storage, a function result may never be set on some path.
  Each gets a determinizing initialization, recorded as a UB-only deviation.
* The body is emitted block by block, each with a marker naming the source
  lines it came from, because everything downstream -- the notary, the
  coverage gate, the agent queue -- keys on those block ids. A block with an
  operator-supplied patch takes the patch; a block the statement layer
  refuses becomes a ``raise NotImplementedError`` carrying the reason, which
  is the deferred site the agent layer consumes.
* A ``goto`` jumping forward across top-level blocks becomes the same
  labelled-exception region the statement layer builds inside a loop, spelled
  here because only this layer sees the whole block list.

The report this returns alongside the lines is not a log; it is the record
of which blocks are mechanical and which are deferred, and it travels with
the Candidate so a verifier can gate on it.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from typing import Any

from recast.fortran._parse import f03, walk
from recast.fortran.chunk import chunk_subprogram
from recast.fortran.constants import is_default_real
from recast.fortran.interface import (
    CONFLICTING_BOUNDS,
    POINTER_TARGETS_DISAGREE,
    UNCOMPUTED_REAL_KINDS,
    emit_name,
    node_span,
    subprogram_key,
)
from recast.fortran.rwset import captured
from recast.fortran.semantics import Semantics, for_subprogram
from recast.transform.numpy.agentic import DeferredHandler, DeferredSite
from recast.transform.numpy.expressions import EXTENT, Expressions, Remote, _integer_divisions
from recast.transform.numpy.names import USE_STATEMENT, bind_use_statements
from recast.transform.numpy.names import for_subprogram as names_for
from recast.transform.numpy.statements import (
    REFUSED,
    SCALAR_ZEROS,
    Statements,
    allocated_dtype,
    derived_array,
    undefined_array,
    wide_locals_named,
)
from recast.transform.numpy.vocabulary import (
    ELEMENTAL_ARRAY,
    ELEMENTAL_SCALAR,
    REDUCTIONS,
    pysafe,
)
from recast.transform.profiles import Profile
from recast.transform.rules import NoRule

__all__ = ["Subprograms"]

KIND_SUFFIX = re.compile(r"(?<![A-Za-z_])(\d\.?\d*(?:[eE][+-]?\d+)?)\s*_\w+", re.I)
D_EXPONENT = re.compile(r"(\d\.?\d*)D([+-]?\d+)", re.I)
ARRAY_CONSTRUCTOR = re.compile(r"\(/\s*(.*?)\s*/\)", re.S)
DERIVED = re.compile(r"UNKNOWN\((?:TYPE|CLASS)\((\w+)\)\)", re.IGNORECASE)
INTEGER_TEXT = re.compile(r"-?\s*\d+")
BOZ_TEXT = re.compile(r"[zboZBO]'([0-9a-fA-F]+)'")
IDENTIFIER = re.compile(r"[a-zA-Z_]\w*")
REAL_TEXT = re.compile(r"-?\s*(?:\d+\.?\d*|\.\d+)(?:[ed][+-]?\d+)?(?:_\w+)?", re.I)
NEWFORM_ARRAY = re.compile(r"\[\s*(.*?)\s*\]", re.S)
CHARACTER_LITERAL = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")


def _extended_precision_entities(subprogram: dict[str, Any]) -> list[str]:
    """The entities a subprogram declares in a real kind wider than double
    (``real(qp)`` with ``qp = selected_real_kind(30)``), each spelled
    ``role name (dtype)``. The same fact from the
    other side: this renderer computes every real as a float64, and a body
    whose Fortran carries thirty digits would lose half of them at every
    store with nothing to say so."""
    found = _entities_of_kind(subprogram, UNCOMPUTED_REAL_KINDS)
    # A binary128 local parameter has no value here: its fold is a module
    # constant's only (``QUAD_RUNTIME``), and the name would be unbound.
    found += [
        f"parameter {p['name']} ({p['dtype']})"
        for p in subprogram.get("local_parameters") or []
        if p.get("dtype") == "float128"
    ]
    return found


def _wide_locals_refused_in_place(
    subprogram: dict[str, Any], node: Any, record: dict[str, Any]
) -> dict[str, str]:
    """The extended-precision locals a body refuses where it names them
    (name -> dtype), or nothing when the routine is refused whole.

    A declaration has no effect on a statement that does not reference the
    entity, so a local past double precision need not take the routine down:
    each statement naming it is refused (``Statements.wide_locals``) and the
    rest computes what the Fortran computes -- Duo's ``symmetryinitialize``,
    whose ``real(ark) :: o, p2, p3`` only the C2V branch names. That holds
    only where the statements are the whole of its use. The whole-routine
    refusal stays for a dummy, result or parameter of the kind (the
    interface or a fold carries it), a SAVEd local (module state across
    calls), one a COMMON, EQUIVALENCE, NAMELIST, DATA or statement function
    names (storage or reads no executable statement spells), one an
    internal procedure reaches by host association (its statements are
    another routine's, and the call names nothing), and one a top-level
    statement or construct header names (every call reaches it: in place
    gains no path, it only splits the one refusal into many).
    """
    kinds = UNCOMPUTED_REAL_KINDS
    if any(argument.get("dtype") in kinds for argument in subprogram.get("args") or []):
        return {}
    if subprogram.get("result_dtype") in kinds:
        return {}
    if any(p.get("dtype") in kinds for p in subprogram.get("local_parameters") or []):
        return {}
    parameters = {p["name"] for p in subprogram.get("local_parameters") or []}
    wide = {
        str(local["name"]).lower(): str(local["dtype"])
        for local in subprogram.get("locals") or []
        if local["name"] not in parameters and local.get("dtype") in kinds
    }
    if not wide:
        return {}
    if any(
        local.get("saved")
        for local in subprogram.get("locals") or []
        if str(local["name"]).lower() in wide
    ):
        return {}
    storage = (
        f03.Common_Stmt,
        f03.Equivalence_Stmt,
        f03.Namelist_Stmt,
        f03.Data_Stmt,
        f03.Stmt_Function_Stmt,
    )
    for statement in walk(_specification(node), storage):
        if {str(name).lower() for name in walk(statement, f03.Name)} & set(wide):
            return {}
    # A top-level statement naming one runs on every call (a construct's
    # header too): refusing it in place leaves no path free of the kind,
    # only the one refusal split into many.
    for part in (c for c in node.children if isinstance(c, f03.Execution_Part)):
        if any(wide_locals_named(statement, wide) for statement in part.children):
            return {}
    host = str(subprogram.get("name") or "").lower()
    for inner in record.get("subprograms") or []:
        if str(inner.get("host") or "").lower() != host:
            continue
        if {str(name).lower() for name in inner.get("host_vars") or ()} & set(wide):
            return {}
    return wide


def _entities_of_kind(subprogram: dict[str, Any], dtypes: frozenset[str]) -> list[str]:
    found: list[str] = []
    for argument in subprogram.get("args") or []:
        if argument.get("dtype") in dtypes:
            found.append(f"dummy {argument['name']} ({argument['dtype']})")
    if subprogram.get("result_dtype") in dtypes:
        found.append(f"result {subprogram.get('result')} ({subprogram['result_dtype']})")
    parameters = {p["name"] for p in subprogram.get("local_parameters") or []}
    for local in subprogram.get("locals") or []:
        if local["name"] not in parameters and local.get("dtype") in dtypes:
            found.append(f"local {local['name']} ({local['dtype']})")
    for parameter in subprogram.get("local_parameters") or []:
        if parameter.get("dtype") in dtypes:
            found.append(f"parameter {parameter['name']} ({parameter['dtype']})")
    return found


def _literal_array(inner: str, default_real: str = "float32") -> str | None:
    """A ``[ ... ]`` constructor of nothing but literals, rendered element by
    element at the precision the compiler evaluated each in, or ``None``.

    The token pass otherwise wrote the constructor text out verbatim, which
    turns an unsuffixed real -- Fortran default (single) kind -- into a full
    float64: a lookup table like ``dqk61``'s ``wgk = [1.389...e-3, ...]`` then
    carries eight digits the reference never had, and the differential gate
    sees every point differ. This mirrors the constants module's own
    per-element rendering so the two agree; a non-literal element (a name, an
    implied do) returns ``None`` and the caller falls back to the token pass.
    """
    items = [item.strip() for item in inner.split(",")]
    if not items or items == [""]:
        return None
    rendered: list[str] = []
    integral = True
    for item in items:
        if item.startswith("+"):
            # ``+.10035582187599795575754676712933e-1_kr``: SLATEC signs every
            # coefficient of its Chebyshev tables, and a unary plus on a
            # literal is the literal.
            item = item[1:].strip()
        compact = item.replace(" ", "")
        if re.fullmatch(r"'[^']*'", item):
            rendered.append(item)
            integral = False
        elif INTEGER_TEXT.fullmatch(item):
            rendered.append(str(int(compact)))
        elif REAL_TEXT.fullmatch(item):
            base = compact.split("_")[0].replace("d", "e").replace("D", "e")
            if is_default_real(compact) and default_real != "float64":
                rendered.append(f"np.float64(np.float32('{base}'))")
            else:
                rendered.append(f"np.float64('{base}')")
            integral = False
        else:
            return None
    dtype = ", dtype=np.int32" if integral else ""
    return f"np.array([{', '.join(rendered)}]{dtype})"


UPPERCASED_CALL = re.compile(r"\b[A-Z_][A-Z0-9_]*\s*\(")
"""A name the token pass spelled as a module constant, followed by ``(``.

A constant is never called and an array constant is not indexed with
parentheses in Python, so this is the token pass having uppercased an
intrinsic (``SIN(0.5)``) or an array reference: syntactically Python, and a
NameError or TypeError the first time the function runs."""


_COMPLEX_LITERAL = re.compile(r"^\(\s*([^(),]+?)\s*,\s*([^(),]+?)\s*\)$")
"""A complex literal as the token pass spells it: two scalar parts in
parentheses, which Python would read as a tuple."""

BARE_DIVISION = re.compile(r"(?<![/(])/(?![/)])")
"""A ``/`` that is neither concatenation (``//``) nor a constructor
delimiter (``(/``, ``/)``): a quotient."""


def _token_pass_guessed(text: str, spelled: str) -> bool:
    """Whether the token pass produced Python that cannot mean the Fortran.

    ``_is_expression`` only asks whether Python can *parse* it. Three shapes
    parse and are still wrong: a call or array reference of an uppercased
    name; a ``//`` concatenation, which Python reads as floor division; and an
    array constructor the rendering dropped.
    """
    if UPPERCASED_CALL.search(spelled):
        return True
    if "//" in text:
        return True
    # A constructor inside a larger text is rendered where it stands now;
    # the guess is a rendering that lost it.
    return ARRAY_CONSTRUCTOR.search(text) is not None and "np.array(" not in spelled


def _is_expression(text: str) -> str | bool:
    """Whether ``text`` is something Python can evaluate.

    The check the token pass never had. Cheap, and it is the only thing
    standing between an initializer nobody could translate and a module that
    does not import.
    """
    try:
        compile(text, "<initializer>", "eval")
    except SyntaxError:
        return False
    return True


def strip_kind(expression: str) -> str:
    """``'2._r8 * PI'`` -> ``'2. * PI'``, ``'1.0D-3'`` -> ``'1.0e-3'``."""
    return KIND_SUFFIX.sub(r"\1", D_EXPONENT.sub(r"\1e\2", expression))


_RENAMING_USE = re.compile(r"^\s*use\s*(?:,\s*\w+\s*::)?\s*(\w+)\s*,\s*only\s*:\s*(.*)$", re.I)
"""``use m, only: a => b, c``: the module and its only-list."""


@dataclass
class Subprograms:
    """Assemble subprograms for one module.

    Holds the per-module context -- the frontend's two records, the
    operator's tables, the compiler profile -- and builds the per-subprogram
    stack (semantics, names, expressions, statements) fresh for each
    ``render``, because everything in that stack is scoped to one subprogram.

    The two floors below are named here rather than constructed inline so a
    second backend can replace them. A backend that re-emits the same Fortran
    with different spellings -- Numba's, whose kernels take the module state
    they read as explicit parameters -- differs from this one in perhaps a
    dozen rules spread across the expression and statement layers, and in
    nothing about the assembly around them. Subclassing the floors and
    naming the subclasses here is how it says that, instead of copying the
    assembly to change twelve lines inside it.
    """

    expressions_class = Expressions
    statements_class = Statements

    record: dict[str, Any]
    """The ``interface.extract`` record for the module being translated."""

    constants: dict[str, Any]
    """The ``constants.extract`` record: hoisted literals and their names."""

    profile: Profile

    companions: tuple[dict[str, Any], ...] = ()
    use_parameters: dict[str, str] = field(default_factory=dict)
    use_parameter_types: dict[str, str] = field(default_factory=dict)
    use_parameter_refusals: dict[str, str] = field(default_factory=dict)
    """Use-imported constants the fold could not spell, with the reason; a
    read of one is a refusal block where it happens (``Names``)."""
    companion_globals: dict[str, str] = field(default_factory=dict)
    companion_scopes: dict[str, dict[str, str]] = field(default_factory=dict)
    """Module -> {name: spelling}: what a subprogram's own USE of a companion
    binds, over ``companion_globals`` (``translate.companion_scopes``)."""
    externals: dict[str, dict[str, Any]] = field(default_factory=dict)
    remotes: dict[str, Remote] = field(default_factory=dict)
    stub_procedures: frozenset[str] = frozenset()
    """Procedures use-imported from a stubbed module; a call to one that no
    statement stub answers is a raise, not a deferral of its block."""
    stub_noops: frozenset[str] = frozenset()
    """Those of them that are subroutines reading their arguments only (the
    frontend's ``stub_noop_procedures``): a call is a no-op, and named."""
    stub_loggers: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Those of them that write a record to a unit (the frontend's
    ``stub_log_procedures``, ``{local: (module, name)}``): under
    ``log_writes`` a call goes through the stand-in."""
    mpi_ranks: int = 0
    """``1``: the MPI library at one rank (``Statements.mpi_ranks``)."""
    function_stubs: dict[str, str] = field(default_factory=dict)
    statement_stubs: dict[str, str] = field(default_factory=dict)
    intrinsics: dict[str, Any] = field(default_factory=dict)
    runtime_imports: tuple[str, ...] = ()
    """Import lines the emitted module needs at its top, from the package
    that supplies whatever its transforms and spellings call."""

    call_transforms: dict[str, Any] = field(default_factory=dict)
    function_transforms: dict[str, Any] = field(default_factory=dict)
    handle_producers: frozenset[str] = frozenset()

    buffer_out_arrays: bool = True
    """Apply the caller-buffer convention to intent(out) arrays (#36).

    An ``intent(out)`` array the callee cannot size is the caller's storage,
    so it stays a parameter and is returned like an INOUT. Off, a rank-3
    assumed-shape OUT with no donor is bound to ``None`` and the first write
    into it raises -- ``ndrop.dropmixnuc``'s ``factnum`` is that case.

    Upstream defaults this on and turns it off only for its own CESM project,
    where the validated slots and their post-patches were built on the older
    convention. That carve-out is about a patch baseline this repository does
    not carry, so it belongs to whoever has one -- set the field, as upstream
    sets it from its CLI -- rather than to the default here.
    """
    type_bound_procedures: frozenset[str] = frozenset()

    poison_undefined: bool = False
    """Fill an undefined float local with NaN instead of leaving it undefined.

    Off by default, and the default is not the safe-looking one. A Fortran
    local is undefined until assigned; this backend gives every one of them an
    initializer, which makes a read-before-write *reproducible* -- and a
    reproducible wrong number is the kind that survives a run, a re-run and a
    reviewer. Unpoisoned, that initializer is a zero fill, which is
    reproducible but says nothing -- see ``undefined_array``.

    Turned on, every float array Fortran would have left undefined is
    NaN-filled instead of merely allocated, so a read of an unwritten cell
    propagates to the outputs the gate compares and ``differential.bitexact``
    counts it as ``nan_mismatch``.

    Integer arrays are a separate switch, ``poison_integers``, because the
    detector is separate -- see there.

    Scalars are untouched. A scalar local gets the UB-guard zero either way,
    which is the same reproducible-not-visible problem one level down, and no
    smaller: it is simply not what the tool this came from covers, and
    covering it is a separate question rather than a free extension of this
    flag.

    A poisoned candidate is not the one being shipped -- which is why this is
    a separate run rather than a default, and why its digest differs.
    """

    poison_integers: bool = False
    lane_nests: bool = True
    """Passed to ``Statements.lane_nests``; the ``lane_nests`` config key."""
    log_writes: bool = False
    """Passed to ``Statements.log_writes``; the ``log_writes`` config key."""
    compiled_externals: bool = False
    """Passed to ``Statements.compiled_externals``; the config key of that name."""
    vectorized_loops: dict[str, list[int]] = field(default_factory=dict)
    """Source file name -> the lines the reference compiler reported
    vectorized (the ``vectorized_loops`` config key, from gfortran's
    ``-fopt-info-vec-optimized``); passed to ``Statements.vectorized_lines``
    for this record's file. A file the report does not name is unknown."""
    sequence_views: bool = False
    """An explicit-shape rank-1 dummy is a view of its actual's leading
    elements (``_sequence_view``); the ``sequence_views`` config key. On for
    a hosted run, whose callers are the program's; off
    for a standalone translation, whose text the JAX lowering reads and whose
    calls are sized from the dumps."""
    """The integer arm of ``poison_undefined``, and off even when that is on.

    An undefined integer read cannot announce itself the way a float one can:
    there is no integer NaN, so the fill is ``INT32_MIN + 1`` -- an impossible
    index -- and reading an unwritten cell either crashes on the subscript or
    shifts the poisoned run's outputs. Nothing propagates to a NaN scan; the
    detector is an A/B diff against the unpoisoned run.

    Two switches rather than one because of that, which is how the tool this
    came from has it: the float arm is answered by the gate already running,
    the integer arm needs a second run and a comparison, and turning both on
    together would report the first while quietly requiring the second.

    Has no effect unless ``poison_undefined`` is on.
    """

    patches: dict[str, dict[str, Any]] = field(default_factory=dict)
    """``"subprogram/block"`` -> an operator-audited replacement for a block
    the mechanical rules refuse. Applied verbatim, and recorded as such."""

    saved_inits: dict[str, list[str]] = field(init=False, default_factory=dict)
    """Subprogram key -> the module-scope lines that initialise its SAVEd
    locals once. The module places them ahead of every function, outside any
    function's span, where the file's block rebase would otherwise count them
    as the last block's writes."""
    saved_names: dict[str, str] = field(init=False, default_factory=dict)
    """Emitted module-level name -> source local, for every SAVEd local kept
    as ``<sub>__<local>`` (``_saved_locals``): the rename the read/write
    cross-check has to undo."""
    use_bindings: dict[str, str] = field(init=False, default_factory=dict)
    intrinsic_aliases: frozenset[str] = field(init=False, default=frozenset())
    """Aliases bound to the runtime's intrinsic-module namespaces.

    No header line imports them -- they are already in the inlined runtime --
    so nothing downstream can infer them from the emitted imports the way it
    can for a companion. Carried here for the read/write protocol."""

    stub_imports: tuple[str, ...] = field(init=False, default=())
    """Derived in ``__post_init__`` from the module's USE statements; see
    ``names.bind_use_statements``. ``stub_imports`` are the header lines for
    USE'd modules that are not companions."""

    _kept_outs: dict[str, str] = field(init=False, default_factory=dict)
    """The subprogram being rendered: its OUT scalars a path may leave
    unassigned, each with its UB-guard zero (``_scalar_outs_left_unassigned``)."""

    deferred_handler: DeferredHandler | None = None
    """Consulted at the moment a block is refused, with the refusal in hand.

    The other half of ``patches``, and not a duplicate of it: a patch is known
    before rendering starts and may add imports, a handler runs during
    rendering and cannot. Supplying one makes the run non-deterministic; see
    ``recast.transform.numpy.agentic`` for who is allowed to.
    """

    def _fill(
        self,
        subprogram: str,
        block: str,
        statement: Any,
        span: Any,
        refusal: Exception,
        statements: Statements,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Ask the handler for this block. Returns ``(filled, why_not)``.

        A handler that raises, or answers with something that is not a list of
        source lines, leaves the site deferred and says what went wrong on the
        block. Refusing is already a normal answer here, so a broken handler
        degrades to the answer the site would have had anyway -- rather than
        ending the run over one block, or swallowing the failure so that a
        transform silently stops filling anything.
        """
        if self.deferred_handler is None:
            return None, None
        site = DeferredSite(
            subprogram=subprogram,
            block=block,
            fortran=str(statement),
            src_span=(int(span[0]), int(span[1])),
            reason=str(refusal),
            names=statements.names.as_protocol_table(),
        )
        try:
            filled = self.deferred_handler(site)
        except Exception as error:  # a plugin's handler is not the run's life
            return None, f"handler raised {type(error).__name__}: {error}"
        if filled is None:
            return None, None
        body = filled.get("python")
        if not isinstance(body, list) or not all(isinstance(line, str) for line in body):
            return None, "handler returned no 'python' list of source lines"
        return dict(filled), None

    def __post_init__(self) -> None:
        aliases = {remote.alias for remote in self.remotes.values()}
        aliases |= {spelling.split(".")[0] for spelling in self.companion_globals.values()}
        self.use_bindings, stubs, intrinsic = bind_use_statements(
            self.record, aliases, set(self.remotes), self.companion_globals
        )
        self.intrinsic_aliases = frozenset(intrinsic)
        self.stub_imports = tuple(f"import {mod}_numpy as {alias}" for mod, alias in stubs.items())

    # -- the per-subprogram stack ---------------------------------------------

    def _default_real(self) -> str:
        """The kind of a bare ``real`` in this unit's build: the kind
        table's ``""`` entry (the frontend's ``default_real``), else single."""
        # ``getattr``: the token pass is also driven on a bare instance
        # (``Subprograms.__new__``) that carries no record at all.
        record = getattr(self, "record", None) or {}
        assumed = str((record.get("kind_map") or {}).get("", ""))
        return assumed if assumed in ("float32", "float64") else "float32"

    def _scoped_uses(self, record: dict[str, Any]) -> dict[str, str]:
        """The names a subprogram's own USE statements bind, and its host's
        for an internal procedure (its own win: a USE in the internal scope
        hides the host's name). The module-wide table merges every USE of the
        file, the first companion to declare a name winning: RRTMG's
        ``taugb2`` read ``rrlw_kg01``'s ``absa`` where it uses ``rrlw_kg02``'s."""
        if not self.companion_scopes:
            return {}
        hosts = {s["name"]: s for s in self.record.get("subprograms") or () if not s.get("host")}
        scopes = [record]
        host = hosts.get(str(record.get("host") or "").lower())
        if host is not None:
            scopes.insert(0, host)
        bound: dict[str, str] = {}
        for scope in scopes:
            for statement in scope.get("use_statements") or ():
                match = USE_STATEMENT.match(statement)
                if not match:
                    continue
                names = self.companion_scopes.get(match.group(1).lower())
                if not names:
                    continue
                if not match.group(2):
                    bound.update(names)
                    continue
                for item in match.group(2).split(","):
                    local, _, remote = (x.strip().lower() for x in item.partition("=>"))
                    spelled = names.get(remote or local)
                    if local and spelled is not None:
                        bound[local] = spelled
        return bound

    def floors(self, name: str) -> Statements:
        """Semantics, names, expressions and statements for one subprogram."""
        # The constants this unit use-imports from the tree's constants
        # modules, typed by the frontend (``use_imported_dtypes``): the same
        # table the read/write analysis dispatched with, so a generic call
        # over one resolves identically on both sides of the rwset check.
        semantics = for_subprogram(
            self.record,
            name,
            companions=self.companions,
            imported_dtypes=self.record.get("use_imported_dtypes") or {},
        )
        names = names_for(
            semantics,
            self.constants,
            use_parameters=self.use_parameters,
            companion_globals={
                **self.companion_globals,
                **self._scoped_uses(semantics.subprogram),
            },
            use_bindings=self.use_bindings,
            use_parameter_types=self.use_parameter_types,
            use_parameter_refusals=self.use_parameter_refusals,
        )
        shadowed = {a["name"] for a in semantics.subprogram["args"]}
        shadowed |= {loc["name"] for loc in semantics.subprogram.get("locals") or ()}
        # A companion's allocatable keeps the lower bound its own ALLOCATE
        # gave it when this module subscripts it (``vcmax_np1(itype)`` over
        # pftvarcon's ``allocate (vcmax_np1 (0:mxpft))``): the reader's
        # declaration is the companion's ``(:)``, which says nothing, and
        # the blanket one-based shift lands a slot off. Companions that
        # disagree on a name leave it conflicting; the module's own record
        # wins over any of them. A USE rename is not followed.
        allocated: dict[str, Any] = {}
        conflicts: dict[str, str] = {}
        for companion in self.companions:
            for name, bounds in (companion.get("module_allocate_bounds") or {}).items():
                if name in allocated and allocated[name] != bounds:
                    allocated[name] = CONFLICTING_BOUNDS
                else:
                    allocated[name] = bounds
            conflicts.update(companion.get("module_allocate_conflicts") or {})
        allocated.update(self.record.get("module_allocate_bounds", {}))
        conflicts.update(self.record.get("module_allocate_conflicts") or {})
        allocated = {name: bounds for name, bounds in allocated.items() if name not in shadowed}
        # A USE rename binds a companion's variable under another name
        # (WAVEWATCH III's w3gath: ``use w3wdatmd, only: a => va``, ``va``
        # allocated from 0 on its second axis): its bounds go with it.
        renamed = self._use_renames(semantics, shadowed)
        for local, (other, remote) in renamed.items():
            there = other.get("module_allocate_bounds") or {}
            if remote in there:
                allocated[local] = there[remote]
                why = (other.get("module_allocate_conflicts") or {}).get(remote)
                if why:
                    conflicts[local] = why
        # A module pointer its module associates with components allocated
        # over different lower bounds (WAVEWATCH III's ``p2sms => wadats(imod)%
        # p2sms`` or ``%xp2sms``) has the run's bounds: a reader looks them up
        # under ``module.name`` (``_f_state_lb``), as a host enters
        # them for the state a delegated call crosses; with nobody to enter
        # them (a replay) the lookup refuses, at the reference.
        run_bounded: dict[str, tuple[str, int]] = {}
        bindings = [
            (r, n, n)
            for r in (*self.companions, self.record)
            for n in r.get("module_allocate_conflicts") or {}
        ]
        bindings += [(other, remote, local) for local, (other, remote) in renamed.items()]
        for record, name, local in bindings:
            home = str(record.get("module") or "").lower()
            why = (record.get("module_allocate_conflicts") or {}).get(name)
            if not str(why).startswith(POINTER_TARGETS_DISAGREE) or local in shadowed:
                continue
            state = next(
                (s for s in record.get("module_state") or () if s.get("name") == name), None
            )
            if home and state and state.get("pointer") and state.get("dims"):
                run_bounded[local] = (f"{home}.{name}", len(state["dims"]))
        expressions = self.expressions_class(
            semantics,
            names,
            self.profile,
            externals=self.externals,
            remotes=self.remotes,
            stubs=dict(self.function_stubs),
            function_transforms=dict(self.function_transforms),
            handle_producers=self.handle_producers,
            type_bound=self.type_bound_procedures,
            intrinsics={k: v for k, v in self.intrinsics.items() if isinstance(v, dict)},
            elemental=_is_elemental(semantics.subprogram),
            allocated_bounds=allocated,
            allocate_conflicts=conflicts,
            run_bounded_pointers=run_bounded,
            kind_map={
                k.lower(): v
                for table in (
                    self.record.get("kind_map") or {},
                    # The routine's own aliases (``integer, parameter :: rk = r4``)
                    # over the module's, the way the frontend typed its
                    # declarations.
                    semantics.subprogram.get("kind_map") or {},
                )
                for k, v in table.items()
            },
        )
        return self.statements_class(
            semantics,
            names,
            expressions,
            externals=self.externals,
            stub_procedures=self.stub_procedures,
            stub_noops=self.stub_noops,
            stub_loggers=dict(self.stub_loggers),
            mpi_ranks=self.mpi_ranks,
            stubs=dict(self.statement_stubs),
            call_transforms=dict(self.call_transforms),
            poison_undefined=self.poison_undefined,
            buffer_out_arrays=self.buffer_out_arrays,
            poison_integers=self.poison_integers,
            lane_nests=self.lane_nests,
            log_writes=self.log_writes,
            compiled_externals=self.compiled_externals,
            vectorized_lines=self._vectorized_lines(),
        )

    def _use_renames(
        self, semantics: Any, shadowed: set[str]
    ) -> dict[str, tuple[dict[str, Any], str]]:
        """Local name -> (the companion's record, its name there) for every
        ``use m, only: local => remote`` of the module, the host and this
        subprogram that binds a companion's variable."""
        by_module = {str(c.get("module") or "").lower(): c for c in self.companions}
        sub = semantics.subprogram
        host = next(
            (
                s
                for s in self.record.get("subprograms") or ()
                if s.get("name") == sub.get("host") and not s.get("host")
            ),
            None,
        )
        out: dict[str, tuple[dict[str, Any], str]] = {}
        for scope in (self.record, host or {}, sub):
            for statement in scope.get("use_statements") or ():
                match = _RENAMING_USE.match(str(statement))
                other = by_module.get(match.group(1).lower()) if match else None
                if match is None or other is None:
                    continue
                for item in match.group(2).split(","):
                    local, arrow, remote = (x.strip().lower() for x in item.partition("=>"))
                    if arrow and local and remote and local not in shadowed:
                        out[local] = (other, remote)
        return out

    def _vectorized_lines(self) -> frozenset[int] | None:
        source = os.path.basename(str(self.record.get("source_file") or ""))
        lines = self.vectorized_loops.get(source)
        return None if lines is None else frozenset(int(line) for line in lines)

    # -- assembly -------------------------------------------------------------

    def render(self, node: Any, name: str) -> tuple[list[str], list[dict[str, Any]]]:
        """One whole subprogram: its emitted lines and its block report.

        Python refuses a function whose blocks nest more than twenty deep
        (``too many statically nested blocks``), and a module holding one
        does not import: NJOY's heatr ``nheat``, twenty goto regions over one
        statement list, took the nine recorded kernels beside it down with
        it. The region budget counts regions, not the ``while``/``try``/
        ``for`` blocks they and the body open, so the emitted function is
        compiled, and one the interpreter refuses for nesting is rendered
        again with fewer regions: the gotos past the budget refuse as
        deferred blocks, which the gate sees, instead of a module nobody can
        load.
        """
        budget = Statements.MAX_REGION_DEPTH
        keep_saved = True
        while True:
            try:
                lines, report = self._render(node, name, budget, keep_saved)
            except _SavedNotKept:
                keep_saved = False
                continue
            if budget <= 0 or not _nests_too_deep(lines):
                return lines, report
            budget -= 1

    def _render(
        self, node: Any, name: str, region_budget: int, keep_saved: bool = True
    ) -> tuple[list[str], list[dict[str, Any]]]:
        statements = self.floors(name)
        statements.MAX_REGION_DEPTH = region_budget
        statements.scan(node)
        semantics = statements.semantics
        subprogram = semantics.subprogram

        self._kept_outs = _scalar_outs_left_unassigned(subprogram, node)
        lines = [self.signature(subprogram)]
        span = subprogram["line_span"]
        lines.append(f'    """L{span[0]}-L{span[1]} {subprogram["kind"]} (machine-translated)."""')

        # A SAVEd local keeps its value between calls: module-level state of
        # the candidate, ``<sub>__<local>``, initialised once where the
        # module is loaded and declared global here (see ``_saved_locals``).
        saved = self._saved_locals(subprogram, semantics, statements) if keep_saved else {}
        # Local arrays an EQUIVALENCE associates: views of one module buffer
        # (``_equivalenced_locals``), a SAVEd one's module value and a per-call
        # one's prologue line alike.
        eqv_buffers, eqv_views = (
            _equivalenced_locals(subprogram, node, emit_name(subprogram))
            if keep_saved
            else ([], {})
        )
        for local, (kept, _) in list(saved.items()):
            if local.lower() in eqv_views:
                saved[local] = (kept, eqv_views[local.lower()] + "  # SAVEd local (EQUIVALENCE)")
        statements.wide_locals = _wide_locals_refused_in_place(subprogram, node, self.record)
        if saved:
            lines.append("    global " + ", ".join(sorted(kept for kept, _ in saved.values())))
        # The DATA objects among them are initialized on the first call.
        data_locals = {
            str(loc["name"]).lower() for loc in subprogram.get("locals") or () if loc.get("data")
        }
        kept_data = {n.lower() for n in saved} & data_locals
        if kept_data:
            marker = f"_saved_{emit_name(subprogram)}"
            lines += [
                f"    global {marker}",
                f"    _fresh = {marker!r} not in globals()",
                f"    {marker} = True",
            ]

        if subprogram["module_state_written"]:
            shadowed = {a["name"] for a in subprogram["args"]} | {
                local["name"] for local in subprogram.get("locals") or []
            }
            written = sorted(
                pysafe(n) for n in subprogram["module_state_written"] if n not in shadowed
            )
            if written:
                lines.append("    global " + ", ".join(written))

        result = self._result_initializer(subprogram, semantics, statements)
        # A result bounded by a local PARAMETER (``r(n, m)``) is allocated
        # in the prologue, once the parameters a bound names are defined.
        bounded = bool(self._extent_parameters(subprogram, subprogram.get("result_dims") or []))
        if not bounded:
            lines.extend(result)

        prologue_refusals: list[tuple[str, int, int]] = []
        prologue = self._prologue(
            subprogram,
            semantics,
            statements,
            prologue_refusals,
            frozenset(saved),
            result if bounded else [],
        )
        for k, line in enumerate(prologue):
            target, _, _ = line.strip().partition(" = ")
            view = next((n for n in eqv_views if pysafe(n) == target), None)
            if view is not None and view not in {s.lower() for s in saved}:
                prologue[k] = f"    {target} = {eqv_views[view]}  # EQUIVALENCE view"
        # Where the prologue's first line lands: after the header comment.
        prologue_at = len(lines) + 1
        if prologue:
            lines.append(
                "    # UB-guard + automatic-array allocation "
                "(Fortran locals undefined until assignment)"
            )
            lines.extend(prologue)

        report: list[dict[str, Any]] = []
        # Prologue refusals are deferred work like any block: without these
        # entries a skipped allocation or parameter was a comment the bundle
        # never carried, and acceptance had nothing to refuse. Each entry
        # points at the lines the refusal emitted, so the rebase can place
        # it in the finished file like a DATA block.
        for at, (reason, low, high) in enumerate(prologue_refusals, start=1):
            report.append(
                {
                    "subprogram": emit_name(subprogram),
                    "key": subprogram_key(subprogram),
                    "block": f"P{at:03d}",
                    "src_span": [0, 0],
                    "status": "agent_queue",
                    "reason": reason,
                    "py_lines": [prologue_at + low, prologue_at + high],
                }
            )
        # DATA sits in the specification part, and is a static
        # initialisation: its assignments go after the prologue, before any
        # statement can read the names. Its own block ids, because the
        # execution-part chunking never saw it.
        for at, statement in enumerate(walk(_specification(node), f03.Data_Stmt), start=1):
            block = f"D{at:03d}"
            span = node_span(statement)
            data_entry: dict[str, Any] = {
                "subprogram": emit_name(subprogram),
                "key": subprogram_key(subprogram),
                "block": block,
                "src_span": [int(span[0] or 0), int(span[1] or 0)],
            }
            before = len(lines)
            try:
                lines.extend(self._data_block(statement, statements, kept_data))
                data_entry["status"] = "mechanical"
            except REFUSED as refusal:
                reason = f"DATA deferred: {refusal}"
                lines.append(f"    # AGENT_QUEUE: {reason}")
                lines.append(f"    raise NotImplementedError({reason!r})")
                data_entry["status"] = "agent_queue"
                data_entry["reason"] = str(refusal)
            data_entry["py_lines"] = [before, len(lines)]
            report.append(data_entry)

        blocks = list(chunk_subprogram(node))

        # The goto regions over the top-level blocks, planned exactly as a
        # statement sequence plans its own (``Statements.region_events``):
        # nested, forward or backward, on any labelled statement. The
        # difference is only that every block keeps its own report entry,
        # rendered at the depth the open regions put it.
        events = statements.region_events([statement for _, statement, _ in blocks])
        open_regions: list[tuple[tuple[str, str], int]] = []
        depth = 1
        for at, (block, statement, span) in enumerate(blocks):
            closed_here: str | None = None
            for event in events.before.get(at, ()):
                if event[0] == "close":
                    opened, outer = open_regions.pop()
                    lines.extend(statements.close_region(opened, outer))
                    depth = outer
                    closed_here = opened[1]
                elif event[0] == "step":
                    lines.extend(statements.step_region(event, depth, open_regions[-1][0][1]))
                else:
                    lines.extend(statements.open_region(event, depth))
                    open_regions.append((event, depth))
                    depth += statements.region_indent(event)
            pad = "    " * depth
            if isinstance(statement, f03.Continue_Stmt) and closed_here == statements.label(
                statement
            ):
                # The label block itself is consumed by the wrapper, but
                # still emits its marker (re-scans of the output key on it).
                lines.append(f"{pad}# {block} <- L{span[0]}-L{span[1]}")
                lines.append(f"{pad}pass  # label block consumed by region")
                report.append(
                    {
                        "subprogram": emit_name(subprogram),
                        "key": subprogram_key(subprogram),
                        "block": block,
                        "src_span": list(span),
                        "status": "mechanical",
                        "py_lines": [len(lines) - 1, len(lines)],
                    }
                )
                continue
            entry: dict[str, Any] = {
                "subprogram": emit_name(subprogram),
                "key": subprogram_key(subprogram),
                "block": block,
                "src_span": list(span),
            }
            start = len(lines)
            # Inside a goto region every line of the block is one level
            # deeper, its marker comment included. The refusing path below
            # worked this out and the accepting one did not, so a region's
            # blocks carried their markers at the outer indent.
            patch = self.patches.get(f"{subprogram['name']}/{block}")
            if patch is not None:
                lines.append(
                    f"{pad}# {block} <- L{span[0]}-L{span[1]} AGENT-PATCHED ({patch['reason']})"
                )
                lines.extend(pad + patched for patched in patch["python"])
                entry["status"] = "agent_patched"
                entry["reason"] = patch["reason"]
                entry["py_lines"] = [start + 1, len(lines)]
                report.append(entry)
                continue
            # A refusal raised inside a nested region leaves the entries its
            # opening pushed (the region and dispatch labels, a DO's exit
            # label) and its depth: the next block would see a region that is
            # not open around it. The block's refusal takes them back.
            open_labels = len(statements.active_labels)
            open_depth = statements.region_depth
            try:
                statements.dropped_reads.clear()
                statements.not_ported.clear()
                statements.stub_noop_calls.clear()
                statements.deferred_sites.clear()
                statements.expressions.assumed_scalar.clear()
                dispatched = set(statements.dispatch)
                # Bound anew for every block: a refusal raised *inside*
                # ``render`` leaves it None, and the in-place path below must
                # not pick up the previous block's body under this block's
                # marker (NJOY's ``covcal``: an internal write deferred in
                # place, then a goto the lowering refuses, in one block).
                body: list[str] | None = None
                body = statements.render(statement, depth)
                if statements.deferred_sites:
                    # A statement inside the construct was refused in place:
                    # the block is a deferred site all the same -- the same
                    # entry, offered to the hook and listed on the queue, as
                    # if the rules had refused it whole -- but the body it
                    # keeps is the translated construct, which raises on the
                    # refused path only, in place of a raise for the block.
                    raise NoRule("; ".join(statements.deferred_sites))
                lines.append(f"{pad}# {block} <- L{span[0]}-L{span[1]}")
                lines.extend(body or [f"{pad}pass"])
                entry["status"] = "mechanical"
                if statements.dropped_reads:
                    entry["dropped_reads"] = sorted(statements.dropped_reads)
                if statements.stub_noop_calls:
                    # Mechanical, but a call in it did nothing on this side:
                    # the report names the stub subroutine so a reader of
                    # the candidate knows the log line (or timer) is gone.
                    entry["stub_noops"] = sorted(statements.stub_noop_calls)
                if statements.not_ported:
                    # Not deferred -- the branch around the raise is kept --
                    # but not translated either, and the report says which.
                    entry["not_ported"] = sorted(statements.not_ported)
                if statements.expressions.assumed_scalar:
                    entry["assumed_scalar"] = sorted(statements.expressions.assumed_scalar)
                if set(statements.dispatch) - dispatched:
                    # A binding on a ``class(...)`` object resolved to the
                    # declared type's implementation: a choice, and the
                    # report says which was made where.
                    entry["dispatch"] = {
                        call: target
                        for call, target in statements.dispatch.items()
                        if call not in dispatched
                    }
            except REFUSED as refusal:
                del statements.active_labels[open_labels:]
                statements.region_depth = open_depth
                # In place only when the construct *was* rendered and the
                # refusal is the one raised above for its deferred sites. A
                # rule refusing a later statement of the same construct --
                # a goto that is not a loop-exit pattern, after an internal
                # write already deferred in place -- leaves no body to keep,
                # and the block is a whole-block raise like any other.
                in_place = body is not None and bool(statements.deferred_sites)
                filled, why_not = self._fill(
                    emit_name(subprogram), block, statement, span, refusal, statements
                )
                if filled is not None:
                    lines.append(
                        f"{pad}# {block} <- L{span[0]}-L{span[1]} "
                        f"AGENT-FILLED ({filled.get('reason', 'no reason given')})"
                    )
                    lines.extend(pad + line for line in filled["python"])
                    # Everything the handler said rides into the report, which
                    # is where a non-deterministic transform's provenance has
                    # to end up -- the model and the prompt, not just the fact
                    # that something answered.
                    entry.update({k: v for k, v in filled.items() if k != "python"})
                    entry["status"] = "agent_filled"
                elif in_place:
                    lines.append(
                        f"{pad}# {block} <- L{span[0]}-L{span[1]} AGENT_QUEUE (in place): {refusal}"
                    )
                    lines.extend(body or [])
                    entry["status"] = "agent_queue"
                    entry["reason"] = str(refusal)
                    entry["in_place"] = True
                    if statements.dropped_reads:
                        entry["dropped_reads"] = sorted(statements.dropped_reads)
                    if why_not:
                        entry["handler_error"] = why_not
                else:
                    lines.append(f"{pad}# {block} <- L{span[0]}-L{span[1]} AGENT_QUEUE: {refusal}")
                    lines.append(f"{pad}raise NotImplementedError({str(refusal)!r})  # {block}")
                    entry["status"] = "agent_queue"
                    entry["reason"] = str(refusal)
                    if why_not:
                        entry["handler_error"] = why_not
            entry["py_lines"] = [start + 1, len(lines)]
            report.append(entry)
            for _ in events.after.get(at, ()):
                opened, outer = open_regions.pop()
                lines.extend(statements.close_region(opened, outer))
                depth = outer

        tail = statements.returned_value()
        last_code = next(
            (line for line in reversed(lines) if line.strip() and not line.strip().startswith("#")),
            "",
        )
        # Only a function-level return (indent exactly 4) may stand in for the
        # final one. A return nested in a branch used to match via .strip(),
        # and the path that skipped the branch fell off the end returning
        # None (the translator's T45 rule, hetfrz_classnuc_calc).
        if not last_code.startswith("    return"):
            lines.append(f"    return {tail}" if tail else "    return")
        lines.append("")
        if saved:
            if not _rename_saved(lines, {pysafe(n): kept for n, (kept, _) in saved.items()}):
                raise _SavedNotKept
            self.saved_names.update({kept: local.lower() for local, (kept, _) in saved.items()})
        self.saved_inits[name] = eqv_buffers + [
            f"{kept} = {value}" for kept, value in saved.values()
        ]
        return lines, report

    @staticmethod
    def _data_block(statement: Any, statements: Statements, kept: set[str]) -> list[str]:
        """A DATA statement's assignments: every call, or the first only.

        DATA initializes what it names once, before the first call, and the
        objects are SAVEd by it. For objects the body never changes, running
        the assignments at every entry is the same thing; for ones it does
        change, they run under ``_fresh``. A statement naming both kinds would need splitting,
        and is refused.
        """
        objects: set[str] = set()
        for group in walk(statement, f03.Data_Stmt_Object_List):
            objects.update(str(r.children[0]).lower() for r in walk(group, f03.Part_Ref))
            objects.update(
                str(item).lower()
                for item in getattr(group, "children", ())
                if isinstance(item, f03.Name)
            )
        changed = objects & kept
        if not changed:
            return statements.data_statement(statement, 1)
        if changed != objects:
            raise NoRule(
                f"DATA initializes {', '.join(sorted(changed))}, which the body changes, "
                f"beside {', '.join(sorted(objects - changed))}, which it does not"
            )
        return ["    if _fresh:", *statements.data_statement(statement, 2)]

    def _saved_locals(
        self, subprogram: dict[str, Any], semantics: Semantics, statements: Statements
    ) -> dict[str, tuple[str, str]]:
        """``{local: (module-level name, initial value)}`` for the SAVEd locals.

        A local named by a SAVE statement, a bare SAVE, the SAVE attribute
        or given an initializer (the frontend's ``saved``) keeps between
        calls what the last call left: NJOY's ``sigcoh`` sets ``k``,
        ``recon`` and ``scon`` on its ``e = 0`` call and reads them on every
        later one. Such a local is the candidate's module state, named
        ``<sub>__<local>`` as the recorder writes it, and its first value is
        the one the prologue gave it on every call before: the initializer,
        or the UB-guard zero. Only a value computable where the module loads
        -- no dummy, local or local parameter in it -- is kept; any other
        local stays a per-call local as before.

        A local a DATA statement initializes is SAVEd by it (F2018 8.6.7),
        and an allocatable one keeps its allocation; both are kept where the
        body changes them. The DATA assignments then run on the first call
        only (``_data_block``)."""
        own = (
            {str(a["name"]) for a in subprogram["args"]}
            | {str(loc["name"]) for loc in subprogram.get("locals") or ()}
            | {str(p["name"]) for p in subprogram["local_parameters"]}
        )
        own_py = {pysafe(n) for n in own}
        parameter_names = {p["name"] for p in subprogram["local_parameters"]}
        prefix = emit_name(subprogram)
        out: dict[str, tuple[str, str]] = {}
        for local in subprogram.get("locals") or ():
            if not (local.get("saved") or local.get("data")):
                continue
            if (local.get("data") or local.get("allocatable")) and not local.get("written"):
                continue
            if local["name"] in parameter_names or self._types_an_intrinsic(local, statements):
                continue
            if str(local["dtype"]) not in SAVED_DTYPES:
                continue
            emitted = self._local(local, semantics, statements, [])
            if len(emitted) != 1:
                continue
            target = f"    {pysafe(local['name'])} = "
            if not emitted[0].startswith(target):
                continue
            value, _, note = emitted[0][len(target) :].partition("  #")
            value = value.strip()
            try:
                tree = ast.parse(value, mode="eval")  # the value alone, not its note
            except SyntaxError:
                continue
            if any(isinstance(n, ast.Name) and n.id in own_py for n in ast.walk(tree)):
                continue
            note = f"  # SAVEd local;{note}" if note else "  # SAVEd local"
            out[str(local["name"])] = (pysafe(f"{prefix}__{local['name']}"), value + note)
        return out

    def _is_caller_buffer(self, argument: dict[str, Any]) -> bool:
        """Whether this formal is an OUT array the caller supplies (#36)."""
        return bool(argument.get("buffer") and self.buffer_out_arrays)

    def _passes(self, argument: dict[str, Any]) -> bool:
        """Whether this formal is a Python parameter of the emitted def."""
        return argument["intent"] in ("IN", "INOUT", "UNKNOWN") or self._is_caller_buffer(argument)

    def signature(self, subprogram: dict[str, Any]) -> str:
        """The ``def`` line: in-arguments positionally, optionals as
        keywords, optional outputs as their ``want_<name>`` sentinels.

        An intent(out) array marked ``buffer`` is a parameter too, when the
        caller-buffer convention is on: the caller owns its storage, and this
        subprogram cannot size it.
        """
        positional: list[str] = []
        keyword: list[str] = []
        kept = self._kept_outs
        for argument in subprogram["args"]:
            if Statements.is_optional_output(argument):
                keyword.append(f"want_{argument['name']}=False")
            elif argument["name"].lower() in kept:
                # An OUT scalar a path leaves unassigned keeps the caller's
                # value (gfortran's storage): the caller may hand it in, and
                # without it the UB-guard zero stands as before.
                keyword.append(f"{pysafe(argument['name'])}={kept[argument['name'].lower()]}")
            elif self._passes(argument):
                (keyword if argument["optional"] else positional).append(
                    pysafe(argument["name"]) + ("=None" if argument["optional"] else "")
                )
        # Host association: an internal procedure receives the host variables
        # it touches as trailing parameters.
        positional.extend(pysafe(hv) for hv in subprogram.get("host_vars") or ())
        return f"def {pysafe(emit_name(subprogram))}({', '.join(positional + keyword)}):"

    # -- the determinizing prologue -------------------------------------------

    def _result_initializer(
        self, subprogram: dict[str, Any], semantics: Semantics, statements: Statements
    ) -> list[str]:
        """A function result is undefined until assigned; a path that never
        assigns it -- a SELECT CASE with no matching branch -- is UB in
        Fortran. Pre-initializing is a documented UB-only deviation."""
        if subprogram["kind"] != "function":
            return []
        lines = []
        # The emitted spelling, not the source one: ``result(lambda)`` is
        # legal Fortran, and every other mention of the result is renamed.
        result = pysafe(subprogram["result"])
        if subprogram.get("result_dims"):
            # Each extent is ``ub - lb + 1``, as for any declared array:
            # ``w(0:n-1)`` holds n elements, not n - 1.
            shape = ", ".join(
                self._extent(d, statements) if d.get("ub") else "1"
                for d in subprogram["result_dims"]
            )
            # In the result's own dtype, and returned instead of falling
            # through to the scalar initializers below. Both halves were wrong
            # for ``integer :: b(size(a))``: the buffer came back float64, and
            # the ``b = 0`` that the separate int branch below then appended
            # rebound the name to a scalar, so the first store into the result
            # raised TypeError. allocated_dtype carries the kind through and
            # refuses a dtype it cannot map rather than defaulting to float64.
            try:
                dtype = allocated_dtype(subprogram["result_dtype"])
            except REFUSED as refusal:
                reason = f"result {subprogram['result']}: allocation refused ({refusal})"
                return [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ]
            return [f"    {result} = np.zeros(({shape},), dtype={dtype})"]
        if subprogram["result_dtype"] in ("float64", "float32"):
            lines.append(f"    {result} = 0.0")
        elif subprogram["result_dtype"] in ("complex128", "complex64"):
            lines.append(f"    {result} = {SCALAR_ZEROS[subprogram['result_dtype']]}")
        if subprogram["result_dtype"] in ("int32", "int64"):
            lines.append(f"    {result} = 0")
        if subprogram["result_dtype"] == "bool":
            lines.append(f"    {result} = False")
        if subprogram["result_dtype"] == "str":
            lines.append(f"    {result} = ''")
        derived = DERIVED.match(str(subprogram["result_dtype"]))
        if derived is not None:
            type_name = derived.group(1).lower()
            constructor = (
                f"_make_{type_name}()" if type_name in semantics.types else "_new_derived()"
            )
            lines.append(f"    {result} = {constructor}")
        return lines

    def _prologue(
        self,
        subprogram: dict[str, Any],
        semantics: Semantics,
        statements: Statements,
        refusals: list[tuple[str, int, int]] | None = None,
        saved: frozenset[str] = frozenset(),
        result: list[str] | None = None,
    ) -> list[str]:
        # Policy: a refusal is never a comment. Every site below records its
        # reason (the caller turns them into agent_queue report entries) and
        # emits a raise, so partial translation can neither pass a gate nor
        # compute quietly wrong numbers at runtime. Each recorded refusal is
        # ``(reason, low, high)``: the reason and the half-open span, in the
        # returned lines, that it emitted.
        if refusals is None:
            refusals = []
        lines: list[str] = []

        def _emit(emitted: list[str], pending: list[str]) -> None:
            low, high = len(lines), len(lines) + len(emitted)
            lines.extend(emitted)
            for reason in pending:
                refusals.append((reason, low, high))

        # A routine declared past double precision (``real(qp)``) is refused
        # whole, before anything of it is emitted: the body would compute the double
        # where the Fortran carries the wider kind at every store. The kind
        # is a deferred entity of the tree, and this routine is where it is
        # used; the rest of the module translates around it.
        wide = _extended_precision_entities(subprogram)
        if wide and not statements.wide_locals:
            reason = (
                f"extended-precision subprogram: {', '.join(wide)}; "
                "this translation has no arithmetic wider than double precision"
            )
            _emit(
                [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ],
                [reason],
            )
            return lines

        # Local PARAMETERs, as local assignments (matches Fortran scope).
        own_parameters = frozenset(p["name"].lower() for p in subprogram["local_parameters"])
        # #47: a character parameter is the value the frontend folded and
        # fitted to its declared length, referenced from the constants module
        # rather than re-rendered here -- the token pass below would
        # upper-case 'maxi' and let a Fortran // through as Python's.
        folded = {
            (str(rec["subprogram"]).lower(), str(rec["name"]).lower()): rec
            for rec in self.constants.get("local_parameters", ())
        }
        this = str(subprogram.get("name", "")).lower()

        def _parameter(parameter: dict[str, Any]) -> None:
            initializer = parameter.get("init_expr", "0")
            if initializer is None:
                return
            name = pysafe(parameter["name"])
            rec = folded.get((this, parameter["name"].lower()))
            if rec is not None and rec["kind"] == "str":
                lines.append(f"    {name} = {rec['const']}")
                return
            if rec is not None and str(rec["payload"]).startswith("character expression"):
                lines.append(
                    f"    {name} = None  # AGENT_QUEUE: local parameter "
                    f"{parameter['name']} ({rec['payload']})"
                )
                return
            single = (
                rec is not None and rec["kind"] == "real32" and rec.get("dtype") == "float64"
            ) or (
                parameter.get("dtype") == "float64"
                and REAL_TEXT.fullmatch(initializer.strip()) is not None
                and is_default_real(initializer.strip())
                and self._default_real() != "float64"
            )
            if single:
                # ``real(r8), parameter :: prandtl = 0.72``: a default-kind
                # literal is single precision, and the compiler stores the
                # single, widened -- 0.7200000286102295, not 0.72. The
                # constants pass classified it (``_storage`` -> ``single``);
                # rendering the decimal text into a float64 changed the
                # number by 4e-8, which ELM's leaf boundary-layer
                # resistance carried to its output at 2.6e-8.
                literal = initializer.strip().replace(" ", "").lower().replace("d", "e")
                lines.append(
                    f"    {name} = np.float64(np.float32('{literal}'))"
                    "  # default-kind literal, stored as the single it is"
                )
                return
            try:
                value = self._parameter_value(
                    initializer.strip(), own_parameters, statements, parameter.get("dtype")
                )
            except REFUSED as refusal:
                reason = f"local parameter {parameter['name']} ({refusal}): {initializer.strip()}"
                _emit(
                    [
                        f"    # AGENT_QUEUE: {reason}",
                        f"    raise NotImplementedError({reason!r})",
                    ],
                    [reason],
                )
                return
            if parameter.get("dtype") == "float32" and not value.startswith(("_f4(", "'", '"')):
                # a real(4) PARAMETER holds the binary32 its initializer
                # rounds to, scalar or array (MODIS's ``ice_coefficients =
                # (/ 0.7432, 4.5563e-3, -2.8697e-5 /)``), not the decimal's double
                value = f"_f4({value})"
            lines.append(f"    {name} = {value}")

        # A local PARAMETER a dummy's or the result's extent names (``a(n, m)``,
        # ``t(m * 2)``, ``m = nb + 1``) is defined before anything below reads
        # that extent -- the result's allocation (``result``, which the caller
        # hands over in that case), the sequence views, the OUT allocations --
        # with the parameters its own initializer names (declaration order is
        # dependency order); the rest follow the allocations as before.
        extents = self._extent_parameters(subprogram)
        for parameter in subprogram["local_parameters"]:
            if parameter["name"].lower() in extents:
                _parameter(parameter)
        lines.extend(result or [])

        if self.sequence_views:
            for argument in subprogram["args"]:
                lines.extend(self._sequence_view(argument, statements))

        # First, because an extent below may be asked of an array whose
        # lower bound it holds (``ubound(a, 1)`` sizing an automatic local).
        lines.extend(self._entry_bounds(subprogram, statements))

        # intent(out)-only arguments are NOT parameters (return convention):
        # the function owns their buffers. Arrays go through
        # ``undefined_array`` and scalars get the UB-guard zero.
        kept = self._kept_outs
        for argument in subprogram["args"]:
            if argument["intent"] != "OUT" or self._is_caller_buffer(argument):
                # A buffer argument arrives already allocated; allocating a
                # fresh one here would write the caller's result into an array
                # the caller never sees.
                continue
            if argument["name"].lower() in kept:
                continue  # a parameter whose default is the UB-guard zero

            pending: list[str] = []
            _emit(
                self._out_argument(argument, subprogram, semantics, statements, pending),
                pending,
            )
        for parameter in subprogram["local_parameters"]:
            if parameter["name"].lower() not in extents:
                _parameter(parameter)
        parameter_names = {p["name"] for p in subprogram["local_parameters"]}
        for local in subprogram["locals"]:
            if local["name"] in parameter_names or local["name"] in saved:
                continue  # a SAVEd local is initialised once, at module level
            if local["name"].lower() in statements.wide_locals:
                # Never carried as a double: every statement naming it is a
                # refusal, and the name is bound to nothing a number can use.
                lines.append(f"    {pysafe(local['name'])} = None  # extended-precision local")
                continue
            if self._types_an_intrinsic(local, statements):
                continue
            pending = []
            _emit(self._local(local, semantics, statements, pending), pending)
        return lines

    @staticmethod
    def _extent_parameters(
        subprogram: dict[str, Any], dims: list[dict[str, Any]] | None = None
    ) -> frozenset[str]:
        """The local PARAMETERs that ``dims`` name -- by default a dummy's
        bounds and the result's -- and those their own initializers name
        (COSP2's ``cosp_cldfrac``: ``lidarcldtemp(Npoints, Ntemp, 5)``,
        ``Ntemp = 40`` local), lower-cased."""
        initializers = {
            str(p["name"]).lower(): str(p.get("init_expr") or "")
            for p in subprogram["local_parameters"]
        }
        if dims is None:
            dims = [d for argument in subprogram["args"] for d in argument.get("dims") or []]
            dims += subprogram.get("result_dims") or []
        named: set[str] = set()
        texts = [f"{d.get('lb') or ''} {d.get('ub') or ''}" for d in dims]
        while texts:
            for word in re.findall(r"[A-Za-z_]\w*", texts.pop()):
                name = word.lower()
                if name in initializers and name not in named:
                    named.add(name)
                    texts.append(initializers[name])
        return frozenset(named)

    @staticmethod
    def _types_an_intrinsic(local: dict[str, Any], statements: Statements) -> bool:
        """Whether ``real(8) :: abs`` types an INTRINSIC rather than declaring
        a local.

        F77 let a program give an intrinsic a type without shadowing it, and
        the declaration reads identically to a scalar local. The body settles
        it: a name it calls and never assigns is the intrinsic, and giving it
        a prologue ``abs = 0.0`` shadows the builtin, so every later ``abs(x)``
        raises "float object is not callable" rather than anything this file
        would notice.
        """
        name = local["name"]
        return (
            not local.get("dims")
            and name not in statements.assigned_names
            and name in statements.called_names
            and (name in ELEMENTAL_SCALAR or name in ELEMENTAL_ARRAY or name in REDUCTIONS)
        )

    def component_shape(self, component: dict[str, Any]) -> str | None:
        """A derived-type component's allocation shape, or None.

        Module scope, so no subprogram-local name applies: an extent is a
        digit or a constant reachable here -- a module parameter, a
        use-imported one, a companion's global. Anything else leaves the
        component None in the factory rather than a guessed size.
        """
        tables = (
            {p["name"]: p["name"].upper() for p in self.record["module_parameters"]},
            self.use_parameters,
            self.companion_globals,
        )

        def constant(text: str) -> str | None:
            # digits, + - * and parentheses over constants reachable here
            # (``state(0:blockSize - 1)``): anything else is no extent
            out = []
            for token in re.findall(r"[a-z_]\w*|\d+|\S", text.strip().lower()):
                if re.fullmatch(r"\d+|[-+*()]", token):
                    out.append(token)
                    continue
                found = next((t[token] for t in tables if token in t), None)
                if found is None or not re.fullmatch(r"[a-z_]\w*", token):
                    return None
                out.append(found)
            return " ".join(out) or None

        extents = []
        for dim in component.get("dims") or []:
            if not dim.get("ub"):
                return None
            ub = constant(dim["ub"])
            lb = constant(dim["lb"]) if dim.get("lb") not in (None, "1") else "1"
            if ub is None or lb is None:
                return None
            # an explicit lower bound is the extent's: ``0:n-1`` holds n
            extents.append(ub if lb == "1" else f"({ub}) - ({lb}) + 1")
        return ", ".join(extents) or None

    def _out_argument(
        self,
        argument: dict[str, Any],
        subprogram: dict[str, Any],
        semantics: Semantics,
        statements: Statements,
        refusals: list[str] | None = None,
    ) -> list[str]:
        if refusals is None:
            refusals = []
        name = pysafe(argument["name"])
        if argument.get("optional"):
            dims = argument.get("dims")
            if dims and all(d["ub"] is not None for d in dims):
                # A present optional is the actual: an array of the declared
                # shape the body may define (MFC's ``Re_K(2)``, set to the
                # default before anything reads it). Storage when the caller
                # wants it, ``None`` when absent -- an absent one is never
                # referenced. It was ``None`` either way, and the first
                # ``re_k[...] = ...`` of a present one raised.
                try:
                    shape = ", ".join(self._extent(d, statements) for d in dims)
                    dtype = allocated_dtype(argument["dtype"])
                except REFUSED:
                    return [f"    {name} = None  # optional OUT: may not be assigned"]
                storage = undefined_array(self, f"({shape},)", dtype)
                return [
                    f"    {name} = {storage} if want_{argument['name']} else None"
                    "  # optional OUT: the actual's storage when present"
                ]
            if dims:
                value = "None"
            elif argument["dtype"] in ("float64", "float32"):
                value = "0.0"
            elif argument["dtype"] in ("int32", "int64"):
                value = "0"
            elif argument["dtype"] in ("complex128", "complex64"):
                value = SCALAR_ZEROS[argument["dtype"]]
            else:
                value = "None"
            return [f"    {name} = {value}  # optional OUT: may not be assigned"]
        dims = argument.get("dims")
        if dims and any(d["ub"] is None for d in dims):
            # An assumed-shape OUT: Fortran takes the extent from the actual;
            # the convention here allocates inside, borrowing the shape of a
            # same-rank assumed-shape IN argument.
            donor = next(
                (
                    other["name"]
                    for other in subprogram["args"]
                    if other["intent"] in ("IN", "INOUT")
                    and len(other.get("dims") or []) == len(dims)
                    and any(d["ub"] is None for d in other["dims"])
                ),
                None,
            )
            if donor is None:
                # An allocatable OUT with no donor: None, so that translated
                # allocated() -> `is not None` checks keep working.
                return [f"    {name} = None  # out-arg: assumed shape, no donor"]
            try:
                dtype = allocated_dtype(argument["dtype"])
            except REFUSED as refusal:
                reason = f"out-arg {argument['name']}: allocation refused ({refusal})"
                refusals.append(reason)
                return [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ]
            shape = f"np.shape({pysafe(donor)})"
            return [f"    {name} = {undefined_array(self, shape, dtype)}"]
        if dims and all(d["ub"] is not None for d in dims):
            try:
                shape = ", ".join(self._extent(d, statements) for d in dims)
            except REFUSED as refusal:
                reason = f"out-arg {argument['name']}: allocation refused ({refusal})"
                refusals.append(reason)
                return [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ]
            try:
                dtype = allocated_dtype(argument["dtype"])
            except REFUSED as refusal:
                reason = f"out-arg {argument['name']}: allocation refused ({refusal})"
                refusals.append(reason)
                return [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ]
            return [f"    {name} = {undefined_array(self, f'({shape},)', dtype)}"]
        if not dims and argument["dtype"] in ("float64", "float32"):
            return [f"    {name} = 0.0"]
        if not dims and argument["dtype"] in ("int32", "int64"):
            return [f"    {name} = 0"]
        if not dims and argument["dtype"] in ("complex128", "complex64"):
            return [f"    {name} = {SCALAR_ZEROS[argument['dtype']]}"]
        if not dims and argument["dtype"] == "bool":
            return [f"    {name} = False"]
        if not dims and argument["dtype"] == "str":
            # Undefined on entry, and still of its declared length: blanks.
            # A ``len=*`` one has the caller's length, which the return
            # convention never hands in; it is left unbound as before.
            blank = self._blank({"name": argument["name"]}, statements)
            return [f"    {name} = {blank}"] if blank != "''" else []
        derived = DERIVED.match(str(argument["dtype"]))
        if not dims and derived is not None:
            # An INTENT(OUT) derived-type dummy is a fresh object at entry:
            # Fortran says the callee sees it undefined, and the return
            # convention makes the callee its owner. It was falling through
            # to nothing, so the body's first ``cart2%x = ...`` ran against
            # whatever the caller passed -- or against a name never bound.
            type_name = derived.group(1).lower()
            components = semantics.types.get(type_name) or {}
            unresolved = next(
                (
                    component_name
                    for component_name, component in components.items()
                    if component.get("dims")
                    and not component.get("allocatable")
                    and not component.get("pointer")
                    and self.component_shape(component) is None
                ),
                None,
            )
            if unresolved is not None:
                # A fixed-shape component whose extent no module-scope name
                # resolves would materialize as None and read as absent.
                # Queue it; never guess a size.
                reason = (
                    f"out-arg {argument['name']}: INTENT(OUT) derived-type dummy not "
                    f"materialized at function entry (type({type_name})%{unresolved} "
                    "dims not statically resolvable)"
                )
                refusals.append(reason)
                return [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ]
            constructor = (
                f"_make_{type_name}()" if type_name in semantics.types else "_new_derived()"
            )
            return [f"    {name} = {constructor}"]
        return []

    def _local(
        self,
        local: dict[str, Any],
        semantics: Semantics,
        statements: Statements,
        refusals: list[str] | None = None,
    ) -> list[str]:
        if refusals is None:
            refusals = []
        name = pysafe(local["name"])
        dims = local.get("dims")
        if dims:
            if any(d["ub"] is None for d in dims):
                # Allocatable: None until its Allocate_Stmt (allocated() rule).
                return [f"    {name} = None"]
            try:
                extents = [self._automatic_extent(d, statements) for d in dims]
            except REFUSED as refusal:
                reason = f"local array {local['name']}: extent not resolvable ({refusal})"
                refusals.append(reason)
                return [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ]
            shape = ", ".join(extents)
            derived = DERIVED.match(str(local["dtype"]))
            if derived is not None:
                # An array of a derived type: the elements exist the moment
                # the array does, so they are constructed here rather than
                # left as the ``None``s an object ``np.empty`` would hold.
                filled = derived_array(derived.group(1).lower(), extents, semantics.types)
                if filled is not None:
                    return [f"    {name} = {filled}"]
            initializer = local.get("init_expr")
            if initializer and local["dtype"] in ("float64", "float32", "int32", "int64", "bool"):
                value = self._initialised_array(
                    str(initializer).strip(), local["dtype"], shape, semantics, statements
                )
                if value is not None:
                    return [f"    {name} = {value}  # declared initializer"]
            try:
                dtype = allocated_dtype(local["dtype"])
            except REFUSED as refusal:
                reason = f"local array {local['name']}: allocation refused ({refusal})"
                refusals.append(reason)
                return [
                    f"    # AGENT_QUEUE: {reason}",
                    f"    raise NotImplementedError({reason!r})",
                ]
            if local["dtype"] == "str":
                # A CHARACTER array of a known length: its elements are that
                # many blanks, not the zeros an object ``np.zeros`` holds.
                blank = self._blank({"name": local["name"]}, statements)
                if blank != "''":
                    return [f"    {name} = np.full(({shape},), {blank}, dtype=object)"]
            return [f"    {name} = {undefined_array(self, f'({shape},)', dtype)}"]
        if local.get("array_spec"):
            return []
        derived = DERIVED.match(str(local["dtype"]))
        if derived is not None:
            type_name = derived.group(1).lower()
            constructor = (
                f"_make_{type_name}()" if type_name in semantics.types else "_new_derived()"
            )
            return [f"    {name} = {constructor}"]
        initializer = local.get("init_expr")
        if initializer and local["dtype"] in ("float64", "float32", "int32", "int64", "bool"):
            # ``real(r8) :: minlwp = -2._r8``: the declaration's value, not
            # the UB-guard zero. (Fortran also SAVEs such a local; a value
            # the body never changes is the same on every call, and one it
            # does change is a deviation this note is the record of.)
            own = frozenset(p["name"].lower() for p in semantics.subprogram["local_parameters"])
            try:
                value = self._parameter_value(
                    str(initializer).strip(), own, statements, local["dtype"]
                )
            except REFUSED as refusal:
                value = None
                note = f"  # initializer not translated ({refusal})"
            if value is not None:
                return [f"    {name} = {value}  # declared initializer"]
        else:
            note = ""
        if local["dtype"] in ("float64", "float32"):
            return [f"    {name} = 0.0{note}"]
        if local["dtype"] in ("int32", "int64"):
            return [f"    {name} = 0{note}"]
        if local["dtype"] in ("complex128", "complex64"):
            return [f"    {name} = {SCALAR_ZEROS[local['dtype']]}{note}"]
        if local["dtype"] == "bool":
            return [f"    {name} = False{note}"]
        if local["dtype"] == "str":
            return [f"    {name} = {self._blank(local, statements)}"]
        return []

    def _initialised_array(
        self,
        text: str,
        dtype: str,
        shape: str,
        semantics: Semantics,
        statements: Statements,
    ) -> str | None:
        """A local array declared with an initializer, as that array.

        ``real(wp),dimension(7) :: c = [ ... ]`` and NJOY's
        ``real(kr),dimension(8)::xg=(/.../)``, ``dimension(10,4)::qw=
        reshape((/.../),(/10,4/))`` are lookup tables, not the UB-guard zeros
        the bare-array branch would leave: gnrl summed its quadrature weights
        as zeros and returned 0.0 on every recorded call. Either constructor
        spelling is one ``[ ... ]`` constructor, rendered like a local
        parameter so its literals carry the compiler's precision; a
        constructor under a call or an expression (``reshape``) goes the
        parameter's parse path; a scalar initializer fills the whole array
        (``dimension(5) :: w = 1``). The array is built at the declared
        dtype. (Fortran also SAVEs such a local, which a table the body never
        writes does not need.) ``None`` -- the zeros, as before -- where the
        initializer has no rendering.
        """
        whole = ARRAY_CONSTRUCTOR.fullmatch(text)
        # One constructor, not an expression over two: ``(/1,2/) + (/3,4/)``
        # also spans ``(/`` to ``/)``, and its "body" holds the others'.
        if whole is not None and "(/" not in whole.group(1) and "/)" not in whole.group(1):
            text = f"[{whole.group(1)}]"
        own = frozenset(p["name"].lower() for p in semantics.subprogram["local_parameters"])
        try:
            value = self._parameter_value(text, own, statements, dtype)
            spelled = allocated_dtype(dtype)
        except REFUSED:
            return None
        if "(/" not in text and "[" not in text:
            return f"np.full(({shape},), {value}, dtype={spelled})"
        if text.startswith("[") and not value.startswith("np.array("):
            return None
        if value.endswith(f", dtype={spelled})") or (
            dtype == "float64" and value.startswith("np.array([") and value.endswith("])")
        ):
            return value
        return f"np.array({value}, dtype={spelled})"

    def _parameter_value(
        self,
        text: str,
        local_parameters: frozenset[str] = frozenset(),
        statements: Statements | None = None,
        dtype: str | None = None,
    ) -> str:
        """A local parameter's initializer, as something Python can evaluate.

        The token pass below classifies; it does not *parse*, and until this
        wrapper existed it had no way to say so. Every branch of it returns a
        string whether or not that string is Python -- an implied-do array
        constructor came out as upper-cased Fortran inside the emitted
        module, a ``SyntaxError`` that takes the whole file down at import
        rather than the one initializer nobody could read. The check belongs
        here, at the pass's boundary, rather than on any one branch: the
        branch that gets it wrong is by definition the one that did not know
        it was wrong.
        """
        spelled = self._token_parameter_value(
            text, local_parameters, getattr(self, "companion_globals", None), self._default_real()
        )
        if str(dtype or "").startswith("complex"):
            # ``complex(kind = k), parameter :: i = (0.0_k, 1.0_k)``: the
            # token pass spells the literal as its two parts, ``(0.0, 1.0)``,
            # which Python reads as a tuple -- CLUBB's calc_roots then
            # raised ``can't multiply sequence`` at the first use. A
            # two-part literal is the complex it names, at the declared
            # kind; any other complex initializer takes the parse path.
            parts = _COMPLEX_LITERAL.match(spelled)
            ctor = "np.complex64" if dtype == "complex64" else "np.complex128"
            if parts:
                return f"{ctor}(complex({parts.group(1)}, {parts.group(2)}))"
            return f"{ctor}({self._reparsed_parameter_value(text, spelled, statements)})"
        if str(dtype or "").startswith("int") and BARE_DIVISION.search(text):
            # ``integer, parameter :: h(3) = (/1, 2, 3/) / 2``: the token pass
            # has no integer division and rendered a float64 1.5 where
            # Fortran truncates to 1 (ledger #32 row 18). The parse path
            # spells ``_f_int_div`` where it can tell both operands are
            # integers; where an operand is a constant another module
            # defines (ELM's ``irrig_start_time = isecspday/4``) it cannot,
            # and wrote Python's ``/`` -- a float where the body carried an
            # integer, which a JAX ``cond`` refused. An integer constant
            # expression's every quotient is integer division, the rule the
            # declared bounds already apply (``_integer_divisions``).
            if "(/" in text or NEWFORM_ARRAY.search(text.strip()):
                # An array constructor in the quotient: the parse path's
                # elementwise spelling, as before (row 18).
                return self._reparsed_parameter_value(text, spelled, statements)
            # The parameters this module declares REAL: a quotient over one
            # of them is real division, whatever the result's type (#59).
            real_names = frozenset(
                str(p["name"]).lower()
                for p in self.record.get("module_parameters", ())
                if not str(p.get("dtype") or "").startswith(("int", "bool"))
            )
            if _is_expression(spelled) and not _token_pass_guessed(text, spelled):
                # The token pass spells the constants the way the rest of
                # the module does (a use-imported ``isecspday`` upper-cased);
                # its quotient just needs to be the integer one.
                return _integer_divisions(spelled, real_names)
            return _integer_divisions(
                self._reparsed_parameter_value(text, spelled, statements), real_names
            )
        if _is_expression(spelled) and not _token_pass_guessed(text, spelled):
            return spelled
        return self._reparsed_parameter_value(text, spelled, statements)

    @staticmethod
    def _token_parameter_value(
        text: str,
        local_parameters: frozenset[str],
        companion_globals: dict[str, str] | None = None,
        default_real: str = "float32",
    ) -> str:
        """A local parameter's initializer, rendered from its source text.

        Text-level, not node-level: declarations were extracted as text, and
        the pipeline this reproduces rendered them the same way.

        ``local_parameters`` are the names of this subprogram's own
        parameters, which decides the casing of an expression that names one
        -- see the token pass at the end. ``companion_globals`` spells a name
        use-imported from a companion module (``_basic.SMALL``): numfor's
        sorting sets ``Delta = Small`` in three of its specifics, and the
        bare ``SMALL`` the pass made of it was a NameError the first time
        the gate compared them.
        """
        imported = companion_globals or {}
        if text.lower() in (".true.", ".false."):
            return "True" if "true" in text.lower() else "False"
        boz = BOZ_TEXT.fullmatch(text)
        if boz:
            return str(int(boz.group(1), {"Z": 16, "B": 2, "O": 8}[text[0].upper()]))
        if INTEGER_TEXT.fullmatch(text):
            return str(int(text.replace(" ", "")))
        if REAL_TEXT.fullmatch(text):
            # Both exponent letters: fparser hands this text back with the D
            # upper-cased, and np.float64('0.5D0') is a ValueError at run time
            # rather than anything this file would notice.
            exponent = text.replace(" ", "").split("_")[0]
            return "np.float64('" + exponent.replace("d", "e").replace("D", "e") + "')"

        def array_of(constructed: re.Match[str]) -> str:
            items = [strip_kind(item.strip()) for item in constructed.group(1).split(",")]
            if all(re.fullmatch(r"'[^']*'", item) for item in items):
                return f"np.array([{', '.join(items)}])"
            if all(re.fullmatch(r"-?\d+", item.strip()) for item in items):
                return f"np.array([{', '.join(items)}], dtype=np.int32)"
            # An item naming a constant is spelled as the token pass spells
            # any other: CISM's ``glissade_flow_factor`` has ``use
            # glimmer_physcon, only: arrmlh, ...`` in its own body and
            # ``arrfact = (/ arrmlh, arrmll, -actenh / gascon, ... /)``, and
            # the bare ``arrmlh`` the constructor kept was a NameError beside
            # the ``ARRMLH`` the use-imported constants bind.
            items = [IDENTIFIER.sub(case_of, item) for item in items]
            return f"np.array([{', '.join(items)}])"

        bracketed = NEWFORM_ARRAY.fullmatch(text.strip())
        if bracketed:
            literal = _literal_array(bracketed.group(1), default_real)
            if literal is not None:
                return literal

        # A module constant is spelled upper case in the emitted source, and a
        # reference to one of this subprogram's own parameters is not -- that
        # one was emitted as a local assignment just above, under its own
        # name. Uppercasing the whole text bound it to a module constant that
        # does not exist: ``1._r8/hplanck`` came out ``1./HPLANCK`` beside the
        # ``hplanck`` it meant.
        def case_of(match: re.Match[str]) -> str:
            token = match.group()
            if token.lower() in local_parameters:
                return pysafe(token.lower())
            if token.lower() in imported:
                return imported[token.lower()]
            return token.upper()

        constructed = ARRAY_CONSTRUCTOR.search(text)
        if constructed and constructed.span() == (0, len(text)):
            return array_of(constructed)
        if constructed:
            # A constant expression over a constructor (CLUBB's saturation
            # and pdf_closure: ``100._core_rknd * (/ 6.09868993_core_rknd,
            # ... /)``): each constructor as an array where it stands, the
            # rest through the token pass; NumPy is elementwise as Fortran
            # is. A call around one (``reshape((/.../), ...)``) still goes
            # to the parse, by the uppercased-call rule.
            pieces: list[str] = []
            position = 0
            for found in ARRAY_CONSTRUCTOR.finditer(text):
                pieces.append(IDENTIFIER.sub(case_of, strip_kind(text[position : found.start()])))
                pieces.append(array_of(found))
                position = found.end()
            pieces.append(IDENTIFIER.sub(case_of, strip_kind(text[position:])))
            return "".join(pieces)

        return IDENTIFIER.sub(case_of, strip_kind(text))

    @staticmethod
    def _reparsed_parameter_value(text: str, spelled: str, statements: Statements | None) -> str:
        """What the token pass could not classify, read as an expression.

        Reached only once the token pass has produced something that is not
        valid Python, so there is nothing to lose by parsing: the answer is
        either better than the text or it is a refusal, and the text was
        already unusable. The renderer spells an array constructor as
        ``np.array(...)`` itself, so only a bare comprehension -- an
        implied-do standing alone -- needs wrapping; a Fortran array is not a
        Python list.
        """
        if statements is None:
            raise NoRule(f"initializer needs a parse and none was available: {spelled}")
        from recast.fortran._parse import f03

        try:
            node = f03.Expr(text)
        except Exception as exc:  # fparser raises its own hierarchy
            raise NoRule(f"initializer does not parse: {exc}") from exc
        # A literal of a declaration's initializer was never hoisted (the
        # hoisting reads the executable part): CARMA sulfhetnucrate's
        # ``real(kind=f) :: FM = cos(50._f * DEG2RAD)`` was emitted 0.0 with
        # a note, a wrong value in silence. Spelled where it stands, at its kind.
        names = statements.expressions.names
        added = []
        for literal in walk(node, (f03.Real_Literal_Constant, f03.Int_Literal_Constant)):
            spelled_literal = str(literal)
            if spelled_literal in names.literals:
                continue
            base = spelled_literal.split("_")[0]
            if isinstance(literal, f03.Real_Literal_Constant):
                kind = statements.semantics.declared_dtype(literal)
                if kind not in ("float32", "float64"):
                    continue
                exact = base.lower().replace("d", "e")
                names.literals[spelled_literal] = f"np.{kind}({exact!r})"
            else:
                names.literals[spelled_literal] = str(int(base))
            added.append(spelled_literal)
        try:
            rendered = statements.expressions.render(node)
        finally:
            for spelled_literal in added:
                del names.literals[spelled_literal]
        if rendered.startswith("[") and rendered.endswith("]"):
            rendered = f"np.array({rendered})"
        if not _is_expression(rendered):
            raise NoRule(f"initializer did not render as an expression: {rendered}")
        return rendered

    # -- declared extents -----------------------------------------------------

    def _sequence_view(self, argument: dict[str, Any], statements: Statements) -> list[str]:
        """Sequence association: an explicit-shape rank-1 dummy is the leading
        elements of its actual, which may be longer. CVMix's
        ``cvmix_update_wrap(old_vals, nlev, ..., Tdiff_out, ...)`` declares
        ``Tdiff_out(nlev+1)`` and is handed a driver's ``max_nlev+1`` column:
        the body assigning ``Tdiff_out = new_Tdiff`` broadcast ``(123,)`` into
        ``(151,)``. The body works on the view of the leading elements, which
        writes through to the actual; the whole actual is what goes back
        (``Statements.sequence_full``), the caller rebinding its name to it.
        Assumed-shape, assumed-size, allocatable and pointer dummies, and an
        OUT array the function allocates itself, keep their actual."""
        dims = argument.get("dims") or []
        if len(dims) != 1 or argument.get("allocatable") or argument.get("pointer"):
            return []
        if str(argument.get("dtype")) not in ("float64", "float32", "int32", "bool"):
            return []
        if argument.get("intent") == "OUT" and not self._is_caller_buffer(argument):
            return []
        if str(dims[0].get("ub") or "").strip() in ("", "*", ":"):
            return []
        try:
            extent = self._extent(dims[0], statements)
        except REFUSED:
            return []
        name = pysafe(argument["name"])
        held = f"_f_whole_{name}"
        statements.sequence_full[name] = held
        return [
            f"    {held} = {name}",
            f"    if {name} is not None and np.ndim({name}) == 1 and np.size({name}) > ({extent}):",
            f"        {name} = {name}[: ({extent})]",
        ]

    @staticmethod
    def _extent(dim: dict[str, Any], statements: Statements) -> str:
        """The length of a declared dimension: ``ub - lb + 1``."""
        if dim["ub"] is None:
            raise NoRule("extent of assumed/deferred dim")
        upper = statements.bound(dim["ub"])
        lower = dim.get("lb")
        if lower in (None, "1", ":"):
            return upper
        return f"({upper}) - ({statements.bound(lower)}) + 1"

    @staticmethod
    def _entry_bounds(subprogram: dict[str, Any], statements: Statements) -> list[str]:
        """The lower bounds of the explicit-shape dummies and automatic
        locals that the body could move, read into locals on entry.

        ``real(8), intent(in) :: a(-n:n)`` of an ``intent(inout) :: n``: the
        bounds are n's value on entry, whatever the body later stores in n
        (F2018 10.1.11), and ``a(0)`` after ``n = n + 1`` is still the middle
        element. Spelled from the text at each use, it was ``a(1)``
        (FNP-D0049). ``Expressions.capture_bounds`` says which, and makes
        every later subscript and inquiry read the local. A bound the
        emitter cannot spell is left to refuse where it is used.
        """
        expressions = statements.expressions
        semantics = statements.semantics
        lines: list[str] = []
        for entity in [*subprogram["args"], *(subprogram.get("locals") or ())]:
            name = str(entity["name"]).lower()
            dims = entity.get("dims")
            if not dims or name in expressions.allocated_bounds:
                continue
            if not any(captured(d.get("lb"), semantics) for d in dims):
                continue
            try:
                spelled = [
                    expressions.bound(str(d["lb"])) if captured(d.get("lb"), semantics) else ""
                    for d in dims
                ]
            except REFUSED:
                continue
            bounds, assignments = expressions.capture_bounds(name, dims, spelled)
            expressions.allocated_bounds[name] = bounds
            lines.extend(f"    {assignment}" for assignment in assignments)
        return lines

    @staticmethod
    def _blank(entity: dict[str, Any], statements: Statements) -> str:
        """The UB-guard value of a CHARACTER scalar: its length in blanks.

        A ``character(len=10)`` variable holds ten characters whether or not
        it has been assigned, and ``len`` of it is 10 before the first store
        as after it (FNP-D0021). A declared initializer that is a character
        literal is that literal, fitted to the length; a length nothing
        here can evaluate keeps the empty string it always had.
        """
        length = statements.character_length(entity["name"])
        initializer = str(entity.get("init_expr") or "").strip()
        value = ""
        if CHARACTER_LITERAL.fullmatch(initializer):
            value = initializer[1:-1].replace(initializer[0] * 2, initializer[0])
        if length is None:
            return repr(value)
        if length.isdigit():
            return repr(value.ljust(int(length))[: int(length)])
        return f"({value!r}).ljust({length})[:{length}]"

    @classmethod
    def _automatic_extent(cls, dim: dict[str, Any], statements: Statements) -> str:
        """A local array's declared extent, kept off zero's far side.

        ``real(8) :: w(lo:hi)`` with ``hi < lo`` is an automatic array of
        zero size on that axis (F2018 8.5.8.2), as ``w(m)`` is with
        ``m < 0``. The prologue allocated it with the bare extent, and NumPy
        refuses a negative dimension: ``w(-n:n)`` entered with ``n = -1``
        raised ValueError where gfortran runs on with an empty ``w``
        (FNP-D0050). The rule is ALLOCATE's (``_allocated_extent``): clamp
        at zero, except where the extent cannot go below it -- integer
        literals that bound a non-negative extent, and an upper bound on an
        axis based at one that is ``size(...)``.
        """
        extent = cls._extent(dim, statements)
        upper = str(dim["ub"]).strip()
        lower = str(dim.get("lb") or "1").strip()
        if INTEGER_TEXT.fullmatch(upper) and INTEGER_TEXT.fullmatch(lower):
            if int(upper.replace(" ", "")) - int(lower.replace(" ", "")) + 1 >= 0:
                return extent
        if lower == "1" and EXTENT.fullmatch(upper) and upper.lower().startswith("size"):
            return extent
        return f"max(0, {extent})"


SAVED_DTYPES = frozenset(
    {"float32", "float64", "int32", "int64", "bool", "complex64", "complex128", "str"}
)


class _SavedNotKept(Exception):
    """The emitted function could not be rewritten to keep its SAVEd locals."""


def _rename_saved(lines: list[str], renames: dict[str, str]) -> bool:
    """Rename every reference to a SAVEd local in the emitted function.

    ``lines`` is one function; each ``Name`` whose id is a key of
    ``renames`` becomes its module-level name, in place, so the line count
    and every marker stay where the report put them. False where the text
    does not parse or a nested scope rebinds the name (``nonlocal``), and
    the local is then left per-call."""
    physical: list[tuple[int, int]] = []
    split = [line.split("\n") for line in lines]
    for at, pieces in enumerate(split):
        physical.extend((at, k) for k in range(len(pieces)))
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return False
    edits: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Nonlocal) and set(node.names) & set(renames):
            return False
        if isinstance(node, ast.Name) and node.id in renames:
            where = physical[node.lineno - 1]
            edits.setdefault(where, []).append(
                (node.col_offset, node.end_col_offset or 0, renames[node.id])
            )
    for (at, k), spans in edits.items():
        text = split[at][k].encode()
        for start, end, new in sorted(spans, reverse=True):
            text = text[:start] + new.encode() + text[end:]
        split[at][k] = text.decode()
    for at, pieces in enumerate(split):
        lines[at] = "\n".join(pieces)
    return True


def _nests_too_deep(lines: list[str]) -> bool:
    """Whether Python refuses these lines for static block nesting.

    Only a function that opened a goto region can reach the limit in
    practice, so only one that did is compiled.
    """
    if not any("_FGoto" in line for line in lines):
        return False
    try:
        compile("\n".join(lines), "<subprogram>", "exec")
    except SyntaxError as error:
        return "too many statically nested blocks" in str(error)
    return False


def _specification(node: Any) -> Any:
    """A subprogram's specification part, or an empty list if it has none."""
    return next((c for c in node.children if isinstance(c, f03.Specification_Part)), [])


_OUT_ZEROS = {"float64": "0.0", "float32": "0.0", "int32": "0", "int64": "0", "bool": "False"}
_LEAVES = (f03.Return_Stmt, f03.Goto_Stmt, f03.Computed_Goto_Stmt, f03.Arithmetic_If_Stmt)


def _scalar_outs_left_unassigned(subprogram: dict[str, Any], node: Any) -> dict[str, str]:
    """Each non-optional INTENT(OUT) scalar of intrinsic type a path through
    the body may leave unassigned, with its UB-guard zero.

    gfortran passes the actual by reference and a path that never assigns
    the dummy leaves the caller's storage as it was: FATES's
    ``LeafLayerPhotosynthesis`` returns early in the dark (``par_abs <
    nearzero``) before ``ci`` is assigned, and its Python driver reads back
    the ``c_double`` it reuses, so the dark call reports the previous call's
    ``ci``. Such a scalar is a keyword parameter of the translation (a caller
    that holds the actual's value hands it in; the default is the zero the
    prologue gave it before).

    Definitely assigned means an assignment to the name among the execution
    part's top-level statements before any statement that may leave the body
    or jump (RETURN, GO TO, arithmetic IF, at any depth). Anything else -- an
    assignment only inside a branch, a CALL that may define it -- counts as
    possibly unassigned: the keyword only adds the caller's value as a start.
    """
    wanted = {
        str(a["name"]).lower(): _OUT_ZEROS[str(a["dtype"])]
        for a in subprogram.get("args") or ()
        if a.get("intent") == "OUT"
        and not a.get("optional")
        and not a.get("dims")
        and str(a.get("dtype")) in _OUT_ZEROS
    }
    if not wanted:
        return {}
    assigned: set[str] = set()
    for part in (c for c in node.children if isinstance(c, f03.Execution_Part)):
        for statement in part.children:
            if isinstance(statement, f03.Assignment_Stmt):
                target = str(statement.children[0]).strip().lower()
                if target in wanted:
                    assigned.add(target)
                continue
            if isinstance(statement, _LEAVES) or walk(statement, _LEAVES):
                break
    return {name: zero for name, zero in wanted.items() if name not in assigned}


_EQUIVALENCED_DTYPES = {"float64": 8, "int32": 4, "int64": 8, "complex128": 16}


def _equivalenced_locals(
    subprogram: dict[str, Any], node: Any, prefix: str
) -> tuple[list[str], dict[str, str]]:
    """``(buffer lines, {local: its view})`` for the subprogram's local arrays
    an EQUIVALENCE associates (QUADPACK's d1mach: ``REAL(8) DMACH(5)`` with
    the INTEGER pairs ``SMALL(2)``, ``LARGE(2)``, ..., one statement per
    pair, the IEEE test reading DMACH(1)'s bit pattern through SMALL).

    The sets that share a name are one storage sequence: one byte buffer of
    the module, ``<sub>__eqv<k>``, and each member a view of its own type at
    its byte offset, so a store through one name is read through the others
    as in Fortran. A storage sequence with a SAVEd member is static (gfortran
    keeps the whole sequence), so the buffer is module state for every
    member. Only explicit-shape arrays of literal extents and literal
    subscripts, of the kinds listed, are laid out; a sequence with anything
    else is left as it was (each name its own storage)."""
    from recast.fortran.state import _equivalence_sets

    sets = _equivalence_sets(_specification(node))
    if not sets:
        return [], {}
    locals_ = {str(x["name"]).lower(): x for x in subprogram.get("locals") or ()}

    def layout(name: str) -> tuple[int, list[int], list[int]] | None:
        local = locals_.get(name)
        if local is None or local.get("allocatable") or local.get("pointer"):
            return None
        size = _EQUIVALENCED_DTYPES.get(str(local.get("dtype")))
        dims = local.get("dims") or []
        if size is None or not dims:
            return None
        try:
            lower = [int(str(d.get("lb") or "1")) for d in dims]
            shape = [int(str(d["ub"])) - lb + 1 for d, lb in zip(dims, lower, strict=True)]
        except (TypeError, ValueError):
            return None
        return size, lower, shape

    def element(name: str, subscripts: list[str]) -> int | None:
        found = layout(name)
        if found is None:
            return None
        size, lower, shape = found
        if not subscripts:
            return 0
        if len(subscripts) != len(shape):
            return None
        offset, stride = 0, 1
        for text, lb, extent in zip(subscripts, lower, shape, strict=True):
            try:
                offset += (int(text) - lb) * stride
            except ValueError:
                return None
            stride *= extent
        return offset * size

    # union of the sets over shared names, each member's base byte offset
    pending = [list(s) for s in sets]
    sequences: list[dict[str, int]] = []
    while pending:
        group = [pending.pop(0)]
        base: dict[str, int] = {group[0][0][0]: 0}
        absorbed = True
        while absorbed:
            for members in group:
                anchor = next(((n, s) for n, s in members if n in base), None)
                if anchor is None:
                    continue
                offsets = [element(n, s) for n, s in members]
                if any(o is None for o in offsets):
                    return [], {}  # a member it cannot lay out: left as it was
                point = base[anchor[0]] + offsets[members.index(anchor)]  # type: ignore[operator]
                for (n, _), o in zip(members, offsets, strict=True):
                    if base.setdefault(n, point - o) != point - o:  # type: ignore[operator]
                        return [], {}  # an inconsistent association: left as it was
            touching = [m for m in pending if any(n in base for n, _ in m)]
            absorbed = bool(touching)
            for members in touching:
                pending.remove(members)
                group.append(members)
        sequences.append(base)
    lines: list[str] = []
    views: dict[str, str] = {}
    for k, base in enumerate(sequences, start=1):
        low = min(base.values())
        ends = []
        for n, b in base.items():
            size, _, shape = layout(n)  # type: ignore[misc]
            count = 1
            for e in shape:
                count *= e
            ends.append(b - low + size * count)
        buffer = f"{prefix}__eqv{k}"
        lines.append(
            f"{buffer} = np.zeros(({max(ends)},), dtype=np.uint8)"
            "  # an EQUIVALENCE storage sequence: each name a view"
        )
        for n, b in sorted(base.items()):
            size, _, shape = layout(n)  # type: ignore[misc]
            count = 1
            for e in shape:
                count *= e
            dtype = {
                "float64": "np.float64",
                "int32": "np.int32",
                "int64": "np.int64",
                "complex128": "np.complex128",
            }[str(locals_[n]["dtype"])]
            start = b - low
            views[n] = (
                f"{buffer}[{start}:{start + size * count}].view({dtype})"
                f".reshape({tuple(shape)!r}, order='F')"
            )
    return lines, views


def _is_elemental(subprogram: dict[str, Any]) -> bool:
    return any("ELEMENTAL" in str(p).upper() for p in (subprogram.get("prefixes") or []))
