"""Fortran expressions, written as NumPy.

The layer where the four earlier slices meet: ``semantics`` says what an
expression is, ``vocabulary`` says how this backend spells it, ``runtime``
supplies the shims for the places the plain spelling is wrong, and
``rules.indexing`` says what happens to a subscript. Nothing here re-derives
any of that.

Most of it is unremarkable -- an operator becomes an operator, a call becomes
a call. What is worth reading is where it is not, and every one of those is a
place where the obvious translation runs and returns the wrong number:

* ``/`` between two integers truncates in Fortran and floors in Python.
* ``x**3`` is expanded to repeated multiplication or left as a ``pow`` call
  depending on which compiler produced the reference binary, and the two do
  not round identically.
* An intrinsic over constant arguments was evaluated while the reference was
  being compiled, at a precision no run-time library reproduces.
* ``min`` and ``max`` fold left, and their NaN behaviour is asymmetric.
* An intrinsic applied to an array is a different call from the same intrinsic
  applied to a scalar, because NumPy's array path differs from libm by an ULP.

Anything without a rule raises ``NoRule`` rather than being approximated. The
Transform turns that into a deferred site, which is a normal result: a partial
Candidate with an honest list of what it could not do is what the agent layer
consumes next.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

from recast.fortran._parse import f03, walk
from recast.fortran.frontend import INTRINSIC_MODULES
from recast.fortran.interface import CONFLICTING_BOUNDS, emit_name, names_in
from recast.fortran.intrinsics import STANDARD_FUNCTIONS
from recast.fortran.rwset import captured, kept_from_entry
from recast.fortran.semantics import (
    F77_SPECIFIC_TO_GENERIC,
    Designator,
    Semantics,
    Unanalyzable,
)
from recast.transform.numpy.names import USE_STATEMENT, Names
from recast.transform.numpy.vocabulary import (
    ARITH_OPS,
    ARRAY_TRANSFORM,
    ELEMENTAL_ARRAY,
    ELEMENTAL_SCALAR,
    LOGICAL_OPS,
    REDUCTIONS,
    RELATIONAL_OPS,
    WHITELIST_INT,
    pysafe,
)
from recast.transform.profiles import Profile
from recast.transform.rules import NoRule, indexing
from recast.transform.rules.indexing import Kind

DERIVED_TYPE = re.compile(r"UNKNOWN\((?:TYPE|CLASS)\((\w+)\)\)", re.IGNORECASE)
"""A dummy or module variable of derived type, as the frontend spells its dtype."""

EXTENT = re.compile(r"(?:SIZE|UBOUND)\(\s*(\w+)\s*(?:,\s*((?:dim\s*=\s*)?\d+)\s*)?\)", re.I)
"""``size(a)``, ``size(a, 2)``, ``ubound(a, dim=2)`` inside a declared bound."""

DIM_KEYWORD = re.compile(r"dim\s*=\s*", re.I)

RUN_ORIGIN = "@run:"
"""Prefix of an axis origin that is already Python, read at run time: a
component's lower bound from its object (``_component_dims``). No Fortran
bound text starts with it."""

COMPONENT_BOUND = re.compile(
    r"([A-Za-z_]\w*)\s*(?:\(\s*(\d+)\s*\))?((?:\s*%\s*[A-Za-z_]\w*)+)",
)
"""A component chain inside a declared bound: ``bounds%begp``,
``idwbuff(1)%beg`` (an element of an array of derived type), ``eqn_idx%stress%end``."""

BOUND_INTRINSICS = frozenset(
    {"abs", "ceiling", "dim", "floor", "iabs", "int", "mod", "modulo", "nint", "sign"}
)
"""The integer-valued elemental intrinsics a declared bound may call besides
MAX and MIN (``dimension(nint(kOBL_depth))``): spelled through the scalar
table, as the body spells them."""

ELEMENT_BOUND = re.compile(r"([A-Za-z_]\w*)\s*\(\s*(\d+)\s*\)")
"""An element of a rank-1 array by a literal subscript inside a bound:
dft-d3's ``allocate(drij(-rep_v(3):rep_v(3), ...))``."""

BOUND_TOKENS = re.compile(
    rf"{EXTENT.pattern}|{COMPONENT_BOUND.pattern}|{ELEMENT_BOUND.pattern}|[A-Za-z_]\w*|\d+"
    r"|[()+\-*/, ]",
    re.I,
)
"""What a declared bound is allowed to be made of. Bound texts are simple by
construction; anything richer refuses the statement that needed the bound.

``SIZE``/``UBOUND`` leads the alternation because an inquiry is one token
here, comma and all: ``2*size(c,2)`` is arithmetic *over* an extent, and a
tokenizer that took ``size`` for a plain name would stop at the comma it is
not allowed to contain."""

__all__ = ["REFUSED", "Expressions", "Remote", "function_outputs"]

REFUSED = (NoRule, Unanalyzable)
"""The two ways a rule declines: no rule for the construct, or the semantics
layer could not answer a question the rule needed answered."""

CONSTANT_FOLDED = frozenset(
    {
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atanh",
        "cos",
        "cosh",
        "exp",
        "gamma",
        "log",
        "log10",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
    }
)
"""Intrinsics a compiler evaluates while compiling, given constant arguments.

Correctly rounded there, and therefore matching neither libgfortran nor glibc
at run time -- ``gamma(1.8)`` differs from both. Only consulted under a profile
that says the reference compiler does this.
"""

COMPLEX_LIBM = frozenset({"sin", "cos", "exp", "log", "sqrt"})
"""Intrinsics of a complex argument that gfortran computes by libm's complex
routine (``csin``, ``ccos``, ``cexp``, ``clog``, ``csqrt``), as NumPy's complex
ufuncs do: spelled ``np.<name>`` whatever the rank. The real scalar spelling
(``math.sin``) silently drops the imaginary part."""

KIND_CONVERSIONS = frozenset(
    {
        "aint",
        "anint",
        "ceiling",
        "cmplx",
        "dble",
        "float",
        "floor",
        "int",
        "nint",
        "real",
    }
)
"""Conversions that take an optional KIND, in any of its spellings.

``cmplx`` is the one whose second positional argument is a value -- the
imaginary part -- so its kind is third. Every other member's kind is second,
and a ``kind=`` keyword drops the tail whichever member it is.
"""

BINARY128_INTRINSICS = frozenset(
    {
        "acos",
        "asin",
        "atan",
        "atan2",
        "cos",
        "cosh",
        "erf",
        "erfc",
        "exp",
        "gamma",
        "log",
        "log10",
        "log_gamma",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
    }
)
"""Intrinsics of a real(16) argument: computed by the gfortran runtime's own
routines (libquadmath), through the runtime's shim (``_fq_fn``), never at
double precision."""

BINARY128_PRESERVING = frozenset({"abs", "max", "min", "sign", "mod"})
"""Intrinsics whose result has their operands' kind: real(16) in, real(16) out."""

BINARY32_INTRINSICS = BINARY128_INTRINSICS - {"sqrt"}
"""Intrinsics of real(4) arguments that gfortran computes by a libm call
(``expf``, ``logf``, ... and, in a loop it vectorizes, glibc's libmvec):
through the runtime's gfortran-compiled shim (``_f4_fn``), never NumPy's
float32 ufuncs, which carry their own SIMD code (measured: ``np.exp`` differs
from ``expf`` on 766 of 2000 operands, ``np.sin`` on 333, ``np.tanh`` 677)."""

BINARY32_PRESERVING = frozenset(
    {"abs", "max", "min", "sign", "mod", "modulo", "sqrt", "aint", "anint", "dim"}
)
"""Intrinsics whose real(4) result is exact or correctly rounded from real(4)
operands (SQRT is IEEE's), so a binary64 evaluation rounded once to binary32
is the Fortran's value (53 >= 2*24 + 2: double rounding is innocuous)."""

REAL_KINDS = frozenset({"float32", "float64", "float128"})

MAPPED_OVER_ARRAYS = frozenset(
    {"acos", "asin", "atan", "atan2", "cosh", "dim", "gamma", "mod", "sinh", "tan"}
)
"""Elemental intrinsics whose only spelling is a scalar one that an array
breaks -- a ``math`` function, or a runtime helper that calls ``int`` or
``max`` on its operands -- so over arrays they are mapped per element. The
others without an array spelling either take arrays as they are (``np.imag``,
``_f_modulo``), convert elementwise in the runtime (``_f_int``, ``_f_nint``),
or are character and inquiry functions a substring or a whole array reaches
with scalar meaning."""


INTEGER_CONVERSIONS = frozenset({"int", "nint", "floor", "ceiling"})
"""Conversions whose KIND decides the result's *range*, not its precision,
so dropping it changes the number (``_integer_conversion``)."""

_INTEGER_KIND_DTYPES = {4: "int32", 8: "int64"}
"""The INTEGER kinds a dtype here spells. gfortran has 1, 2 and 16 as well,
and none of them is an ``int32``."""


def _selected_int_kind(digits: int) -> int:
    """gfortran's ``selected_int_kind(r)``: the smallest kind holding every
    integer of ``r`` decimal digits, -1 where none does. Not "4 unless it
    needs 8": ``selected_int_kind(4)`` is the 2-byte kind, whose HUGE is
    32767."""
    for kind, most in ((1, 2), (2, 4), (4, 9), (8, 18), (16, 38)):
        if digits <= most:
            return kind
    return -1


INQUIRY_DTYPES = frozenset(
    {"int32", "int64", "float32", "float64", "complex64", "complex128", "bool", "str"}
)
"""The dtypes a kind inquiry is answered for: every kind the frontend
resolves a declaration to."""


_NUMERIC = frozenset({"int32", "int64", "float32", "float64"})


_REAL = frozenset({"float32", "float64"})


KIND_INQUIRIES: dict[str, frozenset[str]] = {
    "kind": INQUIRY_DTYPES,
    "huge": _NUMERIC,
    "tiny": _REAL,
    "epsilon": _REAL,
    "precision": _REAL | {"complex64", "complex128"},
    "range": _NUMERIC | {"complex64", "complex128"},
    "digits": _NUMERIC,
    "maxexponent": _REAL,
    "minexponent": _REAL,
    "bit_size": frozenset({"int32", "int64"}),
}
"""Inquiries about a kind rather than a value, and the dtypes each is defined
for (F2018 16.9: HUGE takes an integer or a real, TINY and EPSILON a real,
PRECISION a real or a complex, RANGE any of the three, DIGITS an integer or
a real, MAXEXPONENT and MINEXPONENT a real, BIT_SIZE an integer). Answered from the
declaration (``Expressions._kind_inquiry``)."""


NON_NEGATIVE_INQUIRIES = frozenset({"count", "index", "len", "len_trim", "scan", "size", "verify"})
"""Intrinsics whose answer is never below zero: a section's stop edge that is
one of them cannot count from the end of the axis."""


KIND_BYTES = {"int32": 4, "int64": 8, "float32": 4, "float64": 8}
"""A resolved kind's dtype -> the kind number gfortran gives it: its width in
bytes, whichever type the kind parameter was written for."""

MAX_EXPANDED_POWER = 16
"""Beyond this, expanding ``x**n`` to multiplications stops being worth reading
and starts being a place for a transcription error. Refused instead."""

SPEC_INTRINSIC_CALL = re.compile(
    r"\b(count|sum|product|maxval|minval|any|all|len_trim|index|scan|verify)\s*\(", re.IGNORECASE
)
"""Intrinsics a declared bound may call over the dummies that the token path
does not spell (a specification expression; F2008 7.1.11)."""

FOLDED_REAL_EXPONENTS = frozenset({-1, 1, 2})
"""Whole-number *real* exponents the reference compiler folds into
multiplication rather than a ``pow`` call: -1, 1 and 2. GCC folds ``pow(x,
2.0)`` to ``x*x``, ``pow(x, -1.0)`` to ``1/x`` and ``pow(x, 1.0)`` to ``x``
unconditionally (the exponents ``n`` with ``-1 <= n <= 2``, because that is
what the call must return; COSP2's dsd: ``(D*1E-6)**(-1._wp)``), and expands
the others only under ``-funsafe-math-optimizations``."""


_LEADING_NAME = re.compile(r"^[\s(+-]*([A-Za-z_]\w*)")
"""The first identifier of a rendered argument: the name a subscript or a
sign is applied to, which is what a declaration can be looked up for."""


def _without_kind(name: str, arguments: list[str]) -> list[str]:
    """A conversion's arguments, with the KIND dropped.

    Three cases, and the third is why this is not one membership test: a
    ``kind=`` keyword names itself whichever position it is in; ``cmplx``'s
    second positional argument is the imaginary part and stays, its third is
    the kind; every other conversion's second is the kind. Python's
    ``complex`` takes two arguments, so a kind passed through is a TypeError
    at the first call rather than anything visible here.
    """
    if name not in KIND_CONVERSIONS:
        return arguments
    if len(arguments) == 2:
        if any("kind=" in a.lower() for a in arguments[1:]):
            return arguments[:1]
        return arguments if name == "cmplx" else arguments[:1]
    if name == "cmplx" and len(arguments) == 3:
        return arguments[:2]
    return arguments


REDUCTION_DUMMIES: dict[str, tuple[str, ...]] = {
    "all": ("mask", "dim"),
    "any": ("mask", "dim"),
    "count": ("mask", "dim", "kind"),
    "maxval": ("array", "dim", "mask"),
    "minval": ("array", "dim", "mask"),
    "product": ("array", "dim", "mask"),
    "size": ("array", "dim", "kind"),
    "sum": ("array", "dim", "mask"),
    "ubound": ("array", "dim", "kind"),
}
"""The dummy names of each reduction, in positional order, as the standard
spells them -- what a keyword actual names. ``dot_product`` and ``matmul``
take no keyword anyone writes and are left as they come."""


_KEYWORD = re.compile(r"^([a-z_]\w*)=(?!=)")
"""A rendered ``keyword=value`` actual argument: the frontend spells the
keyword lower-case, and no rendered expression begins ``name=``."""


def _split_keywords(
    arguments: list[str], dummies: tuple[str, ...]
) -> tuple[list[str], dict[str, str]]:
    """Rendered actuals as ``(positional, {dummy: value})``.

    Only the dummies named are read as keywords; any other ``x=`` prefix is
    refused rather than passed through as Python it would not be.
    """
    positional: list[str] = []
    keyword: dict[str, str] = {}
    for argument in arguments:
        found = _KEYWORD.match(argument)
        if found is None:
            positional.append(argument)
        elif found.group(1) in dummies:
            keyword[found.group(1)] = argument[found.end() :]
        else:
            raise NoRule(f"keyword argument {found.group(1)}= this intrinsic does not take")
    return positional, keyword


class UnknownReference(NoRule):
    """``name(...)`` that is no procedure here and no intrinsic.

    Raised so the caller can fall back to reading it as a subscript, which
    is what such a reference nearly always is -- a variable this file
    use-imports from a module whose dimensions it never saw.
    """

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown function or array reference {name!r}")


@dataclass(frozen=True)
class Remote:
    """A procedure that lives in a sibling translated module."""

    alias: str
    """The emitted import alias, e.g. ``_mgu``."""

    name: str
    """What it is called there, which a use-rename may make different."""


def function_outputs(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The OUT/INOUT dummies a function hands back beside its result.

    A Fortran function may change its arguments -- SLSQP's ``linmin`` drives
    a reverse-communication line search through ``mode`` and eighteen
    INOUT scalars -- and a translation that returned the result alone kept
    the search state at zero on every call, bit-exact in ``x`` and wrong in
    everything the next call would read. A function with a mandatory
    OUT/INOUT dummy therefore returns ``(result, *outputs)`` the way a
    subroutine returns its outputs (``Statements.returned_value``), and a
    reference to it is only translatable as the whole of an assignment,
    where the statement layer unpacks that tuple (``Statements._call``).
    Every OUT/INOUT dummy is in the tuple, optional ones included, so the
    unpacking is the subroutine's.

    A function with an optional intent(out) dummy returns the tuple too:
    CCPP's ``ccp_is_instantiated(this, errcode, errmsg)`` sets both under
    ``present()``, its signature takes their ``want_<name>`` sentinels, and
    a translation that returned the result alone handed the caller neither
    (``1 value(s) returned, 3 expected`` in situ). A reference that supplies
    none of them takes the result alone (``supplies_outputs``) and stays an
    expression. Empty for a function whose only OUT/INOUT dummies are
    optional INOUT: those are dropped from the call, as they always were.
    """
    outputs = [a for a in record.get("args") or () if a.get("intent") in ("OUT", "INOUT")]
    if record.get("kind") != "function" or not any(
        not a.get("optional") or a.get("intent") == "OUT" for a in outputs
    ):
        return []
    return outputs


def supplies_outputs(record: dict[str, Any], supplied: set[str]) -> bool:
    """Whether a reference that supplies the dummies ``supplied`` (lower-case
    names) has an OUT/INOUT one to carry back: a mandatory one always, an
    optional one when its actual is there. ``False`` means the reference is
    the function's result alone -- the first slot of its tuple."""
    return any(
        not a.get("optional") or a["name"].lower() in supplied for a in function_outputs(record)
    )


def supplied_dummies(record: dict[str, Any], items: list[Any], skip: int | None = None) -> set[str]:
    """The dummies of ``record`` a reference's actuals ``items`` bind (by
    keyword, or in order around the passed-object position ``skip``)."""
    names = [str(a["name"]).lower() for a in record.get("args") or ()]
    open_slots = [at for at in range(len(names)) if at != skip]
    supplied: set[str] = set()
    position = 0
    for item in items:
        if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            supplied.add(str(item.children[0]).lower())
        elif position < len(open_slots):
            supplied.add(names[open_slots[position]])
            position += 1
    return supplied


BIT_WIDTH_INTRINSICS = frozenset({"iand", "ior", "ieor", "ishft"})
# Inquiries about the numeric model of their argument's kind, not its value.
MODEL_INQUIRIES = frozenset(
    {
        "epsilon",
        "tiny",
        "huge",
        "digits",
        "maxexponent",
        "minexponent",
        "precision",
        "range",
        "radix",
    }
)
"""Bit intrinsics whose result lives in the operand's KIND: emitted with the
declared width (``bits=``) where a declaration gives one."""

REAL_ARGUMENT_INTRINSICS = frozenset(
    {
        "nint",
        "_f_nint",
        "rint",
        "int",
        "_f_int",
        "floor",
        "_f_floor",
        "ceiling",
        "_f_ceiling",
        "ceil",
        "idint",
        "idnint",
        "ifix",
        "trunc",
    }
)
"""Integer-result intrinsics whose argument is a REAL expression: a quotient
inside one is real division however integer the result."""


HOISTED_REAL = re.compile(r"^F_\d")
"""A real literal the renderer hoisted to a name (``3600.0_r8`` ->
``F_3600P0``), as real as the literal it stands for."""


class _IntegerDivision(ast.NodeTransformer):
    """``a / b`` in an integer expression is Fortran integer division.

    Only where both operands are integer-valued: a float literal on either
    side, a name the caller knows is real (``real_names``), or a position
    inside the argument of a real-taking intrinsic (``nint(secs / 3600.0)``)
    is real division, and stays Python's ``/`` (#59).
    """

    def __init__(self, real_names: frozenset[str] = frozenset()) -> None:
        self.real_names = real_names
        self.real_depth = 0

    def _real(self, node: ast.AST) -> bool:
        for inner in ast.walk(node):
            if isinstance(inner, ast.Constant) and isinstance(inner.value, float):
                return True
            if isinstance(inner, ast.Name) and (
                inner.id.lower() in self.real_names or HOISTED_REAL.match(inner.id)
            ):
                return True
        return False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if str(name).lower() in REAL_ARGUMENT_INTRINSICS:
            self.real_depth += 1
            self.generic_visit(node)
            self.real_depth -= 1
            return node
        self.generic_visit(node)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.op, ast.Div)
            and self.real_depth == 0
            and not self._real(node.left)
            and not self._real(node.right)
        ):
            return ast.Call(
                func=ast.Name(id="_f_int_div", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        return node


def _integer_divisions(text: str, real_names: frozenset[str] = frozenset()) -> str:
    """A rendered integer expression with each integer ``/`` made the integer
    division it is.

    A declared extent is an integer expression, so ``(n+1)*(n+2)/2`` -- the
    packed triangle SLSQP hands ``slsqpb`` as ``l`` -- truncates in Fortran.
    Rendered with Python's ``/`` it was a float, and the slice it sized the
    workspace view with refused it ("slice indices must be integers").
    ``_f_int_div`` is what the statement layer already spells the operator
    as, so a bound rounds the way the body does. An integer *parameter's*
    initializer is not an integer expression throughout -- only its result
    is -- so a quotient with a real operand, or under ``nint``, is left the
    real division it is; ``real_names`` are the parameters the caller knows
    to be real.
    """
    if "/" not in text:
        return text
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return text
    return ast.unparse(_IntegerDivision(real_names).visit(tree).body)


@dataclass
class Expressions:
    """Render Fortran expressions for one subprogram."""

    semantics: Semantics
    names: Names
    profile: Profile

    externals: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Procedures with an audited shim in the externals module."""

    remotes: dict[str, Remote] = field(default_factory=dict)
    """Local name -> where it actually lives, for companion modules."""

    kind_map: dict[str, str] = field(default_factory=dict)
    """Kind parameter name (lower case) -> the real dtype it names, from the
    unit's interface record; what spells ``cmplx(x, kind = core_rknd)``."""

    type_bound: frozenset[str] = frozenset()
    """Component names that are type-bound procedures: ``obj%method(args)``
    is a call, where every other subscripted component is an array."""

    dispatch: dict[str, str] = field(default_factory=dict)
    """Type-bound calls on ``class(...)`` objects resolved to the declared
    type's implementation, ``obj%method -> module.procedure (...)``: the
    choice a static translation makes where the dynamic type could have
    picked an extension's, recorded so the gate's verdict can be read
    against it."""

    handles: set[str] = field(default_factory=set)
    """Emitted names whose value is an opaque handle, not a number.

    A framework that hands out registrations gives Fortran an integer index
    and gets tested with ``idx > 0`` for "is it registered". A translation
    that represents the registration as something else -- a dictionary key,
    say -- has to answer that test as the presence question it is. Which
    names those are is a fact about the framework, so a domain package's
    call transform says so (``CallSite.holds_handle``) and a function it
    names in ``handle_producers`` says so for what it returns.
    """

    handle_producers: frozenset[str] = frozenset()
    """Functions whose result is a handle, so assigning from one makes the
    target one too."""

    function_transforms: dict[str, Any] = field(default_factory=dict)
    assumed_scalar: set[str] = field(default_factory=set)
    """Names whose rank the semantics could not settle and that a logical
    operator therefore spelled as scalars; cleared per block by the renderer
    and written into the block report."""
    """Function name -> a domain package's answer for it, given the rendered
    arguments.

    The reference-side twin of ``Statements.call_transforms``. A fixed-string
    stub cannot answer ``dycore_is('LR')`` or ``rad_cnst_get_spec_idx(m, s)``:
    the answer depends on what was passed. Consulted before the stub table,
    and before this file's own procedures, as the pipeline consults its own.
    """

    stubs: dict[str, str] = field(default_factory=dict)
    """Framework function -> the text that stands in for it.

    A call into a framework the translation does not carry -- a model's history
    buffer answering whether a field is active, its unit manager handing out a
    file unit -- has an answer that is a property of the framework, not of the
    language. So it is supplied, like ``intent_overrides`` and ``externals``,
    and the domain package that knows the framework ships the table. Without one the
    call is refused and becomes a deferred site, which is the honest outcome:
    the engine genuinely does not know what ``hist_fld_active`` returns.

    Consulted only for references fparser read as structure constructors,
    which is where the pipeline consults its copy. A plainly-parsed reference
    to a stubbed name refuses even when the table has an answer -- the wider
    placement this module briefly had turned a refusal the pipeline hands to
    a human into a fabricated constant.
    """

    intrinsics: dict[str, dict[str, str]] = field(default_factory=dict)
    """Spellings that replace this backend's own, as ``{"scalar": {...},
    "array": {...}}`` keyed by intrinsic name -- and ``"**"`` for the power
    operator, which is not an intrinsic but is lowered the same way.

    A reference binary linked against a maths library that is not the system
    one -- Intel's libimf under ``ifx``, whose ``exp`` and ``pow`` are an ULP
    from glibc's on some arguments -- computes different numbers, and a
    translation held to it has to call the same library. Which library, and
    what to call it, is a fact about the build rather than about Fortran, so
    it arrives as configuration like the stub tables do; the package that
    knows the build ships the binding.
    """

    statement_functions: frozenset[str] = frozenset()
    hoisted: dict[int, str] = field(default_factory=dict)
    """``id(function reference)`` -> the temporary the statement layer
    evaluated it into (``Statements._hoist_function_outputs``)."""
    allocated_bounds: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    """Array -> the bounds its ``allocate`` gave it, when they are not the
    declared ones. Owned by the statement layer, which is where allocation is
    seen; read here so a subscript shifts by the bound in force."""

    allocate_conflicts: dict[str, str] = field(default_factory=dict)
    """Array -> why its module-wide ALLOCATE record is conflicting: the two
    sites whose lower bounds disagree, or the one whose bound reads a name
    only the allocating subprogram can see. Spelled into the refusal."""

    run_bounded_pointers: dict[str, tuple[str, int]] = field(default_factory=dict)
    """Module pointer -> (``module.name``, rank) where its module associates it
    with components allocated over different lower bounds: subscripted over
    the run's bounds (``_f_state_lb``)."""

    pointer_conflicts: dict[str, str] = field(default_factory=dict)
    """Local pointer -> why the targets it is associated with leave its lower
    bounds unsettled (``Statements._pointer_target_bounds``): a reference to
    it refuses rather than subscripting from one."""

    lane: tuple[str, str, str] | None = None
    """``(index, low, high)`` of the enclosing DO loop the compiler reported
    vectorized (``Statements.vectorized_lines``), else ``None``."""

    lane_variant: frozenset[str] = frozenset()
    """The names that change inside the vectorized loop of ``lane``: its index
    and whatever its body assigns or passes to a CALL. An intrinsic whose
    operands name none of them is loop-invariant, and GCC's invariant motion
    computes it once, before the loop, by libm's scalar routine."""

    vector_statement: bool | None = None
    """Whether the statement being rendered is one the compiler reported
    vectorized; ``None`` where no report was given (an array intrinsic then
    takes the vectorized loop, a scalar one libm's routine)."""

    sincos_operands: frozenset[int] = frozenset()
    """``id`` of the operand nodes of the scalar SIN and COS references that
    GCC's sincos pass makes one ``sincosf`` call (``sincos_pairs``); set per
    subprogram where a vectorization report says the build optimized."""

    elemental: bool = False
    """Whether the enclosing subprogram is ELEMENTAL.

    Its body is written at scalar rank but runs over array actuals, so the
    intrinsics inside it have to take the array spelling anyway.
    """

    vector_boolean: bool = False
    """Whether a boolean here is a mask rather than a scalar, which decides
    between ``and`` and ``&``. Set by the statement layer around a WHERE."""

    # -- entry point ----------------------------------------------------------

    def render(self, node: Any) -> str:
        """One expression, as Python source text."""
        if id(node) in self.hoisted:
            # A function reference the statement layer already evaluated
            # into a temporary, OUT/INOUT dummies carried back beside it.
            return self.hoisted[id(node)]
        if isinstance(node, f03.Name):
            symbol = self.names.symbol(str(node))
            if self._binary128_constant(node):
                # a module constant of kind 16 (a constants file's ``_FQuad``)
                # as the binary128 value the arithmetic around it takes
                return f"_fq({symbol})"
            return symbol
        if (
            isinstance(node, f03.Real_Literal_Constant)
            and self.semantics.declared_dtype(node) == "float128"
        ):
            # ``0.1_ark``: read in binary128, not through a double
            return f"_fq_lit({str(node.items[0])!r})"
        if isinstance(node, f03.Real_Literal_Constant):
            spelled = self.names.literal(node)
            if spelled.startswith("F_") and self.semantics.declared_dtype(node) == "float32":
                # ``0.2904_sp``: a literal of a kind the tree resolves to
                # real(4) shares its hoisted name (and its double) with the
                # same digits of any other kind; its value is the binary32
                # the compiler reads (a default-kind one is hoisted as one)
                return f"np.float32({spelled})"
            return spelled
        if isinstance(node, f03.Int_Literal_Constant):
            return self.names.literal(node)
        if isinstance(node, f03.Char_Literal_Constant):
            # the text between the delimiters with Fortran's doubled
            # delimiter undone, as a module initialiser's is
            # (``modules._character_literal``): Duo's label ``'A'''`` is A'
            text = str(node)
            quote = text[-1]
            return repr(text[text.index(quote) + 1 : -1].replace(quote * 2, quote))
        if isinstance(node, f03.Logical_Literal_Constant):
            return "True" if ".TRUE." in str(node).upper() else "False"
        if isinstance(node, (f03.Hex_Constant, f03.Octal_Constant, f03.Binary_Constant)):
            spelled = str(node).upper()
            base = {"Z": "0x", "O": "0o"}.get(spelled[0], "0b")
            return base + spelled.split("'")[1]
        if isinstance(node, f03.Ac_Implied_Do):
            return self._implied_do(node)
        if isinstance(node, f03.Subscript_Triplet):
            return self._triplet(node)
        if isinstance(node, f03.Complex_Literal_Constant):
            # Not through the literal table: a complex literal's two halves are
            # written where they are read, and the zero-literal rule hoists
            # reals, not pairs of them.
            return f"complex({_complex_half(node.children[0])}, {_complex_half(node.children[1])})"
        if isinstance(node, f03.Parenthesis):
            return f"({self.render(node.children[1])})"
        if isinstance(node, f03.Data_Ref):
            return self._data_ref(node)
        if isinstance(node, f03.Proc_Component_Ref):
            # ``obj%comp`` as the actual of a reference fparser read as a
            # structure constructor (``f(x%names, 'urban')`` as a subscript):
            # spelled ``Proc_Component_Ref(obj, '%', comp)``, three children
            # with the ``%`` in the middle, which the binary-operator path
            # below refused as ``operator '%'``. It is the component
            # reference it reads as -- ``obj.comp`` -- and nothing else.
            root, _, component = node.children
            return f"{self.render(root)}.{pysafe(str(component).lower())}"
        if isinstance(node, f03.Array_Constructor):
            items = node.children[1]
            values = items.children if hasattr(items, "children") else [items]
            # An implied-do is already the whole sequence, not one element of
            # it: nesting its comprehension inside the brackets gives shape
            # ``(1, n)`` where Fortran says ``(n,)``, and every later index
            # into it is off by a dimension. Alone it *is* the constructor;
            # beside other elements it is spliced.
            if len(values) == 1 and isinstance(values[0], f03.Ac_Implied_Do):
                return f"np.array({self.render(values[0])})"
            rendered = [
                f"*{self.render(v)}"
                if isinstance(v, f03.Ac_Implied_Do)
                # an array element is its elements, in array element order:
                # ``(/ 0._wp, optical_thickness(i,1:nLevels) /)`` (COSP2's
                # modis_subcolumn) is nLevels + 1 values, not two
                else f"*np.ravel({self.render(v)}, order='F')"
                if self._is_ranked(v)
                else self.render(v)
                for v in values
            ]
            # a real(4) constructor is a binary32 array, whatever widths its
            # literals render at (``0._wp`` is the Python float 0.0)
            single = ", dtype=np.float32" if self.float_kind(node) == "float32" else ""
            return f"np.array([{', '.join(rendered)}]{single})"
        if isinstance(node, (f03.Intrinsic_Function_Reference, f03.Part_Ref)):
            return self.reference(node)
        if isinstance(node, Designator):
            return node.text
        if isinstance(node, f03.Function_Reference) and isinstance(
            node.children[0], f03.Procedure_Designator
        ):
            # ``obj%f(...)`` where the argument list could not be a
            # subscript (empty, a character literal): fparser already knows
            # it is a call. With a subscript-shaped list it is a Data_Ref
            # whose last part is a Part_Ref, and ``_data_ref`` decides.
            designator = node.children[0]
            return self.bound_function(
                designator.children[0],
                str(designator.children[2]).lower(),
                _items(node.children[1]),
            )
        if isinstance(node, f03.And_Operand):
            return self._not(node)
        if isinstance(node, f03.Structure_Constructor):
            return self._structure_constructor(node)
        children = getattr(node, "children", None)
        if children and len(children) == 2 and isinstance(children[0], str):
            if children[0] in ("+", "-"):
                return f"({children[0]}{self.render(children[1])})"
        if children and len(children) == 3 and isinstance(children[1], str):
            return self.binary(children[0], children[1], children[2])
        raise NoRule(f"no expression rule for {type(node).__name__}: {node}")

    # -- operators ------------------------------------------------------------

    @property
    def scalar_table(self) -> dict[str, str]:
        """Intrinsic -> spelling on a scalar argument."""
        return {**ELEMENTAL_SCALAR, **self.intrinsics.get("scalar", {})}

    @property
    def array_table(self) -> dict[str, str]:
        """Intrinsic -> spelling on an array argument."""
        return {**ELEMENTAL_ARRAY, **self.intrinsics.get("array", {})}

    def binary(self, left: Any, operator: str, right: Any) -> str:
        """A binary operation, with the three that are not what they look like."""
        spelling = operator.upper()
        rendered_left, rendered_right = self.render(left), self.render(right)

        if spelling == "/" and self.semantics.is_integer(left) and self.semantics.is_integer(right):
            # Fortran truncates toward zero; Python's `//` floors. They agree
            # only when the operands share a sign.
            return f"_f_int_div({rendered_left}, {rendered_right})"

        if spelling == "/" and (
            self.semantics.is_complex(left) or self.semantics.is_complex(right)
        ):
            # gfortran expands complex division its own way (Smith's range
            # reduction, -fcx-fortran-rules); NumPy's differs in the last bits
            if self._complex_pair_kind(left, right) == "complex64":
                return f"_f_c4div({rendered_left}, {rendered_right})"
            return f"_f_cdiv({rendered_left}, {rendered_right})"

        if spelling == "*" and self._complex_pair_kind(left, right) == "complex64":
            # a complex(4) product is GCC's expansion in binary32, each part
            # rounded; NumPy's complex64 loops may fuse it (FMA)
            return f"_f_c4mul({rendered_left}, {rendered_right})"

        if spelling == "**" and self.complex_kind(left) == "complex64":
            exponent = self.semantics.integer_literal(right)
            if exponent == 1:
                return rendered_left
            if exponent == 2:
                # gfortran expands a constant integer power: ``z**2`` is ``z*z``
                return f"_f_c4mul({rendered_left}, {rendered_left})"
            raise NoRule("a complex(4) power other than by 1 or 2: no binary32 expansion here")

        if spelling == "**":
            power = self._power(rendered_left, rendered_right, left, right)
            if power is not None:
                return power

        if spelling == "//":
            return f"({rendered_left} + {rendered_right})"  # character concatenation

        if spelling in ("+", "-", "*", "/") and self._single_constant(left, right):
            # ``1./3.``: a constant expression of default-real literals is
            # folded by the compiler in single precision, then promoted.
            return (
                f"np.float64(np.float32({rendered_left}) {ARITH_OPS[spelling]} "
                f"np.float32({rendered_right}))"
            )

        if spelling in ARITH_OPS:
            single = self._binary32_operation(left, spelling, right, rendered_left, rendered_right)
            if single is not None:
                return single
            return f"({rendered_left} {ARITH_OPS[spelling]} {rendered_right})"

        if spelling in RELATIONAL_OPS:
            rendered_left, rendered_right = self._binary32_widened(
                left, right, rendered_left, rendered_right
            )
            return self._comparison(spelling, left, right, rendered_left, rendered_right)

        if spelling in LOGICAL_OPS:
            if spelling in (".AND.", ".OR.") and (
                self.vector_boolean or self._array_valued(left) or self._array_valued(right)
            ):
                return f"({rendered_left} {'&' if spelling == '.AND.' else '|'} {rendered_right})"
            return f"({rendered_left} {LOGICAL_OPS[spelling]} {rendered_right})"

        raise NoRule(f"operator {operator!r}")

    def _literal_leaves(self, node: Any) -> list[Any] | None:
        """The literals of an arithmetic expression made of literals only,
        or ``None`` when anything else (a name, a call) is in it."""
        if isinstance(node, f03.Parenthesis):
            return self._literal_leaves(node.children[1])
        if isinstance(node, (f03.Real_Literal_Constant, f03.Int_Literal_Constant)):
            return [node]
        children = getattr(node, "children", None)
        if children and len(children) == 2 and children[0] in ("+", "-"):
            return self._literal_leaves(children[1])
        if (
            children
            and len(children) == 3
            and isinstance(children[1], str)
            and children[1] in ("+", "-", "*", "/")
        ):
            left, right = self._literal_leaves(children[0]), self._literal_leaves(children[2])
            return None if left is None or right is None else left + right
        return None

    def _single_constant(self, left: Any, right: Any) -> bool:
        """Whether ``left op right`` is a constant expression the compiler
        folds in single precision: literals only, every real one of the
        default kind (no kind suffix, no ``d`` exponent) and hoisted as a
        single (``F32_``, which is where the build's default real kind is
        read). A whitelisted value (``1.``) is exact in either precision and
        decides nothing; a double literal among them makes the whole double."""
        leaves = [self._literal_leaves(left), self._literal_leaves(right)]
        if leaves[0] is None or leaves[1] is None:
            return False
        reals = [n for n in leaves[0] + leaves[1] if isinstance(n, f03.Real_Literal_Constant)]
        if not reals or any("_" in str(n) or "d" in str(n).lower() for n in reals):
            return False
        return any(str(self.names.literal(n)).startswith("F32_") for n in reals)

    def _implied_do(self, node: Any) -> str:
        """``(expr, i = lo, hi [, step])`` inside an array constructor: a
        comprehension, because the loop is the constructor's own."""
        values, control = node.children
        variable = pysafe(str(control.children[0]).lower())
        bounds = list(control.children[1])
        low, high = self.render(bounds[0]), self.render(bounds[1])
        step = self.render(bounds[2]) if len(bounds) > 2 else None
        items = values.children if hasattr(values, "children") else [values]
        body = ", ".join(self.render(item) for item in items)
        span = f"range({low}, {high} + 1, {step})" if step else f"range({low}, {high} + 1)"
        return f"[{body} for {variable} in {span}]"

    def _exact_literal_power(self, node: Any, exponent: int) -> str | None:
        """``2.0**32_rb``: a literal to an integer literal power is a constant
        expression gfortran folds, correctly rounded. Where the value is
        exact in the literal's kind (Mersenne Twister's 2**32) every
        evaluation gives it, and it is emitted as that value; else None."""
        from fractions import Fraction

        if not isinstance(node, (f03.Real_Literal_Constant, f03.Int_Literal_Constant)):
            return None
        dtype = self.semantics.declared_dtype(node)
        if isinstance(node, f03.Real_Literal_Constant) and dtype not in ("float32", "float64"):
            return None
        text = str(node).split("_")[0].lower().replace("d", "e")
        try:
            value = Fraction(text) ** exponent
        except (ValueError, ZeroDivisionError):
            return None
        width = {"float32": (24, 127), "float64": (53, 1023)}.get(str(dtype), (53, 1023))
        num, den = value.numerator, value.denominator
        if den & (den - 1) or num == 0:
            return None  # not a dyadic rational: rounding would decide it
        if abs(num).bit_length() > width[0] or den.bit_length() - 1 > width[1]:
            return None
        if float(abs(value)) >= 2.0 ** width[1]:
            return None
        kind = "float32" if dtype == "float32" else "float64"
        return f"np.{kind}({float(value)!r})"

    def _power(self, left: str, right: str, left_node: Any, right_node: Any) -> str | None:
        """``x**n``, which the reference compiler may have lowered two ways."""
        exponent = self.semantics.integer_literal(right_node)
        if self._integer_power(left_node, right_node) and (exponent is None or exponent < 0):
            # INTEGER ** INTEGER is integer arithmetic throughout: ``2**(-1)``
            # is 1/2 in integer division, zero (F2018 10.1.5.2.2). Python's
            # ``2 ** -1`` is 0.5, and so is gfortran's expansion ``1.0 /
            # (x*x)`` that ``expand_power`` writes for a REAL base
            # (FNP-D0012). A non-negative literal exponent is exact in
            # Python already and keeps its spelling; a negative one, or one
            # whose sign only the run knows, goes through the runtime.
            return f"_f_ipow({left}, {right if exponent is None else exponent})"
        if exponent is None:
            exponent = self._folded_real_exponent(right_node)
        if (
            exponent is None
            and not self.semantics.is_integer(right_node)
            and (self.binary128_valued(left_node) or self.binary128_valued(right_node))
        ):
            # a real exponent in binary128: libquadmath's ``powq``, as gfortran
            # calls it. An integer one is the multiplications below, in binary128
            # because the operands are (``_f_powi`` is libgcc's ``__powitf2``).
            return f"_fq_fn('pow', {left}, {right})"
        base_kind = self.float_kind(left_node)
        if base_kind == "float32":
            right_kind = self.float_kind(right_node)
            if exponent is None and right_kind == "float32":
                # real(4)**real(4): libm's ``powf`` (libmvec's lane in a loop it
                # vectorizes), as gfortran calls it: COSP2's gases, WAVEWATCH
                # III's w3spr3 ``eb(ik) * sig(ik)**(2.*wwnmeanptail)``
                return self._binary32_call("pow", f"{left}, {right}", [left_node, right_node])
            if right_kind == "float64":
                left = f"np.float64({left})"  # real(4)**real(8) is real(8)
            elif right_kind in ("float32", "int") or exponent is not None:
                # an integer power of a real(4): the multiplications, each
                # rounded to single (libgcc's ``__powisf2`` for a variable one)
                left = f"_f4({left})"
        if exponent is not None and exponent != 0:
            if not self.profile.int_pow_expand:
                return f"({left} ** {exponent})"
            if abs(exponent) > MAX_EXPANDED_POWER:
                folded = self._exact_literal_power(left_node, exponent)
                if folded is not None:
                    return folded
                raise NoRule(f"integer power {exponent} is too large to expand")
            return expand_power(left, exponent)
        try:
            over_arrays = self.semantics.rank(left_node) > 0 or self.semantics.rank(right_node) > 0
        except Unanalyzable:
            over_arrays = False
        if over_arrays or self.elemental:
            spelling = self.intrinsics.get("array", {}).get("**", "_f_vpow")
            return f"{spelling}({left}, {right})"
        scalar = self.intrinsics.get("scalar", {}).get("**")
        if scalar:
            return f"{scalar}({left}, {right})"
        if self.profile.int_pow_expand and self._integer_exponent(left_node, right_node):
            # ``(xe(i)-x0)**(j-1)``: the exponent is an integer and the
            # emitter cannot see which one, so ``expand_power`` above had
            # nothing to expand and what was left was Python's ``**`` -- a
            # ``pow`` call the reference binary never makes (``_f_powi``).
            return f"_f_powi({left}, {right})"
        return None

    def _folded_real_exponent(self, node: Any) -> int | None:
        """A real literal exponent the reference compiler folds, not calls.

        ``uaf(p)**2._r8`` is a real power, so nothing above reads it as a
        literal exponent and what is emitted is a ``pow`` call -- which NumPy
        answers one ULP away from ``x*x`` often enough to fail a bit-exact
        gate (2 points of 321,888 on a day of ELM's CanopyFluxes). GCC folds
        ``pow(x, 2.0)`` into the multiplication unconditionally, because that
        is what the call must return anyway; every other whole-number real
        exponent it expands only under ``-funsafe-math-optimizations``, so
        those stay the call the reference binary makes.

        A named real PARAMETER is the same exponent: the compiler substitutes
        the constant before it folds, so XClib's ``lam**Two`` (``Two =
        2.0D0``) is ``lam*lam`` in the object code. As a ``pow`` call it
        differed in the last digit on 5 of 20,000 points of
        ``wggax_analy_erfc``, and QE's derivative benchmark saw it.
        """
        if not self.profile.int_pow_expand:
            return None
        value = self.semantics.integral_real_literal(node)
        if value is None:
            value = self.semantics.integral_real_parameter(node)
        return value if value in FOLDED_REAL_EXPONENTS else None

    def _integer_power(self, left_node: Any, right_node: Any) -> bool:
        """An INTEGER raised to an INTEGER, which is not a ``pow`` at all."""
        try:
            return self.semantics.is_integer(left_node) and self.semantics.is_integer(right_node)
        except Unanalyzable:
            return False

    def _integer_exponent(self, left_node: Any, right_node: Any) -> bool:
        """A real raised to an integer, which is the case ``powi`` covers.

        An integer base is left alone: Fortran's integer power is its own
        arithmetic (``2**(-1)`` is zero, not a half), which ``_f_ipow``
        spells above.
        """
        try:
            return self.semantics.is_integer(right_node) and not self.semantics.is_integer(
                left_node
            )
        except Unanalyzable:
            return False

    def _comparison(self, spelling: str, left: Any, right: Any, rl: str, rr: str) -> str:
        if rl in self.handles and ((RELATIONAL_OPS[spelling], rr) in ((">", "0"), (">=", "1"))):
            # The Fortran asks whether the registration exists by comparing
            # the index it was given; the translation holds something that is
            # not an index, and the question is whether it is set.
            return f"bool({rl})"
        if not (self.semantics.is_character(left) or self.semantics.is_character(right)):
            return f"({rl} {RELATIONAL_OPS[spelling]} {rr})"
        if RELATIONAL_OPS[spelling] not in ("==", "!="):
            # Fortran orders character strings by the collating sequence after
            # blank padding; ordering them any other way is a different answer.
            raise NoRule(f"character comparison {spelling}")
        negated = "not " if RELATIONAL_OPS[spelling] == "!=" else ""
        return f"({negated}_fstr_eq({rl}, {rr}))"

    def _not(self, node: Any) -> str:
        operator, operand = node.children
        if str(operator).upper() != ".NOT.":
            raise NoRule(f"unary logical operator {operator}")
        if self.vector_boolean or self._array_valued(operand):
            return f"(~({self.render(operand)}))"
        return f"(not {self.render(operand)})"

    def _array_valued(self, node: Any) -> bool:
        """Whether a logical operand is an array, so ``.NOT.`` / ``.AND.`` /
        ``.OR.`` have to be elementwise -- ``any( .not. l_valid )`` over
        ``logical, dimension(nz) :: l_valid`` (CLUBB's new_pdf), outside any
        WHERE. Python's ``not`` on an array raises; ``~`` is the operator.

        A rank the semantics cannot settle -- a name no declaration in this
        file covers, a use-import of a stubbed module -- takes the scalar
        spelling, and the name goes on ``assumed_scalar`` so the block
        report carries the assumption: ``not`` of a length-1 array is a
        wrong answer that raises nothing (ledger #32 row 5)."""
        if self._bare_array_component(node):
            return True
        if isinstance(node, f03.Name) and not self.semantics.rank_declared(node):
            self.assumed_scalar.add(str(node).lower())
            return False
        try:
            return self.semantics.rank(node) > 0
        except Exception:  # rank refuses what it cannot settle
            for name in walk(node, f03.Name):
                self.assumed_scalar.add(str(name).lower())
            return False

    def _bare_array_component(self, node: Any) -> bool:
        """Whether a logical operand is a bare component its type declares an
        array, or a comparison of one: COSP2's ``cosp_errorCheck`` asks
        ``any(cospgridIN%lat .lt. -90 .OR. cospgridIN%lat .gt. 90)``.
        ``rank`` keeps its scalar assumption for a bare component, and the
        ``.OR.`` became Python's ``or`` of two arrays, which raises; the
        type's declaration (``_component_rank``) settles it. A component
        inside a function reference (``associated(x%p) .and. x%p(1) > 0``)
        is no operand here, so a scalar test keeps its short circuit."""
        while isinstance(node, f03.Parenthesis):
            node = node.children[1]
        if isinstance(node, f03.Data_Ref):
            return bool(self.semantics._component_rank(node))
        children = getattr(node, "children", None)
        if (
            children
            and len(children) == 3
            and isinstance(children[1], str)
            and children[1].upper() in RELATIONAL_OPS
        ):
            return any(self._bare_array_component(side) for side in (children[0], children[2]))
        return False

    # -- references -----------------------------------------------------------

    def reference(self, node: Any) -> str:
        """``name(...)``: a subscript, an intrinsic, or a call."""
        name = str(node.children[0]).lower()
        if self.semantics.is_array(name):
            return self.subscript(name, node.children[1])
        # F77's specific spellings are the same intrinsic: canonicalise here,
        # once, so the constant folder, the scalar/array split and the
        # elemental dispatch below all see a name they know. A name that
        # canonicalised is the intrinsic, whatever else is declared under it.
        canonical = self.semantics.canonical_intrinsic(name)
        if canonical == name and self._is_procedure_dummy(name, node.children[1]):
            # The caller passed a callable, so this is a call whatever the
            # rest of the name resolution would make of it. It precedes the
            # intrinsic tables too: a dummy may be named after one, and the
            # argument is the caller's, not ours.
            arguments = self._arguments(_items(node.children[1]))
            return f"{self.names.symbol(name)}({', '.join(arguments)})"
        name = canonical

        items = _items(node.children[1])
        if name in self.semantics.generics:
            name = self.semantics.dispatch(name, items)

        shadowed = self._shadows_intrinsic(name, items)
        if not shadowed:
            quad = self._binary128_intrinsic(name, items)
            if quad is not None:
                return quad
            single = self._binary32_intrinsic(name, items)
            if single is not None:
                return single

            folded = self._constant_fold(name, items)
            if folded is not None:
                return folded

        arguments = self._arguments(items)
        call = self._call(name, items, arguments)
        if call is not None:
            return call
        if shadowed and name in self.names.use_bindings:
            return f"{self.names.use_bindings[name]}({', '.join(arguments)})"
        try:
            return self._binary32_preserved(name, items, self._intrinsic(name, items, arguments))
        except UnknownReference:
            bound = self.names.use_bindings.get(name)
            if bound is not None:
                # A USE-imported function, called through its module's alias.
                # This has to come before the subscript below, and did not:
                # ``parallelmin(min_area, hybrid)`` was emitted as
                # ``_reduction_mod.parallelmin[min_area - 1, hybrid - 1]``,
                # which is not a refusal but runnable, wrong code -- with the
                # zero-based shift applied to what are arguments.
                return f"{bound}({', '.join(arguments)})"
            if self._unspelled_intrinsic(name, items):
                # The standard's function, not an array: nothing in scope
                # declares or imports the name, or its arguments are ones no
                # subscript takes. ``digits(x)`` came out ``digits[x - 1]``,
                # a NameError at best (FNP-D0027).
                raise NoRule(f"intrinsic {name!r} has no spelling in this translation") from None
            # Neither a procedure this file declares, nor an intrinsic, nor
            # a name a USE statement bound: what is left is a subscript of
            # something it use-imports without the dimensions. Reading it as
            # a call would emit a call to a name nothing defines; a subscript
            # is what the source spelling says, and what the pipeline settled
            # on.
            declared = self.semantics.declaration(name)
            if (
                declared is not None
                and not declared.get("dims")
                and declared.get("dtype") not in (None, "UNDECLARED", "PROCEDURE", "str")
                and not declared.get("procedure")
            ):
                # A DECLARED scalar cannot be subscripted (a CHARACTER one
                # can: ``s(i:j)``), so this is a call to something no table
                # knows -- an unmapped intrinsic -- and never ``name[args -
                # 1]``. Undeclared names keep the fallback: the extractor has
                # blind spots (host-associated arrays, duplicate subprogram
                # names) where the name is a real array.
                raise NoRule(f"unknown function or array {name!r}") from None
            return self.subscript(name, node.children[1])

    def _is_ranked(self, node: Any) -> bool:
        """Whether an expression is array-valued (rank > 0), as far as the
        semantics can settle; scalar where it cannot."""
        try:
            return self.semantics.rank(node) > 0
        except Unanalyzable:
            return False

    def _unspelled_intrinsic(self, name: str, items: list[Any]) -> bool:
        """Whether an unresolved ``name(...)`` is a standard intrinsic this
        translation has no rule for, rather than an array it cannot see.

        The subscript fallback exists for arrays a module use-imports
        without their dimensions, so a name only a USE statement could have
        brought in keeps it: an ONLY list that names it binds it, and a bare
        USE of a module that is not intrinsic may. Even then, a keyword or a
        non-integer argument is no subscript.
        """
        if name not in STANDARD_FUNCTIONS:
            return False
        if (
            name in self.names.use_bindings
            or name in self.names.use_parameters
            or name in self.names.companion_globals
        ):
            return False
        bare_use = False
        for statement in self.semantics.module.get("use_statements", ()):
            match = USE_STATEMENT.match(statement)
            if match and not match.group(2) and match.group(1).lower() not in INTRINSIC_MODULES:
                bare_use = True
        if not bare_use:
            return True

        def no_subscript(item: Any) -> bool:
            if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
                return True
            if isinstance(item, f03.Subscript_Triplet):
                return False
            # Definitely not integer, not merely untyped here: an index
            # the scope cannot type is still an index.
            return self.semantics._integral_or_unknown(item) is False

        return any(no_subscript(item) for item in items)

    def _shadows_intrinsic(self, name: str, items: list[Any]) -> bool:
        """Whether ``name(...)`` is a procedure with source that hides the
        intrinsic of the same name: one of this module's, a sibling's, or a
        USE-imported one (COSP2's quickbeam_optics: ``USE math_lib, ONLY:
        gamma``, a series approximation, not libm's ``tgammaf``). A
        USE-imported name referenced with an argument list is a function
        unless the list is a substring range."""
        if name in self.semantics.procedures or name in self.remotes:
            return True
        return name in self.names.use_bindings and not any(
            isinstance(item, f03.Subscript_Triplet) for item in items
        )

    def _is_procedure_dummy(self, name: str, arglist: Any) -> bool:
        """Whether ``name(...)`` calls a callable this subprogram was passed.

        Two ways in. ``EXTERNAL``, ``PROCEDURE`` and an explicit INTERFACE
        body say so in the declaration; F77 had none of those spellings, so a
        scalar non-character DUMMY referenced with an argument list is one by
        use -- there is nothing else it could be, because a dummy that were
        an array would have been declared with a shape.
        """
        if arglist is None:
            return False
        declared = self.semantics.declaration(name)
        if declared is not None and declared.get("procedure"):
            return True
        argument = next((a for a in self.semantics.subprogram["args"] if a["name"] == name), None)
        return argument is not None and not argument.get("dims") and argument.get("dtype") != "str"

    def bound(self, text: str, substitutions: dict[str, str] | None = None) -> str:
        """Declared bound text -> Python: the simple spellings token by token
        (``_bound_tokens``); a specification expression that calls another
        intrinsic over the dummies (COSP2's compute_toa_reflectace:
        ``cloudIndicies(COUNT(tau(1:nLevels) > 0))``) as the expression it
        is, rendered like the body's, its value an integer count. What
        neither reads refuses the statement that needed the bound.

        ``substitutions`` is for a *callee's* bound read in its caller
        (``extent``): a name that is one of the callee's dummies is the
        actual the call binds to it, parenthesised, and one the call leaves
        unbound refuses, as it does when it is the whole bound."""
        try:
            return self._bound_tokens(text, substitutions)
        except NoRule:
            if substitutions or not SPEC_INTRINSIC_CALL.search(text):
                raise
            try:
                node = f03.Expr(text)
                rendered = self.render(node)
            except Exception:  # the parser or the renderer: the token path's refusal stands
                raise NoRule(f"dim expr {text!r}") from None
            return f"int({rendered})"

    def _bound_tokens(self, text: str, substitutions: dict[str, str] | None = None) -> str:
        """Bound texts that are simple -- names, integers, ``+ - * /``,
        parentheses, ``size(a, n)``, max/min and the conversions."""

        # An automatic array sized off another argument. UBOUND is the same
        # question on an axis based at one, and the dimension may be written
        # with or without ``dim=``. On an axis declared from another lower
        # bound, UBOUND is that bound plus the extent, less one (FNP-D0006).
        def extent(match: re.Match[str]) -> str:
            name = self.names.symbol(match.group(1).lower())
            dimension = match.group(2)
            if dimension is None:
                return self.extent_of(name)
            axis = int(DIM_KEYWORD.sub("", dimension)) - 1
            along = self.extent_along(name, axis)
            if match.group(0).lower().startswith("ubound"):
                origins = self._bound_origins(match.group(1).lower())
                if origins is not None and axis < len(origins):
                    if origins[axis] != indexing.UNIT_ORIGIN:
                        return f"(({self._origin(origins[axis])}) + {along} - 1)"
            return along

        if EXTENT.fullmatch(text):
            return EXTENT.sub(extent, text)
        rendered, position = [], 0
        opens_intrinsic = False  # the next "(" opens a max/min call
        calls: list[bool] = []  # per open parenthesis: a max/min call?
        for match in BOUND_TOKENS.finditer(text):
            if match.start() != position:
                raise NoRule(f"dim expr {text!r}")
            position = match.end()
            piece = match.group(0)
            inquiry = EXTENT.fullmatch(piece)
            if inquiry is not None:
                # ``size(x)-1``, ``2*size(c,2)``: an extent is a *term* of a
                # bound, not only a whole one. Substituting it into the text
                # before this loop spelled ``np.size(x) - 1``, which the loop
                # then refused at the ``.`` it has no token for -- an array
                # the source sizes off its argument, deferred over the
                # spelling of the answer rather than over the question.
                rendered.append(extent(inquiry))
            elif "%" in piece:
                # ``bounds%begp`` sizing a local: the component of a dummy,
                # which is an attribute of the same name on this side.
                # ``idwbuff(1)%beg`` is the component of an element of an
                # array of derived type (MFC's index windows, module state
                # set at run time), and ``eqn_idx%stress%end`` a chain: the
                # element by its literal subscript, then attribute by
                # attribute.
                chain = COMPONENT_BOUND.fullmatch(piece)
                assert chain is not None
                root, element, components = chain.groups()
                head = self.names.symbol(root)
                if element is not None and element in ("1", "2", "3"):
                    head = f"{head}[{int(element) - 1}]"
                elif element is not None:
                    # a literal the body never spells has no hoisted
                    # constant; a subscript is exact as a Python int
                    hoisted = self.names.literals.get(element) or element
                    head = f"{head}[({hoisted}) - 1]"
                for component in components.split("%")[1:]:
                    head = f"{head}.{pysafe(component.strip().lower())}"
                rendered.append(head)
            elif (element := ELEMENT_BOUND.fullmatch(piece)) is not None and element.group(
                1
            ).lower() not in ("max", "min"):
                # ``rep_v(3)``: the element of a rank-1 array (unit lower
                # bound), not a call -- the only kind of reference a bound
                # holds besides max/min and the extent inquiries above.
                name = element.group(1).lower()
                dims = (self.semantics.declaration(name) or {}).get("dims") or []
                if len(dims) != 1 or str(dims[0].get("lb", "1")) != "1":
                    raise NoRule(f"dim expr {text!r}")
                rendered.append(f"{self.names.symbol(name)}[{int(element.group(2)) - 1}]")
            elif piece.lower() in ("max", "min") and text[match.end() :].lstrip().startswith("("):
                # ``max(2, edsclr_dim)`` sizing a local (CLUBB's windm
                # solver): Python spells the two intrinsics the same way,
                # and a bound's operands are integers. A comma is legal
                # inside one of these calls alone.
                rendered.append(piece.lower())
                opens_intrinsic = True
            elif (
                piece.lower() in BOUND_INTRINSICS
                and text[match.end() :].lstrip().startswith("(")
                and not self.semantics.is_array(piece.lower())
            ):
                # ``dimension(nint(kOBL_depth))`` (CVMix's KPP work arrays,
                # a real dummy rounded to a count): the intrinsic as the
                # body spells it. Bare, ``nint`` is a name nothing defines.
                # A conversion's comma would be its KIND, which a count
                # does not need; it is refused below rather than passed on.
                rendered.append(self.scalar_table[piece.lower()])
                opens_intrinsic = piece.lower() not in KIND_CONVERSIONS
            elif re.match(r"[A-Za-z_]", piece):
                if substitutions is not None and piece.lower() in substitutions:
                    actual = substitutions[piece.lower()]
                    if not actual:
                        raise NoRule(f"dummy dimension {text!r} is not bound by this call")
                    rendered.append(f"({actual})")
                else:
                    rendered.append(self.names.symbol(piece))
            elif piece.isdigit() and piece not in ("0", "1", "2"):
                # ``fdelta(jpb1:jpb2)`` with the constant module's values
                # substituted is ``(16:29)``: a literal the body never spells
                # has no hoisted constant, and a bound is exact as a Python
                # int (RRTMG's SW cldprop_sw deferred whole over it).
                rendered.append(self.names.literals.get(piece) or piece)
            elif piece == "(":
                calls.append(opens_intrinsic)
                opens_intrinsic = False
                rendered.append(piece)
            elif piece == ")":
                if calls:
                    calls.pop()
                rendered.append(piece)
            elif piece == ",":
                if not (calls and calls[-1]):
                    raise NoRule(f"dim expr {text!r}")
                rendered.append(piece)
            else:
                rendered.append(piece)
        if position != len(text):
            raise NoRule(f"dim expr {text!r}")
        return _integer_divisions("".join(rendered))

    def extent_of(self, name: str) -> str:
        """How many elements an array has, as this target spells it."""
        return f"np.size({name})"

    def extent_along(self, name: str, axis: int) -> str:
        """The same along one zero-based axis.

        Named rather than written inline because it is a *spelling*, and the
        Numba backend's differs: ``np.size`` compiles under ``@njit`` but its
        axis argument does not, so a kernel asks the shape tuple instead. Two
        methods and not one because an unqualified extent has no axis to pass
        and the two targets agree on it.
        """
        return f"np.size({name}, {axis})"

    def _triplet(self, node: Any) -> str:
        """A range in a value position, as a Python ``slice`` object.

        Not the subscript path: that one knows which array it is indexing and
        can shift by the declared lower bound. A triplet reaching here has no
        array behind it -- it is an actual argument, and all that is known is
        Fortran's inclusive upper edge and one-based start. The pipeline's
        spelling, parentheses included, because a translation that differs
        here differs in text a differential compares.
        """
        lower, upper, step = node.children
        lower_text = self.render(lower) if lower is not None else ""
        upper_text = self.render(upper) if upper is not None else ""
        step_text = self.render(step) if step is not None else ""
        if lower_text:
            lower_text = f"({lower_text}) - 1"
        tail = f", {step_text}" if step_text else ""
        return f"slice({lower_text or 'None'}, {upper_text or 'None'}{tail})"

    def run_bounded_state(self, name: str) -> bool:
        """Whether ``name`` is this module's own allocatable whose ALLOCATEs
        leave its lower bounds to the run (``CONFLICTING_BOUNDS``): the
        module that allocates it can keep the bounds beside it. A
        companion's keeps the refusal -- its bounds live in its module."""
        record = self.semantics.module or {}
        return any(
            str(state.get("name", "")).lower() == name.lower() and state.get("allocatable")
            for state in record.get("module_state") or ()
        )

    def state_bound_key(self, name: str) -> str:
        """``module.name``: where the module keeps an allocatable's bounds."""
        return f"{(self.semantics.module or {}).get('module', '')}.{name.lower()}"

    def subscript(self, name: str, arglist: Any) -> str:
        """An array element or slice, shifted to zero-based."""
        declaration = self.semantics.declaration(name)
        if name in self.pointer_conflicts:
            raise NoRule(f"pointer {name!r}: {self.pointer_conflicts[name]}")
        dims = self.allocated_bounds.get(name, (declaration or {}).get("dims"))
        if dims == CONFLICTING_BOUNDS and name.lower() in self.run_bounded_pointers:
            key, rank = self.run_bounded_pointers[name.lower()]
            dims = [{"lb": f"{RUN_ORIGIN}_f_state_lb({key!r}, {axis + 1})"} for axis in range(rank)]
        if dims == CONFLICTING_BOUNDS and self.run_bounded_state(name):
            # The module's own allocatable, allocated from different bases
            # on different paths (MFC's ``rho_sf``): the executed ALLOCATE's
            # bounds, which the module keeps beside it (``_f_state_lb``),
            # looked up by name -- the lookup reads nothing the source does
            # not, so a block that only writes the array still writes only.
            key = self.state_bound_key(name)
            dims = [
                {"lb": f"{RUN_ORIGIN}_f_state_lb({key!r}, {axis + 1})"}
                for axis in range(len((declaration or {}).get("dims") or ()))
            ]
        if dims == CONFLICTING_BOUNDS:
            why = self.allocate_conflicts.get(name)
            raise NoRule(
                f"module allocatable {name!r} is allocated with lower bounds that do not "
                "agree, or with one this subprogram cannot evaluate" + (f": {why}" if why else "")
            )
        positions = indexing.describe(arglist, dims, rank_of=self.semantics.rank)
        symbol = self.names.symbol(name)
        parts = [self._position(p, symbol, axis, dims) for axis, p in enumerate(positions)]
        return f"{symbol}[{', '.join(parts)}]"

    def _position(
        self,
        position: indexing.Position,
        array: str | None = None,
        axis: int | None = None,
        dims: list[dict[str, Any]] | None = None,
    ) -> str:
        """One subscript position of ``array`` along zero-based ``axis``.

        The array, axis and declared ``dims`` are only read by a section: one
        whose edges the runtime works out, where an implied edge has to be
        spelled as the bound it stands for, and one whose stop edge may have
        to be kept from going negative. ``None`` for a caller with no array
        to name.
        """
        if position.kind is Kind.VECTOR:
            return f"(({self.render(position.index)}) - 1)"
        if position.kind is Kind.INDEX:
            folded = indexing.fold(position, WHITELIST_INT)
            if folded is not None:
                return str(folded)
            return self._shift(self.render(position.index), position.origin)
        dim = dims[axis] if dims and axis is not None and axis < len(dims) else None
        return self._range(position, array, axis, dim)

    def _range(
        self,
        position: indexing.Position,
        array: str | None = None,
        axis: int | None = None,
        dim: dict[str, Any] | None = None,
    ) -> str:
        """``lo:hi`` inclusive becomes ``lo':hi'+1`` exclusive."""
        step = self.render(position.step) if position.step is not None else None
        if step is not None and step.lstrip("(").startswith("-"):
            # A descending section: the runtime works the edges out, because
            # the stop edge underflows at the first element. The declared
            # lower bound goes with them.
            lower, upper = self._stepped_edges(position, array, axis)
            return f"_f_rstep_lb({lower}, {upper}, {step}, {self._origin(position.origin)})"
        if step is not None and not step.strip("()").isdigit():
            # A step whose sign this cannot read -- a dummy, a variable
            # (CLUBB's ``grid_dir_indx``, 1 or -1 with the grid's direction):
            # the ascending spelling ``lo:hi+1:step`` stops one short when the
            # step turns out negative, and is empty at the first element. The
            # runtime reads the sign and builds the slice (#75).
            lower, upper = self._stepped_edges(position, array, axis)
            return f"_f_rstep_any({lower}, {upper}, {step}, {self._origin(position.origin)})"
        start = ""
        if position.lower is not None:
            folded = indexing.fold_index(position.lower, position.origin, WHITELIST_INT)
            start = (
                str(folded)
                if folded is not None
                else self._shift(self.render(position.lower), position.origin)
            )
        stop = self._stop(position, dim) if position.upper is not None else ""
        return f"{start}:{stop}" + (f":{step}" if step is not None else "")

    def _stop(self, position: indexing.Position, dim: dict[str, Any] | None) -> str:
        """The exclusive stop edge of an ascending section, kept off zero's
        far side.

        A section whose upper subscript is below its lower one is empty, and
        its subscripts need not be within the bounds (F2018 9.5.3.3.2):
        ``a(1:-1)`` selects nothing, as does ``s(1:-1)`` of a string. Rendered
        as it stood, the stop edge was ``-1`` and CPython counted it from the
        end -- ``a[0:-1]`` is every element but the last, ``s[0:(-1)]`` the
        string less its last character (FNP-D0037, FNP-D0043). A stop edge at
        zero or above means what Fortran means, so the one that could go
        below it is clamped there. Not where it cannot: a non-negative
        literal (a negative one is folded to the ``0`` it clamps to), the
        axis's own declared upper bound (below the lower one only on a
        zero-size axis, where every slice is empty) while the variables it
        names still hold the values the bounds took on entry, the section's
        own lower edge (``a(i:i)`` is never empty), and an inquiry that
        cannot answer below zero.
        """
        rendered = self.render(position.upper)
        literal = self.semantics.integer_literal(position.upper)
        low = _integer_text(position.origin)
        if literal is not None and low is not None:
            if literal - low + 1 < 0:
                return "0"
            if position.shifts_by_one:
                return rendered
        stop = (
            rendered
            if position.shifts_by_one
            else f"({rendered}) - ({self._origin(position.origin)}) + 1"
        )
        if literal is not None and low is not None:
            return stop
        upper = _bound_text(position.upper)
        if (
            upper is not None
            and upper == _bound_text((dim or {}).get("ub"))
            and self._kept_from_entry(upper)
        ) or (position.lower is not None and upper == _bound_text(position.lower)):
            return stop
        if (
            position.shifts_by_one
            and isinstance(position.upper, f03.Intrinsic_Function_Reference)
            and str(position.upper.children[0]).lower() in NON_NEGATIVE_INQUIRIES
        ):
            return stop
        return f"max(0, {stop})"

    def _kept_from_entry(self, text: str) -> bool:
        """Whether every variable a declared bound names keeps its value
        (``rwset.kept_from_entry``, which the read/write sets draw on too)."""
        return kept_from_entry(text, self.semantics)

    def capture_bounds(
        self, name: str, dims: list[dict[str, Any]], spelled: list[str]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """``dims`` with each lower bound that can move held in a local, and
        the assignments that fill those locals.

        An array's bounds are fixed when it comes into being -- on entry for
        an explicit-shape dummy or an automatic local (F2018 10.1.11), at
        its ALLOCATE for an allocatable (F2018 9.7.1.2) -- but a subscript
        was shifted by the bound *text*, re-read at every use. ``allocate(
        a(-n:n))``, then ``n = n + 1``, then ``a(0)``: the shift was
        ``(0) - (- n)`` with the new ``n``, and the element read was
        ``a(1)``; LBOUND and UBOUND answered -3 and 1 where gfortran says
        -2 and 2 (FNP-D0049). Where the subprogram can redefine a name the
        bound reads (``rwset.captured``), the bound's value is read once,
        into ``_lb_<array>_<axis>``, and the returned dims name that local,
        so the subscripts, LBOUND/UBOUND and section edges read it through
        ``subscript`` and ``_bound_origins`` as they read a bound text. The
        caller emits the assignments where the array comes into being.
        ``spelled`` is each axis's lower bound as Python. A bound that
        cannot move is left as it is, and so is its emitted text.
        """
        kept: list[dict[str, Any]] = []
        assignments: list[str] = []
        for axis, (dim, lower) in enumerate(zip(dims, spelled, strict=True)):
            if not captured(dim.get("lb"), self.semantics):
                kept.append(dim)
                continue
            hidden = f"_lb_{name.lower()}_{axis + 1}"
            assignments.append(f"{hidden} = {lower}")
            kept.append({**dim, "lb": hidden, "source_lb": dim["lb"]})
        return kept, assignments

    def _stepped_edges(
        self, position: indexing.Position, array: str | None, axis: int | None
    ) -> tuple[str, str]:
        """Both edges of a section the runtime slices, implied ones spelled.

        An omitted first subscript is the axis's lower bound and an omitted
        second one its upper bound, whatever the sign of the step (F2018
        9.5.3.3.2): ``a(::-1)`` is empty, and ``a(:1:-1)`` is ``a(1)`` alone.
        Handed to the runtime as ``None``, an implied edge took Python's
        meaning instead -- the end the step walks *from* -- so all three of
        ``a(:1:-1)``, ``a(n::-1)`` and ``a(::-1)`` summed the whole array
        reversed (FNP-D0001). The lower bound is the one the subscript
        already shifts by; the upper bound is the lower one plus the axis's
        extent less one, asked of the array the way every other extent is.
        """
        origin = self._origin(position.origin)
        lower = self.render(position.lower) if position.lower is not None else origin
        if position.upper is not None:
            return lower, self.render(position.upper)
        if array is None or axis is None:
            raise NoRule("an implied upper edge of a stepped section, with no array to size it")
        extent = self.extent_along(array, axis)
        upper = extent if position.shifts_by_one else f"({origin}) + {extent} - 1"
        return lower, upper

    def _origin(self, origin: str) -> str:
        """A declared lower bound, as Python.

        Through ``bound`` like every other declared bound. The origin is
        Fortran source text, and a name in it means whatever this module's USE
        statements bound it to -- emitting it raw put a bare ``nhe`` beside the
        ``_dimensions_mod.nhe`` that the same subscript already spelled
        correctly, which is a NameError rather than a matter of style.

        Constant folding upstream still works on the raw text: it is doing
        arithmetic on the Fortran, not naming anything.

        An origin only the run knows (``RUN_ORIGIN``, a component's lower
        bound read from its object) is already Python.
        """
        if origin.startswith(RUN_ORIGIN):
            return origin[len(RUN_ORIGIN) :]
        return self.bound(origin)

    def _shift(self, rendered: str, origin: str) -> str:
        if origin == indexing.UNIT_ORIGIN:
            return f"{rendered} - 1"
        return f"({rendered}) - ({self._origin(origin)})"

    def _data_ref(self, node: Any) -> str:
        """``a % b % c(i, k)`` -> ``a.b.c[i - 1, k - 1]``.

        A component of a section of an array of records (``a(:)%c``,
        ``a(i:j)%c%d``) is the array of that component over the section, as
        gfortran evaluates it: ``_f_record_parts(_f_records(a)[:], lambda _r:
        _r.c)``, whether the records are a NumPy object array or a list."""
        parts: list[str] = []
        section: list[Any] = []
        rendered = self._data_ref_parts(node, parts, section)
        if rendered is not None:
            return rendered
        if section and section[0] < len(parts) - 1:
            at, records = section
            rest = ".".join(parts[at + 1 :])
            return f"_f_record_parts({records}, lambda _r: _r.{rest})"
        return ".".join(parts)

    def section_component(self, node: Any) -> tuple[str, str] | None:
        """``a(sec)%c%d`` as the section's records and ``"c.d"``: a component,
        named by plain components, of a section of an array of records
        (WAVEWATCH III's ``PTR%B(:,:)%N = 0`` in ``gsu_create``); else None."""
        parts: list[str] = []
        section: list[Any] = []
        if self._data_ref_parts(node, parts, section) is not None or not section:
            return None
        at, records = section
        rest = ".".join(parts[at + 1 :])
        return (records, rest) if re.fullmatch(r"\w+(?:\.\w+)*", rest) else None

    def written_ref(self, node: Any) -> str:
        """A data-ref the statement defines. A component of a section of an
        array of records (``a(:)%c = 0``, an OUT actual ``a(:)%c``) is a
        value here, not storage: refused by name."""
        rendered = self._data_ref(node)
        if rendered.startswith("_f_record_parts("):
            raise NoRule("a component of a section of an array of records, defined")
        return rendered

    def _data_ref_parts(self, node: Any, parts: list[str], section: list[Any]) -> str | None:
        """``_data_ref``'s parts, appended to ``parts``; ``section`` the first
        part subscripted by a section (its position in ``parts``, the section
        of the records). A whole reference (a bound call) is returned."""
        for position, component in enumerate(node.children):
            if isinstance(component, f03.Data_Ref):
                # fparser nests them when the chain is long enough.
                whole = self._data_ref_parts(component, parts, section)
                if whole is not None:
                    return whole
            elif isinstance(component, f03.Name):
                name = str(component)
                parts.append(self.names.symbol(name) if position == 0 else pysafe(name.lower()))
            elif isinstance(component, f03.Part_Ref):
                name = str(component.children[0]).lower()
                head = self.names.symbol(name) if position == 0 else pysafe(name)
                if position > 0 and name in self.type_bound:
                    # `obj%method(args)` is a call; only the domain package
                    # knows which components are procedures rather than
                    # arrays, because the type is declared elsewhere.
                    called = ", ".join(self.render(item) for item in _items(component.children[1]))
                    parts.append(f"{head}({called})")
                    continue
                if position == len(node.children) - 1 and position > 0:
                    # ``obj%f(args)`` with a subscript-shaped argument list:
                    # a component that is a binding of the prefix's type is
                    # a function reference, not an element of an array.
                    prefix_type = self.semantics.chain_type(list(node.children[:position]))
                    if (
                        prefix_type is not None
                        and self.semantics.component_of(prefix_type, name) is None
                        and self.semantics.binding_of(prefix_type, name) is not None
                    ):
                        prefix = Designator(".".join(parts), prefix_type)
                        return self.bound_function(prefix, name, _items(component.children[1]))
                if position > 0:
                    # Neither a component nor a binding of a type whose whole
                    # ancestry is known: ``procedure(func), pointer :: f``.
                    # ``me%f(x)`` calls it; ``me.f[x - 1]`` would index it.
                    owner = self.semantics.chain_type(list(node.children[:position]))
                    if owner is not None and self.semantics.is_procedure_component(owner, name):
                        raise NoRule(f"call through the procedure component {name!r}")
                dims = self._component_dims(node, position, name)
                positions = indexing.describe(
                    component.children[1], dims, rank_of=self.semantics.rank
                )
                subscripts = ", ".join(self._position(p) for p in positions)
                if not section and any(p.kind is not Kind.INDEX for p in positions):
                    # the section of the records (a list taken as an array)
                    records = ".".join([*parts, head])
                    section += [len(parts), f"_f_records({records})[{subscripts}]"]
                parts.append(f"{head}[{subscripts}]")
            else:
                raise NoRule(f"data-ref component {type(component).__name__}")
        return None

    def selector_dims(self, selector: Any) -> Any:
        """The dims an ``associate`` alias inherits from its selector.

        ``slatop => pftcon%slatop`` binds a name the body then subscripts as
        a plain array, so the shift the component carries -- its allocated
        lower bound -- has to travel with the alias, or the alias is shifted
        by one where the selector would have been shifted by zero. A
        subscripted selector is a section, based at 1.
        """
        if not isinstance(selector, f03.Data_Ref) or len(selector.children) != 2:
            return None
        component = selector.children[1]
        if isinstance(component, f03.Part_Ref):
            # A section (MARBL's ``PAR_in => PAR%interface(0,:)``, the
            # component allocated from 0): LBOUND of a section is 1 on
            # every axis, and so is the alias's.
            return None
        if not isinstance(component, f03.Name):
            return None
        return self._component_dims(selector, 1, str(component).lower())

    def _component_dims(self, node: Any, position: int, component: str) -> Any:
        """The declared -- or allocated -- dims of ``root%component``.

        Only the first component of a chain is resolved: the root's
        declaration names its type, the type record names the component,
        and an ``allocate (obj%c(0:n))`` seen by the frontend is on that
        record as ``allocated_dims``. Deeper chains and unknown types keep
        the unit origin, which is the shift every component had before.
        """
        if position != 1:
            return None
        root = node.children[0]
        root_name = str(root.children[0] if isinstance(root, f03.Part_Ref) else root).lower()
        # ``derived_type_of``, not the declaration: a function's record result
        # (``function initialize_scalar(seed) result(twister)``) has no
        # declaration of its own, and its ``twister%state(0:)`` is no less
        # based at 0.
        type_name = self.semantics.derived_type_of(root_name)
        if type_name is None:
            return None
        record = self.semantics.types.get(type_name, {}).get(component)
        if not record:
            return None
        if record.get("run_bounds") and not record.get("allocated_dims"):
            # An allocatable component keeps the bounds it was allocated
            # with, and the tree allocates this one from more than one base
            # (MFC's ``q_prim_vf(i)%sf`` from ``idwbuff(1)%beg``, from 0, from
            # 1): each axis is shifted by the object's own lower bound, read
            # at run time from the object (1 where it carries none).
            holder = self.render(root)
            return [
                {
                    "lb": f"{RUN_ORIGIN}_f_component_lb({holder}, {component!r}, {axis + 1})",
                    "ub": d.get("ub"),
                }
                for axis, d in enumerate(record.get("dims") or ())
            ]
        return record.get("allocated_dims") or record.get("dims")

    # -- calls ----------------------------------------------------------------

    def actual_argument(
        self, formal: dict[str, Any], actual: Any, substitutions: dict[str, str]
    ) -> str:
        """One actual argument, as the *callee's* dummy sees it.

        Fortran's sequence association lets an actual of lower rank -- a whole
        array passed to a two-dimensional dummy, an array element passed to an
        array dummy -- stand for the contiguous memory the dummy spans, and a
        target with real array objects has to say so. Applied wherever a call
        is bound against a record, which is both statements (``call qrfac(...,
        a, ...)``) and expressions: ``enorm(m, a(1, j))`` passes the whole of
        column ``j``, and rendering the element alone hands ``enorm`` a scalar
        to subscript.
        """
        rendered = self.render(actual)
        formal_dims = formal.get("dims") or []
        if not formal_dims:
            return rendered
        try:
            rank = self.semantics.rank(actual)
        except REFUSED:
            return rendered
        element = (
            rank == 0
            and isinstance(actual, f03.Part_Ref)
            and self.semantics.is_array(str(actual.children[0]).lower())
        )
        if self._assumed_size(formal_dims):
            # ``x(*)``: the dummy spans the caller's storage from the element
            # to the end of the array, and only the caller knows how far
            # that is. Rendering the element alone -- what an unbounded
            # dummy used to get -- hands the callee one number to subscript.
            if element:
                return self._association_tail(actual, formal_dims, substitutions)
            if rank is not None and 0 < rank < len(formal_dims):
                # ``vl(ldvl, *)`` handed a rank-1 ``vl``: the leading axes have
                # the extents the call binds, and the assumed-size last axis
                # takes whatever the actual's storage has left, in column-major
                # order. ``-1`` asks NumPy for exactly that only when the
                # storage fills whole columns, which a leading extent of 1
                # always does; any other raised on the partial last column
                # Fortran allows (``v(2, *)`` over five elements, FNP-D0045),
                # and the runtime keeps it.
                leading = [self.extent(d, substitutions) for d in formal_dims[:-1]]
                if all(axis == "1" for axis in leading):
                    return f"np.reshape({rendered}, ({', '.join(leading)}, -1), order='F')"
                return f"_f_seq_tail({', '.join([rendered, '0', *leading])})"
            if rank is not None and rank > len(formal_dims):
                # A whole matrix handed to ``c(*)`` -- ``h12(..., a, mda, 1,
                # i-1)``: the dummy spans all of its storage in column-major
                # order, from the first element. Rendering the array alone
                # handed the callee two axes to subscript with one index.
                leading = [self.extent(d, substitutions) for d in formal_dims[:-1]]
                return f"_f_seq_tail({', '.join([rendered, '0', *leading])})"
            return rendered
        if not all(d.get("ub") for d in formal_dims):
            return rendered
        if rank is not None and 0 < rank < len(formal_dims):
            # Fortran sequence association: a lower-rank actual fills the
            # dummy in column-major order, and the dummy takes only as much
            # of it as its extents span -- ``nnls(w, n1, n1, m, ...)`` hands
            # ``a(mda, n)`` the first ``n1*m`` cells of a longer workspace,
            # and reshaping the whole of ``w`` raised on the size.
            extents = [self.extent(d, substitutions) for d in formal_dims]
            span = " * ".join(f"({axis})" for axis in extents)
            flat = rendered if rank == 1 else f"np.ravel({rendered}, order='F')"
            return f"np.reshape({flat}[:{span}], ({', '.join(extents)},), order='F')"
        if rank is not None and rank > len(formal_dims) and formal.get("intent") == "IN":
            # The same association from a higher rank: COSP2's lidar_column hands
            # ``tmpFlip(npoints,1,llm)`` to cosp_cldfrac's ``tmp(npoints,nlev)``,
            # and the rank-3 array subscripted with two indices was an array where
            # the callee compares a value. The actual's elements in array element
            # order fill the dummy. An INTENT(IN) dummy only: the reshaped actual
            # may be a copy, which a dummy the callee defines would write into.
            extents = [self.extent(d, substitutions) for d in formal_dims]
            span = " * ".join(f"({axis})" for axis in extents)
            return (
                f"np.reshape(np.ravel({rendered}, order='F')[:{span}], "
                f"({', '.join(extents)},), order='F')"
            )
        if element:
            return self.sequence_association(actual, formal_dims, substitutions)
        if rank == len(formal_dims) and rank > 1 and isinstance(actual, f03.Name):
            # A whole array of the dummy's rank. Where the dummy declares
            # other extents -- ``y(3, 2)`` for ``x(2, 2)`` -- Fortran
            # associates the leading part of the storage, and the array
            # handed over in its own shape had the callee index the caller's
            # axes: ``x(1, 2)`` read ``y(1, 2)``, not ``y(3, 1)`` (FNP-D0016).
            # The run time folds the storage onto the dummy's extents, and an
            # OUT or INOUT result goes back through ``_f_copy_out`` in the
            # same order. Where the declarations show the extents agree --
            # ``fjac(ldfjac, n)`` for ``a(lda, n)`` bound ``lda = ldfjac`` --
            # the array goes over as it is, as it always did. One axis has
            # no fold to get wrong: ``x(i)`` is the actual's ``i``-th element
            # either way, and a rank-1 actual goes over as it is.
            # A dummy extent the call does not bind is refused by ``extent``:
            # neither side can then say where the dummy ends.
            if not self._same_extents(str(actual).lower(), formal_dims, substitutions):
                extents = [self._dummy_extent(d, substitutions) for d in formal_dims]
                return f"_f_seq_shape({', '.join([rendered, *extents])})"
        return rendered

    def _dummy_extent(self, dim: dict[str, Any], substitutions: dict[str, str]) -> str:
        """One axis's extent of a callee's explicit-shape dummy, in the caller's names.

        An integer literal is written as it is: the extent is a count the
        runtime reads, not a value in the arithmetic, and the caller's module
        need not have hoisted the callee's ``x(4)``.
        """

        def side(text: str) -> str:
            return text if text.isdigit() else self.extent({"ub": text}, substitutions)

        upper = side(str(dim["ub"]))
        lower = str(dim.get("lb") or "1")
        if lower == "1":
            return upper
        return f"({upper}) - ({side(lower)}) + 1"

    def _same_extents(
        self, name: str, formal_dims: list[dict[str, Any]], substitutions: dict[str, str]
    ) -> bool:
        """Whether the actual ``name`` is declared with the dummy's extents.

        Read off the text, both sides in the caller's names: the same lower
        and upper bound spelled the same way. Anything the text cannot show
        -- an allocatable's or an assumed-shape array's axes, bounds spelled
        differently -- is left to the run time, where an equal shape costs a
        comparison and nothing else. So are bounds over a variable the body
        can change: the actual's extent is the one it had on entry, and the
        same text now may name another (FNP-D0049).
        """
        declared = (self.semantics.declaration(name) or {}).get("dims") or []
        if name in self.allocated_bounds or len(declared) != len(formal_dims):
            return False
        try:
            for mine, theirs in zip(declared, formal_dims, strict=True):
                if not mine.get("ub") or str(mine["ub"]) in ("*", ":"):
                    return False
                if not self._kept_from_entry(f"{mine.get('lb') or 1} {mine['ub']}".lower()):
                    return False
                lower = self.bound(str(mine.get("lb") or "1"))
                wanted = self.extent({"ub": str(theirs.get("lb") or "1")}, substitutions)
                if lower != wanted or self.bound(str(mine["ub"])) != self.extent(
                    theirs, substitutions
                ):
                    return False
        except REFUSED:
            return False
        return True

    @staticmethod
    def _assumed_size(formal_dims: list[dict[str, Any]]) -> bool:
        """``x(*)`` or ``x(n, *)``: the last axis has no extent of its own."""
        return bool(formal_dims and formal_dims[-1].get("assumed_size"))

    def _association_tail(
        self, actual: Any, formal_dims: list[dict[str, Any]], substitutions: dict[str, str]
    ) -> str:
        """An element actual for an assumed-size dummy: the actual's memory
        from the element on, as the array the callee reads and writes.

        A rank-1 actual to a rank-1 dummy is a plain slice, a view. Anything
        else -- ``a(i, 1)`` to ``dx(*)``, ``c(i, 1)`` to ``u(iue, *)``, a
        vector to ``x(2, *)`` -- goes through the runtime's ``_f_seq_tail``:
        the storage from the element on in column-major order, a view when
        the actual is Fortran-contiguous (the gate's inputs and every
        reshaped window are) and the tail fills whole columns, with a rank-2
        dummy's leading extents folded onto it the way Fortran lays it out,
        partial last column included. SLSQP's ``dcopy(n, a(i, 1),
        la, ...)`` and ``h12(..., c(i, 1), lc, ..., c(j, 1), ...)`` were
        refused here, which deferred every block that recovers a matrix row.
        """
        name = str(actual.children[0]).lower()
        declaration = self.semantics.declaration(name) or {}
        symbol = self.names.symbol(name)
        start = self._association_start(actual)
        if len(declaration.get("dims") or []) == 1 and len(formal_dims) == 1:
            return f"{symbol}[{start}:]"
        leading = [self.extent(d, substitutions) for d in formal_dims[:-1]]
        return f"_f_seq_tail({', '.join([symbol, start, *leading])})"

    def substitutions(self, record: dict[str, Any], actuals: list[Any]) -> dict[str, str]:
        """Formal name -> the actual bound to it, rendered in the caller's scope.

        Keyed in one case, because ``a(Lda, n)`` and the dummy ``lda`` are one
        name; and every formal gets an entry, bound or not, because a
        dimension no actual answered is a different thing from a name both
        sides can see. ``extent`` reads both facts.
        """
        table = {formal["name"].lower(): "" for formal in record["args"]}
        for formal, actual in zip(record["args"], actuals, strict=False):
            if actual is None:
                continue
            try:
                table[formal["name"].lower()] = self.render(actual)
            except REFUSED:
                pass
        return table

    # -- sequence association -------------------------------------------------

    def sequence_association_target(
        self, actual: Any, formal_dims: list[dict[str, Any]], substitutions: dict[str, str]
    ) -> tuple[str, bool]:
        """The same association, as somewhere a callee's OUT array can land.

        Returns the target text and whether the value has to be flattened in
        column-major order first. The input form is free to build a reshaped
        *copy*; a target cannot -- what is written has to reach the caller's
        own memory -- so only the two forms that are views are allowed here:
        the leading axes taken whole, and a slice of a rank-1 actual. Anything
        else is refused rather than written to a copy nobody reads, which is
        what ``wa(index + 1)`` was doing: assigned as if it were the single
        element the source spells, so the callee's whole array landed on one
        scalar and NumPy said so.
        """
        if self._assumed_size(formal_dims):
            # The tail view the callee was handed; the copy-out onto it is
            # the same memory, so the writes it made in place stand.
            tail = self._association_tail(actual, formal_dims, substitutions)
            if not tail.startswith("_f_seq_tail("):
                return tail, True
            # A higher-rank tail has no slice to assign through, so the
            # runtime writes the callee's array back into the caller's
            # column-major storage: ``{}`` is where the value goes, whole,
            # so the runtime can tell the view it handed out from a copy.
            name = str(actual.children[0]).lower()
            start = self._association_start(actual)
            return f"_f_seq_tail_out({self.names.symbol(name)}, {start}, {{}})", False
        whole = self._leading_axes_whole(actual, formal_dims)
        if whole is not None:
            # The view the callee was handed is where its result lands (#27);
            # ``[...]`` sends it through the runtime's copy-out like any other
            # whole-array target.
            return f"{whole}[...]", False
        name = str(actual.children[0]).lower()
        declaration = self.semantics.declaration(name) or {}
        if len(declaration.get("dims") or []) != 1:
            raise NoRule(f"seq-assoc target: {name} is not rank-1 and not at a lower bound")
        offset, span, _ = self._association_offset(actual, formal_dims, substitutions)
        return f"{self.names.symbol(name)}[{offset}:{offset} + {span}]", True

    def _leading_axes_whole(self, actual: Any, formal_dims: list[dict[str, Any]]) -> str | None:
        """``arr(1, k)`` to a rank-1 formal: the whole of column ``k``.

        ``None`` when the element is not at the lower bound of the leading
        axes, which is where the general offset form has to be used instead.
        """
        name = str(actual.children[0]).lower()
        subscripts = self._subscript_nodes(actual)
        declaration = self.semantics.declaration(name)
        if declaration is None:
            raise NoRule(f"seq-assoc: undeclared {name}")
        actual_dims = declaration.get("dims") or []
        if len(subscripts) != len(actual_dims):
            raise NoRule(f"seq-assoc: rank mismatch {name}")
        if len(formal_dims) > len(actual_dims):
            # A rank-1 actual filling a rank-2 dummy -- ``wa(index + 1)`` for
            # ``fjac(ldfjac, n)``. There are no leading axes to take whole,
            # but the association is ordinary: memory is memory, and the
            # offset form below spells it.
            return None
        first_scalar = None
        for at, subscript in enumerate(subscripts):
            if not isinstance(subscript, f03.Subscript_Triplet):
                if first_scalar is None:
                    first_scalar = at
            else:
                first_scalar = None
        if first_scalar is None:
            raise NoRule(f"seq-assoc: no scalar subscript in {name}")
        at_lower_bound = (
            first_scalar == 0
            and isinstance(subscripts[0], f03.Int_Literal_Constant)
            and str(subscripts[0]).split("_")[0] == str(actual_dims[0].get("lb", "1"))
        )
        if not (at_lower_bound and len(formal_dims) <= len(actual_dims) - first_scalar):
            return None
        parts = []
        for at in range(len(actual_dims)):
            if at < len(formal_dims):
                parts.append(":")
                continue
            # A trailing scalar subscript shifts by the axis's DECLARED
            # lower bound, not a blanket 1 (#39): an element ``a(1,1,ie)``
            # of a local ``a(np,np,nets:nete)`` is ``a[:, :, ie - nets]``.
            low = actual_dims[at].get("lb", "1")
            if low in (None, "1", ":"):
                parts.append(self._shifted(subscripts[at]))
            else:
                parts.append(f"({self.render(subscripts[at])}) - ({self.bound(low)})")
        return f"{self.names.symbol(name)}[{', '.join(parts)}]"

    @staticmethod
    def _subscript_nodes(actual: Any) -> list[Any]:
        arglist = actual.children[1]
        if arglist is None:
            return []
        return list(arglist.children) if hasattr(arglist, "children") else [arglist]

    def _association_offset(
        self, actual: Any, formal_dims: list[dict[str, Any]], substitutions: dict[str, str]
    ) -> tuple[str, str, str]:
        """``(offset, span, shape)`` for an element actual, in column-major order.

        The stride along an axis is the array's own extent there, not the text
        of its declared upper bound: the two agree, and asking the array does
        not read a name the block never mentions -- ``a(Lda, n)`` made every
        such call look like a read of ``lda``, which the static read/write
        gate reported as a disagreement -- nor does it get a non-unit lower
        bound wrong.
        """
        axes = [self.extent(d, substitutions) for d in formal_dims]
        offset = self._association_start(actual)
        return offset, " * ".join(f"({axis})" for axis in axes), ", ".join(axes)

    def _association_start(self, actual: Any) -> str:
        """The element's 0-based position in the actual's column-major storage."""
        name = str(actual.children[0]).lower()
        subscripts = self._subscript_nodes(actual)
        declaration = self.semantics.declaration(name) or {}
        actual_dims = declaration.get("dims") or []
        symbol = self.names.symbol(name)
        shifts = []
        for at, subscript in enumerate(subscripts):
            low = actual_dims[at].get("lb", "1")
            shifts.append(f"({self.render(subscript)} - {low})")
        offset = shifts[0]
        stride = "1"
        for at in range(1, len(shifts)):
            stride = f"{stride} * {self.extent_along(symbol, at - 1)}"
            offset = f"{offset} + {shifts[at]} * {stride}"
        return offset

    def sequence_association(
        self, actual: Any, formal_dims: list[dict[str, Any]], substitutions: dict[str, str]
    ) -> str:
        """A scalar element actual -- ``arr(i, k)`` -- passed to an array
        formal. Fortran passes contiguous memory starting at the element.

        The common pattern is the element sitting at the lower bound of the
        leading axes -- ``arr(1, k)`` -- which becomes taking those axes whole:
        ``arr[:, k - 1]``. The general form flattens in column-major order,
        offsets, and reshapes; correct everywhere, and worth avoiding where
        the cheap answer holds.
        """
        whole = self._leading_axes_whole(actual, formal_dims)
        if whole is not None:
            return whole
        offset, span, shape = self._association_offset(actual, formal_dims, substitutions)
        flat = f"{self.names.symbol(str(actual.children[0]).lower())}.ravel(order='F')"
        # The slice ends where the dummy does. Reshaping the whole tail is
        # what Fortran means only when the actual happens to end there too;
        # NumPy refuses any other size, so a dummy shorter than the memory
        # behind it -- ``enorm(m - j + 1, a(j, j))`` -- raised instead of
        # taking the first ``m - j + 1`` elements.
        return f"np.reshape({flat}[{offset}:{offset} + {span}], ({shape},), order='F')"

    def _shifted(self, node: Any) -> str:
        """A single 1-based index, 0-based. A literal folds only while the
        folded value stays inside the whitelist; otherwise it references the
        hoisted constant, minus one."""
        if isinstance(node, f03.Int_Literal_Constant):
            folded = int(str(node).split("_")[0]) - 1
            if folded in (0, 1, 2):
                return str(folded)
            return f"{self.names.literal(node)} - 1"
        return f"{self.render(node)} - 1"

    def extent(self, dim: dict[str, Any], substitutions: dict[str, str]) -> str:
        """One axis of a callee's dummy, as an expression the *caller* can read.

        A dummy's bound is written in the callee's names, so an axis named by
        one of the callee's own arguments is the actual the caller passed for
        it -- looked up without regard to case, because ``a(Lda, n)`` and the
        dummy ``lda`` are the same name. Missing that lookup renders the
        callee's parameter name in the caller's scope: ``r1mpyq(1, n, Qtf, 1,
        ...)`` reshaped ``qtf`` to ``(lda, n)``, and ``lda`` is a name the
        caller does not have.

        An axis the call did not bind is refused rather than guessed at, for
        the same reason. So is an arithmetic expression over the callee's
        arguments, name by name: ``dbint4``'s ``w(5, ndata + 2)`` bound
        ``ndata = nx`` is ``(nx) + 2`` in the caller, where it had been
        spelled ``ndata + 2`` -- a name the caller does not have, which the
        read/write gate reported and the call would have raised on. Anything
        that is not one of the callee's arguments -- a module parameter --
        means the same thing on both sides and goes through ``bound`` as it is.
        """
        text = str(dim["ub"])
        if text.lower() in substitutions:
            substituted = substitutions[text.lower()]
            if not substituted:
                raise NoRule(f"dummy dimension {text!r} is not bound by this call")
            return substituted
        return self.bound(text, substitutions)

    def _arguments(self, items: list[Any]) -> list[str]:
        rendered = []
        for item in items:
            if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
                keyword, value = item.children
                rendered.append(f"{str(keyword).lower()}={self.render(value)}")
            else:
                rendered.append(self.render(item))
        return rendered

    def float_kind(self, node: Any) -> str | None:
        """The type of a numeric expression as Fortran evaluates it:
        ``float32`` (real(4), the default real unless the build widened it),
        ``float64``, ``float128``, ``int``, or ``None`` where a leaf's type is
        not known here (a function no record types, a stub). Read off the
        declarations and the kind rules -- an integer operand takes the
        real's kind, two reals the wider -- nothing else is inferred."""
        try:
            if self.semantics.is_integer(node):
                return "int"
            if self.semantics.is_logical_or_character(node):
                return None
        except Unanalyzable:
            pass  # an unanalysable node answers by its operands
        if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            return self.float_kind(node.children[1])
        if isinstance(node, f03.Parenthesis):
            return self.float_kind(node.children[1])
        if isinstance(node, (f03.Name, f03.Real_Literal_Constant, f03.Data_Ref)):
            return self._real_kind_of(self.semantics.declared_dtype(node))
        if isinstance(node, (f03.Part_Ref, f03.Intrinsic_Function_Reference)):
            name = str(node.children[0]).lower()
            if self.semantics.is_array(name):
                return self._real_kind_of(self.semantics.declared_dtype(node))
            canonical = self.semantics.canonical_intrinsic(name)
            items = _items(node.children[1])
            positional = [i for i in items if not isinstance(i, f03.Actual_Arg_Spec)]
            if canonical in ("real", "dble", "float", "sngl", "dfloat"):
                return self._real_conversion_kind(canonical, items)
            if (
                canonical in BINARY32_INTRINSICS
                or canonical in BINARY32_PRESERVING
                or canonical
                in (
                    "sum",
                    "product",
                    "maxval",
                    "minval",
                    "epsilon",
                    "tiny",
                    "huge",
                )
            ):
                kinds = [self.float_kind(i) for i in positional[:2] if i is not None]
                return self._combined_kind(kinds) if kinds else None
            record = self.semantics.procedures.get(canonical)
            if record is not None and record.get("result_dtype") in REAL_KINDS:
                return str(record["result_dtype"])
            return None
        if isinstance(node, f03.Array_Constructor):
            # ``(/(i, i=0, n-1)/)``: integer-valued elements are an integer array
            items = node.children[1]
            values = (
                [items]
                if isinstance(items, f03.Ac_Implied_Do) or not hasattr(items, "children")
                else list(items.children)
            )
            kinds = []
            for value in values:
                while isinstance(value, f03.Ac_Implied_Do):
                    inner = value.children[0]
                    value = (
                        inner.children[0]
                        if hasattr(inner, "children")
                        and not isinstance(inner, (f03.Name, f03.Ac_Implied_Do))
                        and len(inner.children) == 1
                        else inner
                    )
                kinds.append(self.float_kind(value))
            return self._combined_kind(kinds) if kinds else None
        children: Any = getattr(node, "children", None) or ()
        if len(children) == 2 and isinstance(children[0], str) and children[0] in ("+", "-"):
            return self.float_kind(children[1])
        if len(children) == 3 and isinstance(children[1], str):
            if children[1] in ("+", "-", "*", "/", "**"):
                return self._combined_kind(
                    [self.float_kind(children[0]), self.float_kind(children[2])]
                )
        return None

    def complex_kind(self, node: Any) -> str | None:
        """``complex64`` or ``complex128`` for a complex expression whose kind
        the declarations say, else ``None`` (not complex, or not known here:
        a complex literal, a function no record types). Fortran's rules: two
        complex operands the wider, a real(8) beside a complex(4) widens it,
        an integer or real(4) operand takes the complex's kind."""
        if not self.semantics.is_complex(node):
            return None
        if isinstance(node, f03.Parenthesis):
            return self.complex_kind(node.children[1])
        children: Any = getattr(node, "children", None) or ()
        if len(children) == 2 and isinstance(children[0], str) and children[0] in ("+", "-"):
            return self.complex_kind(children[1])
        if len(children) == 3 and isinstance(children[1], str):
            if children[1] in ("+", "-", "*", "/", "**"):
                return self._complex_pair_kind(children[0], children[2])
            return None
        if isinstance(node, (f03.Name, f03.Data_Ref)):
            declared = str(self.semantics.declared_dtype(node) or "")
            return declared if declared in ("complex64", "complex128") else None
        if isinstance(
            node, (f03.Part_Ref, f03.Intrinsic_Function_Reference, f03.Function_Reference)
        ):
            name = str(node.children[0]).lower()
            if self.semantics.is_array(name):
                declared = str(self.semantics.declared_dtype(node) or "")
                return declared if declared in ("complex64", "complex128") else None
            items = _items(node.children[1])
            positional = [i for i in items if not isinstance(i, f03.Actual_Arg_Spec)]
            if name == "cmplx":
                kinds = [
                    i.children[1]
                    for i in items
                    if isinstance(i, f03.Actual_Arg_Spec) and str(i.children[0]).lower() == "kind"
                ] or positional[2:3]
                if not kinds:
                    return "complex64"  # the default complex, single as the default real
                dtype = self._kind_dtype(self.render(kinds[0]))
                return {"float32": "complex64", "float64": "complex128"}.get(str(dtype))
            if name in ("conjg", "sqrt", "exp", "log", "sin", "cos", "tan", "sinh", "cosh", "tanh"):
                return self.complex_kind(positional[0]) if positional else None
            record = self.semantics.procedures.get(name)
            if record is not None and record.get("result_dtype") in ("complex64", "complex128"):
                return str(record["result_dtype"])
        return None

    def _complex_pair_kind(self, left: Any, right: Any) -> str | None:
        """The kind of a binary operation with a complex operand (``None``
        when neither is complex or a kind is not known)."""
        kinds = []
        for side in (left, right):
            if self.semantics.is_complex(side):
                kind = self.complex_kind(side)
                if kind is None:
                    return None
                kinds.append(kind)
            else:
                real = self.float_kind(side)
                if real not in ("int", "float32", "float64"):
                    return None
                kinds.append("complex128" if real == "float64" else "complex64")
        if len(kinds) != 2 or not any(self.semantics.is_complex(s) for s in (left, right)):
            return None
        return "complex128" if "complex128" in kinds else "complex64"

    def _real_kind_of(self, declared: str | None) -> str | None:
        """A declared dtype as a real kind. Another module's variable may
        carry its kind unresolved (``UNKNOWN_REAL_KIND(wp)``: its record was
        made without the kinds module); the kind name resolves through this
        unit's kinds, which import the same one (COSP2's ``mod_modis_sim``
        state ``re_water_min``, real(wp), read by ``cosp_modis_init``)."""
        if declared in REAL_KINDS:
            return declared
        if str(declared or "") in ("int32", "int64"):
            return "int"  # another module's INTEGER parameter: is_integer may not see it
        match = re.fullmatch(r"UNKNOWN_REAL_KIND\((\w+)\)", str(declared or ""))
        if match is None:
            return None
        table = {**{k.lower(): v for k, v in self.kind_map.items()}, **self.semantics._kind_map()}
        resolved = table.get(match.group(1).lower())
        return resolved if resolved in REAL_KINDS else None

    @staticmethod
    def _combined_kind(kinds: list[str | None]) -> str | None:
        """The kind Fortran evaluates mixed operands in; ``None`` when any is
        unknown (an unknown operand may be the wider one)."""
        if not kinds or any(k is None for k in kinds):
            return None
        for kind in ("float128", "float64", "float32"):
            if kind in kinds:
                return kind
        return "int"

    def _real_conversion_kind(self, name: str, items: list[Any]) -> str | None:
        """The kind ``real(x[, kind])``/``float``/``sngl``/``dble`` gives: the
        KIND argument's, else the default real for ``real``/``float``/``sngl``
        of an integer or a real (the standard's Case (i)), double for
        ``dble``."""
        if name in ("dble", "dfloat"):
            return "float64"
        if name == "sngl":
            return "float32"
        kinded = self._conversion_dtype(name, items)
        if kinded is not None:
            return kinded
        positional = [i for i in items if not isinstance(i, f03.Actual_Arg_Spec)]
        if positional and self.float_kind(positional[0]) not in ("int", *REAL_KINDS):
            return None  # a complex or unknown argument keeps its own rule
        assumed = {k.lower(): v for k, v in self.kind_map.items()}.get("", "")
        return assumed if assumed in ("float32", "float64") else "float32"

    def _binary32_operation(
        self, left: Any, spelling: str, right: Any, rendered_left: str, rendered_right: str
    ) -> str | None:
        """``+ - * /`` with a real(4) operand. Both real(4) (or one an
        integer, converted to real(4) first, as Fortran converts it): the
        result rounded to binary32 (``_f4``) -- exact where NumPy already
        computed in float32, and the correctly rounded single where a
        float64 leaf (a hoisted literal, a NumPy integer) promoted it, since
        a binary64 + - * / of binary32 values rounded once to binary32 is the
        binary32 operation. A real(4) beside a real(8): the real(4) widened
        exactly first (``np.float64``), so a weak Python float on the other
        side cannot pull the operation down to single."""
        kinds = (self.float_kind(left), self.float_kind(right))
        if "float32" not in kinds or spelling == "**":
            # a power is ``_power``'s: an integer exponent is not converted
            return None
        operator = ARITH_OPS[spelling]
        if all(k in ("float32", "int") for k in kinds):
            parts = [
                rendered if kind == "float32" else f"np.float32({rendered})"
                for rendered, kind in zip((rendered_left, rendered_right), kinds, strict=True)
            ]
            return f"_f4({parts[0]} {operator} {parts[1]})"
        if "float64" in kinds:
            widened = self._binary32_widened(left, right, rendered_left, rendered_right)
            if widened == (rendered_left, rendered_right):
                return None
            return f"({widened[0]} {operator} {widened[1]})"
        return None

    @staticmethod
    def _held_as_binary32(node: Any, rendered: str) -> bool:
        """Whether a real(4) operand may be a NumPy float32 at run time: a
        default-kind literal is hoisted as the double of its binary32 value
        (``F32_``) or written as an exact Python float, and needs no
        widening; anything else (a variable, an element, a result) does."""
        if isinstance(node, f03.Real_Literal_Constant):
            return rendered.startswith("np.float32(")
        return True

    def _binary32_widened(
        self, left: Any, right: Any, rendered_left: str, rendered_right: str
    ) -> tuple[str, str]:
        """A comparison of a real(4) with a real(8): the real(4) widened
        exactly, as Fortran converts it, never the double rounded to single."""
        kinds = (self.float_kind(left), self.float_kind(right))
        if "float32" in kinds and "float64" in kinds:
            return (
                f"np.float64({rendered_left})"
                if kinds[0] == "float32" and self._held_as_binary32(left, rendered_left)
                else rendered_left,
                f"np.float64({rendered_right})"
                if kinds[1] == "float32" and self._held_as_binary32(right, rendered_right)
                else rendered_right,
            )
        return rendered_left, rendered_right

    def _binary32_intrinsic(self, name: str, items: list[Any]) -> str | None:
        """A conversion to real(4) (``real(x)``, ``real(x, 4)``, ``sngl``,
        ``float``): rounded once to binary32 (``_f4``); an intrinsic of
        real(4) arguments that gfortran calls libm for: the shim's
        (``_f4_fn``)."""
        positional = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
        if not positional:
            return None
        if name in ("real", "float", "sngl"):
            if self._real_conversion_kind(name, items) != "float32":
                return None
            if self.float_kind(positional[0]) not in ("int", *REAL_KINDS):
                return None
            if self.binary128_valued(positional[0]):
                return None
            return f"_f4({self.render(positional[0])})"
        if name in BINARY32_INTRINSICS and len(positional) <= 2:
            kinds = [self.float_kind(i) for i in positional]
            if kinds and all(k == "float32" for k in kinds):
                arguments = ", ".join(self.render(item) for item in positional)
                return self._binary32_call(name, arguments, positional)
        return None

    def _binary32_call(self, name: str, arguments: str, operands: list[Any]) -> str:
        """A real(4) libm intrinsic (or ``**``) as the compiled loop computes it:
        libmvec's lane in a DO loop the compiler vectorized -- unless no
        operand changes in that loop: invariant motion then computes it once,
        before the loop, by libm's scalar routine (COSP2's ``gases``:
        ``th**(0.8)`` in the loop over the water-vapour bands); in an array
        statement, as the report says of the statement."""
        if self.lane is not None:
            if not self.lane_variant or any(
                n in self.lane_variant for operand in operands for n in names_in(operand)
            ):
                index, low, high = self.lane
                at = f"({index}) - ({low}), ({high}) - ({low}) + 1"
                return f"_f4_fn({name!r}, {arguments}, at=({at}))"
            return f"_f4_fn({name!r}, {arguments})"
        if (
            name in ("sin", "cos")
            and not self.vector_statement
            and len(operands) == 1
            and id(operands[0]) in self.sincos_operands
        ):
            # SIN and COS of one value, fused by GCC into ``sincosf``, whose
            # sine glibc 2.28 rounds differently from ``sinf``'s on some
            # operands (WW3's w3sln1, w3iope: 1 ulp)
            name = f"sincos_{name}"
        if self.vector_statement is not None:
            return f"_f4_fn({name!r}, {arguments}, vector={self.vector_statement})"
        return f"_f4_fn({name!r}, {arguments})"

    def _binary32_preserved(self, name: str, items: list[Any], rendered: str) -> str:
        """An intrinsic whose real(4) result is exact or correctly rounded
        from its real(4) operands (ABS, MAX, SQRT, MOD, ...): its value as a
        binary32 (``_f4``), whatever width the spelling computed it in."""
        if name not in BINARY32_PRESERVING:
            return rendered
        positional = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
        kinds = [self.float_kind(i) for i in positional]
        if kinds and "float32" in kinds and all(k in ("float32", "int") for k in kinds):
            return f"_f4({rendered})"
        return rendered

    def binary128_valued(self, node: Any) -> bool:
        """Whether an expression is real(16)-valued: a binary128 operand in
        it that no integer, logical or narrowing conversion consumes. Fortran
        evaluates the whole of a numeric expression with one real(16)
        operand in real(16); the operands' declarations say so, nothing else
        is inferred (a function's result of the kind is not seen)."""
        try:
            if self.semantics.is_integer(node) or self.semantics.is_logical_or_character(node):
                return False
        except Unanalyzable:
            pass  # an unanalysable node answers by its operands
        if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            return self.binary128_valued(node.children[1])
        if isinstance(node, (f03.Name, f03.Real_Literal_Constant, f03.Data_Ref)):
            return self.semantics.declared_dtype(node) == "float128"
        if isinstance(node, (f03.Part_Ref, f03.Intrinsic_Function_Reference)):
            name = str(node.children[0]).lower()
            if self.semantics.is_array(name):
                return self.semantics.declared_dtype(node) == "float128"
            canonical = self.semantics.canonical_intrinsic(name)
            items = _items(node.children[1])
            if canonical in ("real", "dble", "float", "sngl", "dfloat"):
                return self._conversion_dtype(canonical, items) == "float128"
            if canonical in BINARY128_INTRINSICS or canonical in BINARY128_PRESERVING:
                return any(self.binary128_valued(item) for item in items)
            return False
        children = getattr(node, "children", None) or ()
        return any(
            self.binary128_valued(c) for c in children if not isinstance(c, str) and c is not None
        )

    def _binary128_constant(self, node: Any) -> bool:
        """A constant of kind 16 -- the module's own parameter, or another
        module's (no declaration in this scope, a binary128 dtype from the
        module that defines it): a constants file's ``_FQuad``."""
        name = str(node).lower()
        declared = self.semantics.declaration(name)
        if declared is not None:
            own = self.semantics.module.get("module_parameters") or []
            return declared.get("dtype") == "float128" and any(declared is p for p in own)
        # no declaration in scope: a companion module's parameter or a
        # use-imported constant (``_dispatch_declaration``), never a variable
        return self.semantics.declared_dtype(node) == "float128"

    def _conversion_dtype(self, name: str, items: list[Any]) -> str | None:
        """The real kind ``real(x, kind)``/``dble(x)`` converts to: its kind
        argument resolved through the unit's kinds, else the default."""
        if name in ("dble", "dfloat"):
            return "float64"
        kind = next(
            (
                item.children[1]
                for item in items
                if isinstance(item, f03.Actual_Arg_Spec) and str(item.children[0]).lower() == "kind"
            ),
            None,
        )
        positional = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
        if kind is None and len(positional) > 1:
            kind = positional[1]
        if kind is None:
            if positional and self.semantics.declared_dtype(positional[0]) in (
                "float32",
                "float64",
            ):
                return None
            assumed = {k.lower(): v for k, v in self.kind_map.items()}.get("", "")
            return assumed if assumed in ("float32", "float64") else "float32"
        spelling = str(kind).strip().lower()
        table = {**{k.lower(): v for k, v in self.kind_map.items()}, **self.semantics._kind_map()}
        literal = {"4": "float32", "8": "float64", "16": "float128"}
        resolved = table.get(spelling) or literal.get(spelling)
        return resolved if resolved in ("float32", "float64", "float128") else None

    def _binary128_intrinsic(self, name: str, items: list[Any]) -> str | None:
        """An intrinsic reference with a binary128 operand, or a conversion to
        kind 16: computed in binary128 by the gfortran runtime (``_fq_fn``),
        converted exactly (``_fq``) or rounded once (``_fq_real``)."""
        positional = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
        if not positional:
            return None
        if name in ("real", "dble", "float", "sngl", "dfloat"):
            target = self._conversion_dtype(name, items)
            if target == "float128":
                return f"_fq({self.render(positional[0])})"
            if target in ("float32", "float64") and self.binary128_valued(positional[0]):
                return f"_fq_real({self.render(positional[0])}, np.{target})"
            return None
        if name == "nint" and self.binary128_valued(positional[0]):
            # Into the kind asked for: the 8-byte one is the runtime's own
            # 64-bit conversion, not the low half of it.
            wide = self._conversion_kind(name, items) == 8
            return f"_fq_fn({'nint8' if wide else 'nint'!r}, {self.render(positional[0])})"
        if name in BINARY128_INTRINSICS and any(self.binary128_valued(i) for i in positional):
            arguments = ", ".join(self.render(item) for item in positional)
            return f"_fq_fn({name!r}, {arguments})"
        return None

    def _constant_fold(self, name: str, items: list[Any]) -> str | None:
        """Emit a compile-time fold, when the reference compiler did one."""
        if not self.profile.cfold_mpfr or name not in CONSTANT_FOLDED or not items:
            return None
        if not all(
            not isinstance(a, (f03.Actual_Arg_Spec, f03.Component_Spec))
            and self.semantics.is_constant(a)
            for a in items
        ):
            return None
        return f"_f_cfold('{name}', {', '.join(self.render(a) for a in items)})"

    def _call(self, name: str, items: list[Any], arguments: list[str]) -> str | None:
        """A call to something with source, here or in a sibling module."""
        if name in self.statement_functions:
            return f"{pysafe(name)}({', '.join(arguments)})"

        transform = self.function_transforms.get(name)
        if transform is not None:
            return str(transform(list(arguments)))
        remote = self.remotes.get(name)
        record = self.semantics.procedures.get(name)
        if record is None and remote is None:
            if name not in self.semantics.companion_generics:
                return None
            # A generic reached through a sibling translated module: the
            # overload is picked here, from the companion's specifics.
            name = self.semantics.dispatch(name, items)
            remote = self.remotes[name]
            record = self.semantics.procedures.get(name)
        target = (
            f"{remote.alias}.{remote.name}"
            if remote
            else pysafe(emit_name(record or {"name": name}))
        )
        if record is not None:
            # Sequence association applies to a function reference as much as
            # to a CALL: ``enorm(m, a(1, j))`` hands the callee the whole of
            # column ``j``, and rendering the element alone hands it a scalar
            # to subscript. Only where every actual is positional -- a keyword
            # actual is not bound to a formal by position, and guessing which
            # dummy it answers is how the reshape lands on the wrong one. A
            # sibling's function is bound the same way: ``ddot(n, w(i4), 1,
            # w(iff), 1)`` into a translated BLAS handed ``ddot`` two scalars.
            positional = not any(
                isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)) for item in items
            )
            if positional and len(items) <= len(record["args"]):
                substitutions = self.substitutions(record, items)
                arguments = [
                    self.actual_argument(formal, item, substitutions)
                    for formal, item in zip(record["args"], items, strict=False)
                ]
        first = ""
        if (
            record is not None
            and function_outputs(record)
            and not supplies_outputs(record, supplied_dummies(record, items))
        ):
            # Only optional OUT dummies, none of them supplied: the result
            # is the tuple's first slot, and the reference stays a value.
            first = "[0]"
        elif record is not None and function_outputs(record):
            # The callee hands its OUT/INOUT dummies back beside its result,
            # and an expression has nowhere to put them. Only the statement
            # layer, for ``x = f(...)`` as a whole, unpacks that tuple.
            raise NoRule(
                f"function {name} has OUT/INOUT dummy argument(s) "
                f"{', '.join(a['name'] for a in function_outputs(record))}, which only a "
                "whole-statement reference `x = f(...)` can carry back"
            )
        if record is not None and not remote:
            if record.get("host_writes"):
                # A function reference is an expression: there is no place
                # in it for the host variables the body changes to land, and
                # a subroutine convention here would put a tuple where the
                # caller expects a value.
                raise NoRule(
                    f"internal function {name} writes host variable(s) "
                    f"{', '.join(record['host_writes'])}, which a function reference "
                    "cannot carry back"
                )
            arguments = [
                *arguments,
                *(self.names.symbol(hv) for hv in record.get("host_vars") or ()),
            ]
        if record is not None and self._broadcasts(record, items):
            # An ELEMENTAL procedure called with an array actual has to be
            # mapped over it; its body was written at scalar rank.
            if first:
                raise NoRule(f"elemental function {name} returns its optional OUT dummies")
            return f"_f_ecall({target}, {', '.join(arguments)})"
        return f"{target}({', '.join(arguments)}){first}"

    def bound_function(self, obj: Any, method: str, items: list[Any]) -> str:
        """``obj%method(items)`` as a value: the function the object's
        declared type binds under ``method``, called with the object at its
        passed-object dummy (``Semantics.bound_call``).

        The procedure is called the way a plain reference to it would be --
        bare when it is this module's, through its alias when it is a
        translated sibling's -- and refused under the same rules: a function
        that hands OUT/INOUT dummies back is only a whole statement's to
        unpack, a procedure nothing here translates is not a call.
        """
        try:
            bound = self.semantics.bound_call(obj, method, items)
        except Unanalyzable as why:
            raise NoRule(str(why)) from None
        here = str(self.semantics.module.get("module", "")).lower()
        remote = None if bound.module == here else self.remotes.get(bound.name)
        record = bound.record
        if bound.module == here:
            record = next(
                (s for s in self.semantics.module["subprograms"] if s["name"] == bound.name),
                None,
            )
        elif remote is not None:
            record = self.semantics.procedures.get(remote.name, record)
        if record is None or (bound.module != here and remote is None):
            raise NoRule(
                f"type-bound call {obj}%{method}: {bound.name} of module {bound.module!r} "
                "is not translated here"
            )
        if record.get("kind") != "function":
            raise NoRule(f"type-bound call {obj}%{method}: {bound.name} is a subroutine")
        first = ""
        if function_outputs(record) and not supplies_outputs(
            record, supplied_dummies(record, items, bound.pass_index)
        ):
            first = "[0]"  # the result alone: no OUT dummy supplied
        elif function_outputs(record):
            raise NoRule(
                f"function {bound.name} has OUT/INOUT dummy argument(s) "
                f"{', '.join(a['name'] for a in function_outputs(record))}, which only a "
                "whole-statement reference `x = obj%f(...)` can carry back"
            )
        if record.get("host_writes"):
            raise NoRule(
                f"internal function {bound.name} writes host variable(s) "
                f"{', '.join(record['host_writes'])}, which a function reference "
                "cannot carry back"
            )
        formals = record["args"]
        names = [f["name"].lower() for f in formals]
        slots: list[Any] = [None] * len(formals)
        open_slots = [at for at in range(len(formals)) if at != bound.pass_index]
        if bound.pass_index is not None:
            slots[bound.pass_index] = obj
        position = 0
        for item in items:
            if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
                keyword = str(item.children[0]).lower()
                if keyword not in names:
                    raise NoRule(f"unknown keyword {keyword} in call {bound.name}")
                slots[names.index(keyword)] = item.children[1]
            else:
                if position >= len(open_slots):
                    raise NoRule(
                        f"more actuals ({len(items)}) than formals ({len(open_slots)}) "
                        f"in call {obj}%{method}"
                    )
                slots[open_slots[position]] = item
                position += 1
        substitutions = self.substitutions(record, slots)
        arguments: list[str] = []
        for formal, actual in zip(formals, slots, strict=True):
            if actual is None:
                if not formal["optional"]:
                    raise NoRule(f"missing required actual {formal['name']} in {obj}%{method}")
                continue
            rendered = self.actual_argument(formal, actual, substitutions)
            by_keyword = formal["optional"] or any("=" in a for a in arguments)
            arguments.append(f"{pysafe(formal['name'])}={rendered}" if by_keyword else rendered)
        arguments = [
            *(a for a in arguments if "=" not in a),
            *(a for a in arguments if "=" in a),
            *(self.names.symbol(hv) for hv in record.get("host_vars") or ()),
        ]
        declared = self.semantics.declared_class_of(obj)
        if declared is not None:
            self.dispatch.setdefault(
                f"{str(obj).lower()}%{method}",
                f"{bound.module}.{bound.name} (declared type {declared}"
                + (f", binding of {bound.via}" if bound.via != declared else "")
                + ")",
            )
        target = f"{remote.alias}.{remote.name}" if remote else pysafe(emit_name(record))
        if self._broadcasts(record, [s for s in slots if s is not None]):
            if first:
                raise NoRule(f"elemental function {bound.name} returns its optional OUT dummies")
            return f"_f_ecall({target}, {', '.join(arguments)})"
        return f"{target}({', '.join(arguments)}){first}"

    def _broadcasts(self, record: dict[str, Any], items: list[Any]) -> bool:
        if not any("ELEMENTAL" in str(p).upper() for p in (record.get("prefixes") or ())):
            return False
        for item in items:
            argument = item.children[1] if isinstance(item, f03.Actual_Arg_Spec) else item
            try:
                if self.semantics.rank(argument) > 0:
                    return True
            except Unanalyzable:
                pass
        return False

    # -- intrinsics -----------------------------------------------------------

    def _intrinsic(self, name: str, items: list[Any], arguments: list[str]) -> str:
        if name == "present":
            return self._present(arguments[0])
        if name in ("allocated", "associated"):
            return f"({arguments[0]} is not None)"
        external = self.externals.get(name)
        if external is not None and external.get("kind") == "function":
            return f"_ext.{name}({', '.join(arguments)})"
        # ``stubs`` is deliberately NOT consulted here. The pipeline answers
        # from that table only for references parsed as structure
        # constructors; a plainly-parsed ``hist_fld_active(name_out)`` is
        # refused and deferred to a human. Stubbing it here instead once
        # turned that whole IF construct into ``if False:`` -- emitted, dead,
        # and wrong in a way nothing downstream would notice.
        if name in ("lbound", "ubound"):
            return self._bound_inquiry(name, items)
        if name in KIND_INQUIRIES:
            declared = self._kind_inquiry(name, items)
            if declared is not None:
                return declared
        if name in ARRAY_TRANSFORM:
            return self._array_transform(name, items)
        if name in REDUCTIONS:
            return self._reduction(name, arguments, items)
        if name in MODEL_INQUIRIES and items and arguments:
            # ``epsilon(1._sp)``: the inquiry answers about its argument's
            # kind, and a real(4) literal renders as a Python float, whose
            # model is the double's (COSP2's cmp_beta divided by 2.2e-16
            # instead of 1.1920929e-07). The Fortran kind decides.
            first = items[0].children[1] if isinstance(items[0], f03.Actual_Arg_Spec) else items[0]
            if self.float_kind(first) == "float32":
                arguments = [f"np.float32({arguments[0]})", *arguments[1:]]

        try:
            # A keyword's value ranks like a positional one: ``merge(1, 0,
            # mask = cloudy > 0)`` is an array merge. (``kind=`` and ``dim=``
            # are scalars and change nothing.)
            rank = max(
                (
                    self.semantics.rank(a.children[1] if isinstance(a, f03.Actual_Arg_Spec) else a)
                    for a in items
                ),
                default=0,
            )
        except Unanalyzable:
            # Scalar, as the pipeline reads it. An argument this cannot rank
            # is usually not an intrinsic's at all -- the two paths below
            # both end in ``UnknownReference`` for a name the table does not
            # hold, which ``reference`` then resolves as a USE-bound call or
            # a subscript. Refusing here instead pre-empted both, and a name
            # with source one module over never got the chance to resolve.
            rank = 0

        if name in COMPLEX_LIBM and any(
            self.semantics.is_complex(a) for a in items if not isinstance(a, f03.Actual_Arg_Spec)
        ):
            # ``sin(x)`` of a complex x (CARMA's besseljy: ``XI * SIN(X)``,
            # ``EXP(CI * X)``): the scalar spelling is ``math.sin``, which takes
            # NumPy's complex scalar as its real part (a ComplexWarning, no
            # error); NumPy's complex ufunc is libm's csin, as gfortran's call.
            return f"np.{name}({', '.join(_without_kind(name, arguments))})"
        if name in INTEGER_CONVERSIONS:
            return self._integer_conversion(name, items, arguments, rank)
        if name in BIT_WIDTH_INTRINSICS:
            # The operand's declared KIND is the width the bits live in: a
            # scalar of the kind is a Python int, which has none of its own.
            operands = items[:1] if name == "ishft" else items[:2]
            values = [i.children[1] if isinstance(i, f03.Actual_Arg_Spec) else i for i in operands]
            widths = [
                b
                for b in (self._integer_width(v) or self.semantics.integer_bits(v) for v in values)
                if b
            ]
            if widths:
                arguments = [*arguments, f"bits={max(widths)}"]
        if rank > 0:
            return self._over_arrays(name, arguments)
        return self._over_scalars(name, arguments)

    def _substring_rank(self, items: list[Any]) -> bool:
        """Whether the rank an argument has is only a substring's.

        ``s(i:i)`` of a CHARACTER scalar ranks as a section here, so
        ``index(letters, s(i:i))`` and ``ichar(s(i:i))`` reach the array
        path with scalar strings. Their scalar spelling is the right one,
        and mapping it would hand back a 0-d array where a number was.
        """
        for item in items:
            for reference in walk(item, f03.Part_Ref):
                declared = self.semantics.declaration(str(reference.children[0]))
                if declared and declared.get("dtype") == "str" and not declared.get("dims"):
                    return True
        return False

    def _integer_conversion(
        self, name: str, items: list[Any], arguments: list[str], rank: int
    ) -> str:
        """``INT``/``NINT``/``FLOOR``/``CEILING`` into the INTEGER kind the
        source asked for.

        ``_without_kind`` drops a conversion's KIND, which for a REAL result
        is the double this translation computes in anyway. For an INTEGER
        one it is the *range*: ``nint(x, kind=8)`` of 3.0d10 is 30000000000,
        and the default-kind ``_f_nint(x)`` answered the low half of it (an
        int32, which a caller's int64 store then widened as such). So the
        kind is read and a 64-bit one handed on; the default kind keeps the
        spelling it always had. A kind that is not 4 or 8 -- or that nothing
        here can evaluate -- is refused rather than guessed at."""
        kind = self._conversion_kind(name, items)
        values = _without_kind(name, arguments)
        table = self.array_table if rank > 0 and name in self.array_table else self.scalar_table
        if kind == 8:
            values = [*values, "8"]
        return f"{table[name]}({', '.join(values)})"

    def _integer_width(self, node: Any) -> int | None:
        """An integer expression's KIND in bits, where its declaration or its
        literal spelling says -- a default one is 32 -- or ``None``.

        A BOZ constant answers ``None`` on purpose: in a bit intrinsic it
        takes the kind of the other operand.
        """
        while isinstance(node, f03.Parenthesis) or _signed(node):
            node = node.children[1]
        if isinstance(node, (f03.Hex_Constant, f03.Octal_Constant, f03.Binary_Constant)):
            return None
        if isinstance(node, (f03.Intrinsic_Function_Reference, f03.Part_Ref)) and not (
            self.semantics.is_array(str(node.children[0]))
        ):
            called = str(node.children[0]).lower()
            items = _items(node.children[1])
            if called in INTEGER_CONVERSIONS:
                return 64 if self._conversion_kind(called, items) == 8 else 32
            if called in BIT_WIDTH_INTRINSICS:
                inner = [self._integer_width(i) for i in items[: 1 if called == "ishft" else 2]]
                known = [w for w in inner if w is not None]
                return max(known) if known else None
            return None
        children = getattr(node, "children", None)
        if children and len(children) == 3 and _is_arithmetic(children[1]):
            left, right = self._integer_width(children[0]), self._integer_width(children[2])
            return max(left, right) if left is not None and right is not None else None
        return {"int32": 32, "int64": 64}.get(self.inquiry_dtype(node) or "")

    def _kind_named(self, name: str, depth: int = 4) -> int | None:
        """The kind a kind parameter names, or ``None`` where this cannot tell.

        Its initializer first, where this scope can see it: a bare number
        is itself, ``selected_int_kind(r)`` and ``kind(1_8)`` what gfortran
        makes of them, and another kind parameter what *that* names. The
        frontend's kind map is the fallback, as the byte width of the dtype
        it resolved the name to -- ``r8 = selected_real_kind(12)`` is 8 --
        because gfortran numbers kinds by bytes, which is why ``int(x, r8)``
        is a 64-bit integer. The map comes second because it reads an
        integer kind as "int32 unless it needs int64": ``selected_int_kind(4)``
        is ``int32`` there and kind 2 in gfortran.
        """
        declared = (
            self.semantics.declaration(name) or self.semantics.companion_parameters.get(name) or {}
        )
        initializer = str(declared.get("init_expr") or "").lower().replace(" ", "")
        if initializer.isdigit():
            return int(initializer)
        spelled = re.fullmatch(r"selected_int_kind\((?:r=)?(\d+)\)", initializer)
        if spelled:
            return _selected_int_kind(int(spelled.group(1)))
        spelled = re.fullmatch(r"kind\([-+]?\d+(?:_(\w+))?\)", initializer)
        if spelled:
            suffix = spelled.group(1)
            if suffix is None:
                return 4
            if suffix.isdigit():
                return int(suffix)
            return self._kind_named(suffix, depth - 1) if depth else None
        if depth and initializer != name and re.fullmatch(r"[a-z]\w*", initializer):
            aliased = self._kind_named(initializer, depth - 1)
            if aliased is not None:
                return aliased
        return KIND_BYTES.get(self.kind_map.get(name, ""))

    def _kind_inquiry(self, name: str, items: list[Any]) -> str | None:
        """``KIND``, ``HUGE``, ``TINY``, ``EPSILON``, ``PRECISION``: facts
        about the argument's *declared* kind, answered from the declaration.

        The runtime used to decide by the Python type of the value it was
        handed, and that is not the kind: ``kind(x4)`` of a ``real(4)``
        answered 8 and ``huge(k8)`` of an ``integer(8)`` the int32 maximum,
        because a float is a float and an int an int (FNP-D0007, FNP-D0008);
        and a ``real(8)`` assigned the integer ``0`` holds a Python ``0``,
        so ``huge(x)`` answered 2147483647 for it (FNP-D0039). The dtype is
        a translation-time fact, so it is passed -- ``_f_huge(k8,
        'int64')`` -- and the argument stays in the call because the source
        reads it. A kind this cannot resolve, and an argument the inquiry
        does not take, are refused. ``None`` for a binary128 argument, whose
        value carries its own model.
        """
        values = [
            item.children[1]
            if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec))
            else item
            for item in items
        ]
        if len(values) != 1:
            raise NoRule(f"{name} takes one argument")
        dtype = self.inquiry_dtype(values[0])
        if dtype is None and self.float_kind(values[0]) in ("float32", "float64", "float128"):
            dtype = self.float_kind(values[0])  # a computed argument's, by promotion
        if dtype == "float128":
            return None
        if dtype is None:
            raise NoRule(f"{name}({values[0]}): the argument's kind is not one this resolves")
        if dtype not in KIND_INQUIRIES[name]:
            raise NoRule(f"{name} of a {dtype}")
        return f"{self.scalar_table[name]}({self.render(values[0])}, {dtype!r})"

    def inquiry_dtype(self, node: Any) -> str | None:
        """The dtype of an inquiry's argument, from its declaration or its
        literal spelling, or ``None`` where that is not settled.

        Only what a declaration or a literal says: a computed expression's
        kind is Fortran's promotion rules, and nothing here needs them.
        ``real(4)`` reaches here as ``UNKNOWN_REAL_KIND(4)``, a kind spelled
        by its number, which is the number; a kind *name* left unresolved
        where it was declared is read through this unit's kind map.
        """
        while isinstance(node, f03.Parenthesis) or _signed(node):
            node = node.children[1]
        if isinstance(node, f03.Int_Literal_Constant):
            kind = self._literal_kind(str(node))
            return {None: "int32", 4: "int32", 8: "int64"}.get(kind)
        if isinstance(node, f03.Real_Literal_Constant):
            kind = self._literal_kind(str(node))
            if kind is None:
                kind = 8 if "d" in str(node).lower() else 4
            return {4: "float32", 8: "float64"}.get(kind)
        if isinstance(node, f03.Logical_Literal_Constant):
            return "bool"
        if isinstance(node, f03.Char_Literal_Constant):
            return "str"
        dtype: Any = None
        record: dict[str, Any] | None = None
        if isinstance(node, f03.Name):
            dtype = self.semantics.scalar_target_dtype(node)
            record = self.semantics.declaration(str(node))
            subprogram = self.semantics.subprogram
            if record is None and subprogram.get("result") == str(node).lower():
                # A function's result is typed on the subprogram, not as a local.
                record = (
                    {"kind": subprogram.get("result_kind")} if "result_kind" in subprogram else None
                )
            companion = self.semantics.companion_parameters.get(str(node).lower())
            if dtype is None and companion is not None:
                # A parameter a sibling module declares: its kind is that
                # module's declaration of it.
                dtype, record = companion.get("dtype"), companion
        elif isinstance(node, f03.Part_Ref) and self.semantics.is_array(str(node.children[0])):
            dtype = self.semantics.declared_dtype(node)
            record = self.semantics.declaration(str(node.children[0]))
        elif isinstance(node, f03.Data_Ref) and len(node.children) == 2:
            root, last = node.children
            if isinstance(root, f03.Name) and isinstance(last, (f03.Name, f03.Part_Ref)):
                component = last if isinstance(last, f03.Name) else last.children[0]
                record = self.semantics.component(str(root), str(component))
                dtype = record.get("dtype") if record else None
        dtype = str(dtype or "")
        if dtype in ("int32", "int64"):
            return self._declared_integer_dtype(record)
        spelled = re.fullmatch(r"UNKNOWN_REAL_KIND\((\w+)\)", dtype)
        if spelled:
            # A kind the declaring scope left unresolved: a number is itself,
            # and a name is what it names here -- a companion analysed on
            # its own does not see the kinds module its reader does
            # (SLSQP's ``one`` is ``real(wp)`` in ``slsqp_support``).
            name = spelled.group(1).lower()
            resolved = {"4": "float32", "8": "float64"}.get(name) or self.kind_map.get(name)
            return resolved if resolved in _REAL else None
        return dtype if dtype in INQUIRY_DTYPES else None

    def _declared_integer_dtype(self, record: dict[str, Any] | None) -> str | None:
        """An INTEGER declaration's dtype, from the kind it spells.

        Not the dtype the frontend typed it with: that is ``int32`` for
        every INTEGER kind it could not resolve, with no marker, so
        ``integer(kind(1_8))``, ``integer(2)`` and ``integer(1)`` all arrive
        as ``int32``. Taken at its word, ``huge(a)`` of the first answered
        2147483647 and ``ishft(a, 40)`` of 1 shifted within 32 bits to 0,
        where Fortran says 9223372036854775807 and 1099511627776. So the
        kind is read again: none, or one that is 4, is the default
        ``int32``; one that is 8 is ``int64``; anything else, and a record
        that does not say, is ``None``.
        """
        if record is None or "kind" not in record:
            return None
        kind = str(record.get("kind") or "").strip().lower()
        if not kind:
            return "int32"
        number = int(kind) if kind.isdigit() else self._kind_named(kind)
        return None if number is None else _INTEGER_KIND_DTYPES.get(number)

    def _literal_kind(self, text: str) -> int | None:
        """A literal's kind suffix as its number: ``1_8`` is 8, ``1.0_r8`` is
        what ``r8`` names. ``None`` for no suffix; a suffix nothing here can
        evaluate is 0, which no table answers for."""
        if "_" not in text:
            return None
        suffix = text.rsplit("_", 1)[1].strip().lower()
        if suffix.isdigit():
            return int(suffix)
        return self._kind_named(suffix) or 0

    def _bound_inquiry(self, name: str, items: list[Any]) -> str:
        """``LBOUND``/``UBOUND``: the bounds the subscripts are shifted by.

        The runtime used to answer 1 for every LBOUND and the vocabulary
        spelled UBOUND as the extent, which is right only on an axis based
        at one: ``real(8) :: a(0:5)`` gave ``lbound(a, 1) = 1`` and
        ``ubound(a, 1) = 6`` where Fortran says 0 and 5 (FNP-D0006). The
        bounds reported are the ones ``subscript`` shifts by -- the
        declaration's, or an ``allocate``'s -- so a loop from ``lbound`` to
        ``ubound`` indexes exactly the elements it did in the source. An
        array expression, a section, or an array this scope has no shape
        for is based at one, as Fortran's own answer for them is.

        The array is still handed to the runtime rather than folded away:
        the inquiry reads it on both sides of the read/write check, and the
        runtime needs its shape anyway -- an axis of zero extent answers 1
        and 0 whatever its declaration says.
        """
        positional = [
            i for i in items if not isinstance(i, (f03.Actual_Arg_Spec, f03.Component_Spec))
        ]
        keyword = {
            str(i.children[0]).lower(): i.children[1]
            for i in items
            if isinstance(i, (f03.Actual_Arg_Spec, f03.Component_Spec))
        }
        array = keyword.get("array", positional[0] if positional else None)
        dim = keyword.get("dim", positional[1] if len(positional) > 1 else None)
        if array is None:
            raise NoRule(f"{name} without an array")
        rendered = self.render(array)
        dimension = self.render(dim) if dim is not None else None
        origins = self._bound_origins(array)
        if origins is not None and any(o != indexing.UNIT_ORIGIN for o in origins):
            lows = [self._origin(o) for o in origins]
            lower = f"({lows[0]},)" if len(lows) == 1 else f"({', '.join(lows)})"
            spelled = "_f_lbound" if name == "lbound" else "_f_ubound"
            return f"{spelled}({rendered}, {dimension or 'None'}, {lower})"
        if name == "lbound":
            called = self.scalar_table["lbound"]
            return f"{called}({rendered}, {dimension})" if dimension else f"{called}({rendered})"
        if dimension is not None:
            return self.axis_reduction(REDUCTIONS["ubound"], rendered, dimension)
        # Without DIM the answer is a vector, one upper bound per axis;
        # ``np.size`` of a rank-2 array is the element count.
        return f"_f_ubound({rendered})"

    def _bound_origins(self, array: Any) -> list[str] | None:
        """The lower bound of each axis ``subscript`` shifts ``array`` by,
        as source text, or ``None`` where it shifts by one throughout."""
        if isinstance(array, str):
            name = array
        elif isinstance(array, f03.Name):
            name = str(array).lower()
        elif (
            isinstance(array, f03.Data_Ref)
            and len(array.children) == 2
            and isinstance(array.children[1], f03.Name)
        ):
            dims = self._component_dims(array, 1, str(array.children[1]).lower())
            return [_axis_origin(dims, axis) for axis in range(len(dims))] if dims else None
        else:
            return None
        if not self.semantics.is_array(name):
            return None
        declaration = self.semantics.declaration(name) or {}
        dims = self.allocated_bounds.get(name, declaration.get("dims"))
        if dims == CONFLICTING_BOUNDS:
            raise NoRule(
                f"module allocatable {name!r} is allocated with lower bounds that do not "
                "agree, or with one this subprogram cannot evaluate"
            )
        return [_axis_origin(dims, axis) for axis in range(len(dims))] if dims else None

    def _reshape(self, items: list[Any], argument: Any) -> str:
        """``RESHAPE(source, shape [, pad] [, order])``.

        ``np.reshape`` is RESHAPE only when the source has exactly as many
        elements as the shape asks for and neither PAD nor ORDER is given:
        a larger source is legal Fortran (the result takes its leading
        elements) and raised, and PAD and ORDER were dropped -- ``reshape(a,
        [2, 3], order=[2, 1])`` came out column by column, and a short
        source with a PAD raised (FNP-D0017, FNP-D0048). The runtime's
        ``_f_reshape`` is the standard's definition; the NumPy call stays
        where the two sizes are literals and agree, which is where it was
        right.
        """
        source, shape = argument(0, "source"), argument(1, "shape")
        if source is None or shape is None:
            raise NoRule("reshape without a source or a shape")
        pad, order = argument(2, "pad"), argument(3, "order")
        values = [a for a in items if not isinstance(a, f03.Actual_Arg_Spec)]
        wanted = _literal_product(values[1]) if len(values) > 1 else None
        if pad is None and order is None and wanted is not None:
            if wanted == self._literal_size(values[0]):
                return f"np.reshape({source}, {shape}, order='F')"
        keywords = [f"pad={pad}"] * (pad is not None) + [f"order={order}"] * (order is not None)
        return f"_f_reshape({', '.join([source, shape, *keywords])})"

    def _literal_size(self, node: Any) -> int | None:
        """How many elements a whole array has, when its declared bounds are
        integer literals, or an array constructor has, when every item is a
        scalar -- ``[1d0, 2d0, 3d0, 4d0]``, the commonest RESHAPE source,
        whose text ``np.reshape`` spelled before ``_f_reshape`` existed;
        ``None`` for anything else."""
        if isinstance(node, f03.Array_Constructor):
            listed = node.children[1]
            values = list(listed.children) if isinstance(listed, f03.Ac_Value_List) else [listed]
            try:
                scalar = all(
                    not isinstance(v, (f03.Ac_Implied_Do, f03.Ac_Spec))
                    and self.semantics.rank(v) == 0
                    for v in values
                )
            except REFUSED:
                return None
            return len(values) if scalar else None
        if not isinstance(node, f03.Name):
            return None
        name = str(node).lower()
        dims = self.allocated_bounds.get(name, (self.semantics.declaration(name) or {}).get("dims"))
        if not dims or dims == CONFLICTING_BOUNDS:
            return None
        size = 1
        for dim in dims:
            low = _integer_text(str(dim.get("lb") or "1"))
            high = _integer_text(str(dim.get("ub") or ""))
            if low is None or high is None:
                return None
            size *= max(high - low + 1, 0)
        return size

    def _conversion_kind(self, name: str, items: list[Any]) -> int | None:
        """The KIND an integer conversion asks for, as the number it is:
        ``None`` for none (the default), else 4 or 8; any other is refused."""
        node = None
        for at, item in enumerate(items):
            if isinstance(item, (f03.Actual_Arg_Spec, f03.Component_Spec)):
                if str(item.children[0]).lower() == "kind":
                    node = item.children[1]
            elif at == 1:
                node = item
        if node is None:
            return None
        value = self._kind_value(node)
        if value not in (4, 8):
            raise NoRule(
                f"{name} with KIND {node}: "
                + ("not a kind this translation can evaluate" if value is None else f"kind {value}")
                + "; only the 4- and 8-byte INTEGER kinds are spelled"
            )
        return value

    def _kind_value(self, node: Any) -> int | None:
        """A KIND expression's value, or ``None`` where this cannot tell.

        A literal is its value, a kind parameter what ``_kind_named`` reads
        it as, and ``selected_int_kind(r)`` with a literal range the kind
        gfortran gives -- 2 for ``r = 4``, which the frontend's "int32
        unless it needs int64" is not.
        """
        while isinstance(node, f03.Parenthesis):
            node = node.children[1]
        if isinstance(node, f03.Int_Literal_Constant):
            return int(str(node).split("_")[0])
        if isinstance(node, f03.Name):
            return self._kind_named(str(node).lower())
        if isinstance(node, (f03.Intrinsic_Function_Reference, f03.Part_Ref)):
            called = str(node.children[0]).lower()
            items = _items(node.children[1])
            if called == "selected_int_kind" and len(items) == 1:
                digits = self.semantics.integer_literal(items[0])
                if digits is not None:
                    return _selected_int_kind(digits)
        return None

    def _present(self, argument: str) -> str:
        """``present(x)``: a sentinel for an optional output, ``is not None``
        for everything else.

        An optional *output* cannot be spelled ``is None`` on the target side,
        because its value is always in the return tuple; the caller says
        whether it wanted it, and the callee reads that back.
        """
        name = argument.lower()
        for declared in self.semantics.subprogram["args"]:
            if declared["name"] == name and declared["optional"] and declared["intent"] == "OUT":
                return f"want_{name}"
        return f"({argument} is not None)"

    def _reduction(self, name: str, arguments: list[str], items: list[Any] | None = None) -> str:
        """A reduction, its ``dim=`` and ``mask=`` by keyword or position.

        ``dim`` is 1-based and names a dimension; NumPy's ``axis`` is 0-based
        on the same Fortran-ordered view, so ``dim = d`` is ``axis = d - 1``.
        ``mask`` selects: the unselected elements are replaced by the
        operation's identity (0 for SUM, 1 for PRODUCT) ahead of the same
        ordered fold, which keeps element order -- a boolean index would
        return them row-major; MAXVAL/MINVAL go through a shim that answers
        -HUGE/+HUGE where nothing is selected, as Fortran does. A ``kind``
        is dropped. ``sum(a, m)`` with a logical second positional is the
        ``SUM(ARRAY, MASK)`` form.
        """
        dummies = REDUCTION_DUMMIES.get(name, ())
        if not dummies:
            return f"{REDUCTIONS[name]}({', '.join(arguments)})"
        positional, keyword = _split_keywords(arguments, dummies)
        if len(positional) > len(dummies):
            raise NoRule(f"{name} with more arguments than it takes")
        array = keyword.get(dummies[0], positional[0] if positional else None)
        if array is None:
            raise NoRule(f"{name} without its {dummies[0]} argument")
        dim = keyword.get("dim", positional[1] if len(positional) > 1 else None)
        mask = keyword.get("mask", positional[2] if len(positional) > 2 else None)
        if (
            dim is not None
            and mask is None
            and "mask" in dummies
            and items is not None
            and len(positional) == 2
            and "dim" not in keyword
            and self._second_positional_is_logical(items)
        ):
            dim, mask = None, dim
        if mask is not None and "mask" not in dummies:
            raise NoRule(f"{name} with a mask= keyword it does not take")
        if mask is not None:
            return self._masked_reduction(name, array, mask, dim)
        if dim is not None:
            # Fortran's DIM is 1-based and names a dimension; an axis is 0-based.
            return self.axis_reduction(REDUCTIONS[name], array, dim)
        if name == "sum":
            # Whole-array SUM folds left to right; np.sum is pairwise and
            # rounds differently. The runtime shim accumulates in order, the
            # way DOT_PRODUCT already does and for the same reason.
            return f"_f_vsum({array})"
        return f"{REDUCTIONS[name]}({array})"

    def _second_positional_is_logical(self, items: list[Any]) -> bool:
        """``sum(a, m)``: whether the second positional actual is LOGICAL,
        which makes it the mask rather than the dimension."""
        positional = [i for i in items if not isinstance(i, f03.Actual_Arg_Spec)]
        try:
            return len(positional) > 1 and self.semantics.is_logical_or_character(positional[1])
        except Unanalyzable:
            return False

    def _masked_reduction(self, name: str, array: str, mask: str, dim: str | None) -> str:
        axis = f", axis=({dim}) - 1" if dim is not None else ""
        if name == "sum":
            return f"_f_vsum(np.where({mask}, {array}, 0){axis})"
        if name == "product":
            return f"np.prod(np.where({mask}, {array}, 1){axis})"
        if name in ("maxval", "minval"):
            return f"_f_{name}({array}, {mask}{axis})"
        raise NoRule(f"{name} with a mask")

    def axis_reduction(self, spelling: str, array: str, dimension: str) -> str:
        """A reduction that collapses the axis Fortran's DIM names."""
        return f"{spelling}({array}, axis=({dimension}) - 1)"

    def _over_arrays(self, name: str, arguments: list[str]) -> str:
        if name == "merge":
            tsource, fsource, mask = self._merge_arguments(arguments)
            return f"np.where({mask}, {tsource}, {fsource})"
        if name in ("max", "min") and len(arguments) > 2:
            # Fortran folds left: min(a, b, c) is min(min(a, b), c). Folding
            # the other way changes which NaN survives.
            folded = arguments[0]
            for argument in arguments[1:]:
                folded = f"{self.array_table[name]}({folded}, {argument})"
            return folded
        complex_spelled = self._complex_conversion(name, arguments, arrays=True)
        if complex_spelled is not None:
            return complex_spelled
        if name in ELEMENTAL_ARRAY:
            arguments = _without_kind(name, arguments)
            return f"{self.array_table[name]}({', '.join(arguments)})"
        if name in REDUCTIONS:
            return self._reduction(name, arguments)
        if name in ELEMENTAL_SCALAR:
            # An intrinsic with no vector spelling keeps its scalar one, as
            # the pipeline's rank>0 branch falls back to its scalar map.
            # Without this, ``index(letters, s(i:i))`` -- a substring actual
            # ranks as a section -- reached the subscript fallback and came
            # out ``index[letters - 1, ...]``: runnable, wrong, mechanical.
            arguments = _without_kind(name, arguments)
            if name in MAPPED_OVER_ARRAYS:
                # ``math.tan`` of an array raises, ``_f_mod`` of one calls
                # ``int`` on it (FNP-D0036): the scalar translation runs per
                # element, which keeps the libm call the reference makes.
                return f"_f_ecall({self.scalar_table[name]}, {', '.join(arguments)})"
            return f"{self.scalar_table[name]}({', '.join(arguments)})"
        raise UnknownReference(name)

    @staticmethod
    def _merge_arguments(arguments: list[str]) -> tuple[str, str, str]:
        """``merge``'s ``(tsource, fsource, mask)``, by position or keyword.

        COSP's ``merge(1, 0, mask = ...)`` reached the scalar spelling with
        its keyword intact and came out ``if (mask=(...))`` -- a file that
        did not parse. A keyword names the dummy it stands for, so the three
        are taken by name where given and by position where not; anything
        missing or unknown is refused.
        """
        positional, keyword = _split_keywords(arguments, ("tsource", "fsource", "mask"))
        taken = []
        for at, dummy in enumerate(("tsource", "fsource", "mask")):
            value = keyword.get(dummy, positional[at] if len(positional) > at else None)
            if value is None:
                raise NoRule(f"merge without its {dummy} argument")
            taken.append(value)
        if len(positional) + len(keyword) != 3:
            raise NoRule("merge with an argument it does not take")
        return taken[0], taken[1], taken[2]

    def _complex_conversion(
        self, name: str, arguments: list[str], arrays: bool = False
    ) -> str | None:
        """``cmplx`` and the real part of a complex, spelled at their kind.

        ``cmplx(x, kind = k)`` is ``np.complex128(x)`` (``np.complex64`` for
        a single kind): NumPy's scalar constructors take arrays too, where
        Python's ``complex`` -- the table's old spelling -- takes neither an
        array nor a kind. The kind is read through the unit's kind map; a
        one-part ``cmplx`` without one is the default complex, single
        precision like the default real, which no source in the corpus
        means, so it is refused rather than guessed, as is a kind the map
        does not know.

        The two-part form ``cmplx(x, y [, kind])`` -- CARMA's Mie kernels,
        COSP's optics -- is the complex whose parts are ``x`` and ``y`` at
        the kind: ``np.complex128(complex(x, y))`` for scalars, the same
        spelling the constants folder gives a two-part literal, and the
        ``_f_cmplx`` shim over arrays, which places the parts rather than
        forming ``x + 1j * y`` (that turns a ``-0.0`` part into ``+0.0`` and
        an infinite one into NaN). Without a kind the parts are rounded to
        the default complex, as the compiler rounds them; the value then
        widens on assignment exactly as it does in Fortran.

        ``real(z)`` / ``dble(z)`` of a name declared complex is its real
        part, ``np.real``, and nothing more: the part already has the
        complex's real kind, and ``np.float64`` of a complex array discards
        the imaginary part behind a warning, of a complex scalar is a
        TypeError, and of a traced value cannot lower. A conversion of
        anything not declared complex is untouched here.
        """
        if name == "cmplx":
            values = [a for a in arguments if "kind=" not in a.lower()]
            kinds = [a for a in arguments if "kind=" in a.lower()]
            if not kinds and len(values) == 3:
                values, kinds = values[:2], values[2:]
            if len(values) not in (1, 2):
                raise NoRule("cmplx with no argument or more than a kind can follow")
            if len(values) == 2:
                if kinds:
                    dtype = self._kind_dtype(kinds[0])
                    if dtype is None:
                        raise NoRule(f"cmplx: kind {kinds[0]!r} names no real kind this unit knows")
                else:
                    dtype = "float32"
                spelled = {"float64": "np.complex128", "float32": "np.complex64"}[dtype]
                if arrays:
                    return f"_f_cmplx({values[0]}, {values[1]}, {spelled})"
                return f"{spelled}(complex({values[0]}, {values[1]}))"
            if not kinds:
                raise NoRule("cmplx without a kind is the default (single) complex; say the kind")
            dtype = self._kind_dtype(kinds[0])
            if dtype is None:
                raise NoRule(f"cmplx: kind {kinds[0]!r} names no real kind this unit knows")
            return f"np.{ {'float64': 'complex128', 'float32': 'complex64'}[dtype] }({values[0]})"
        if name in ("real", "dble", "float") and arguments:
            leading = _LEADING_NAME.match(arguments[0])
            declared = self.semantics.declaration(leading.group(1)) if leading else None
            if declared is None or not str(declared.get("dtype", "")).startswith("complex"):
                return None
            return f"np.real({arguments[0]})"
        return None

    def _kind_dtype(self, text: str) -> str | None:
        """``kind=core_rknd`` / ``core_rknd`` / ``8`` -> ``float64``, or None."""
        token = text.split("=", 1)[1] if "=" in text else text
        token = token.strip().strip("()").split(".")[-1].strip().lower()
        if token.startswith("i_") and token[2:].isdigit():
            # An integer literal as this backend spells it (``I_8``).
            token = token[2:]
        if token.isdigit():
            return {"8": "float64", "4": "float32"}.get(token)
        return self.kind_map.get(token)

    def _over_scalars(self, name: str, arguments: list[str]) -> str:
        if name == "merge":
            tsource, fsource, mask = self._merge_arguments(arguments)
            # Fortran evaluates both branches. Safe as a conditional only
            # because expressions that reach here are pure.
            return f"(({tsource}) if ({mask}) else ({fsource}))"
        complex_spelled = self._complex_conversion(name, arguments)
        if complex_spelled is not None:
            return complex_spelled
        if name in ELEMENTAL_SCALAR:
            arguments = _without_kind(name, arguments)
            if self.elemental and name in ("exp", "log", "log10"):
                # An elemental body is written at scalar rank and runs over
                # arrays: math.* would reject one and np.* is an ULP off libm.
                return f"{self.array_table[name]}({', '.join(arguments)})"
            return f"{self.scalar_table[name]}({', '.join(arguments)})"
        raise UnknownReference(name)

    def _array_transform(self, name: str, items: list[Any]) -> str:
        positional, keyword = [], {}
        for item in items:
            if isinstance(item, f03.Actual_Arg_Spec):
                keyword[str(item.children[0]).lower()] = self.render(item.children[1])
            else:
                positional.append(self.render(item))

        def argument(index: int, key: str) -> str | None:
            if key in keyword:
                return keyword[key]
            return positional[index] if len(positional) > index else None

        def node(index: int, key: str) -> Any:
            """The source node ``argument`` rendered, for asking its rank."""
            for item in items:
                if isinstance(item, f03.Actual_Arg_Spec) and str(item.children[0]).lower() == key:
                    return item.children[1]
            values = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
            return values[index] if len(values) > index else None

        if name == "transpose":
            return f"np.asfortranarray({positional[0]}.T)"
        if name == "matmul":
            return f"np.matmul({positional[0]}, {positional[1]})"
        if name == "reshape":
            # ``reshape(source=..., shape=...)``: the keywords are the
            # positions' names (OPTICS_LIB's ``tabimt``); PAD and ORDER change
            # the result and have no spelling here
            source, shape = argument(0, "source"), argument(1, "shape")
            if source is None or shape is None:
                raise NoRule("reshape without a source or a shape")
            return self._reshape(items, argument)
        if name == "spread":
            source, dim, copies = argument(0, "source"), argument(1, "dim"), argument(2, "ncopies")
            if source is None or dim is None or copies is None:
                raise NoRule("spread with missing arguments")
            return f"np.repeat(np.expand_dims({source}, ({dim}) - 1), {copies}, axis=({dim}) - 1)"
        if name == "pack":
            array, mask, vector = argument(0, "array"), argument(1, "mask"), argument(2, "vector")
            if array is None or mask is None:
                raise NoRule("pack without an array or a mask")
            if vector is None and self._ranked(node(0, "array"), node(1, "mask")) == 1:
                # Boolean indexing is PACK only here: it walks the selected
                # elements in row-major order, which is array element order
                # at rank 1 alone.
                return f"({array})[({mask})]"
            # A rank-2 array packed by boolean indexing came out by rows --
            # 1 3 2 4 where Fortran packs 1 2 3 4 -- and VECTOR, which
            # sizes the result and supplies its tail, was dropped
            # (FNP-D0041, FNP-D0018). The runtime gathers column-major.
            tail = f", vector={vector}" if vector is not None else ""
            return f"_f_pack({array}, {mask}{tail})"
        if name == "unpack":
            mask, field_ = argument(1, "mask"), argument(2, "field")
            if mask is None or field_ is None:
                raise NoRule("unpack with missing arguments")
            return f"_f_unpack({positional[0]}, {mask}, {field_})"
        if name == "cshift":
            shift = argument(1, "shift")
            if shift is None:
                raise NoRule("cshift without a shift")
            dim = argument(2, "dim") or "1"
            return f"np.roll({positional[0]}, -({shift}), axis=({dim}) - 1)"
        if name == "eoshift":
            shift = argument(1, "shift")
            if shift is None:
                raise NoRule("eoshift without a shift")
            dim = argument(3, "dim") or "1"
            # EOSHIFT(ARRAY, SHIFT [, BOUNDARY, DIM]): the third argument is
            # what fills the vacated end. Dropped, ``eoshift(a, 1, -1d0)``
            # filled it with zero (FNP-D0019).
            boundary = argument(2, "boundary")
            fill = f", boundary={boundary}" if boundary is not None else ""
            return f"_f_eoshift({positional[0]}, {shift}, axis=({dim}) - 1{fill})"
        if name in ("maxloc", "minloc"):
            return self._locate(name, items, positional, keyword)
        raise NoRule(f"unhandled array transform {name!r}")

    def _ranked(self, *nodes: Any) -> int | None:
        """The one rank every node has, or ``None`` when they differ or one
        of them the semantics cannot rank."""
        try:
            ranks = {self.semantics.rank(n) for n in nodes if n is not None}
        except REFUSED:
            return None
        return ranks.pop() if len(ranks) == 1 and None not in nodes else None

    def _locate(
        self, name: str, items: list[Any], positional: list[str], keyword: dict[str, str]
    ) -> str:
        """``MAXLOC``/``MINLOC`` return 1-based positions, not 0-based ones.

        Two argument lists share the name: ``(ARRAY, DIM [, MASK, KIND,
        BACK])`` and ``(ARRAY [, MASK, KIND, BACK])``, told apart by the
        second argument's type. MASK was read as a DIM when positional and
        dropped when a keyword -- ``maxloc(a, mask=m)`` answered the whole
        array's maximum (FNP-D0020) -- and the whole-array search took
        NumPy's row-major first maximum where Fortran's is the first in
        array element order, so a rank-2 tie came out at the other element
        (FNP-D0042). The runtime's ``_f_loc`` searches column-major under
        the mask. BACK, which asks for the last extremum, is refused;
        KIND sizes the result's integers and changes no value.
        """
        values = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
        array = positional[0] if values else keyword.get("array")
        if array is None:
            raise NoRule(f"{name} without an array")
        dim, mask = keyword.get("dim"), keyword.get("mask")
        back = keyword.get("back")
        if len(values) > 1:
            if self.semantics.is_logical_or_character(values[1]):
                mask, back = positional[1], (positional[3] if len(values) > 3 else back)
            elif self.semantics.is_integer(values[1]):
                dim = positional[1]
                mask = positional[2] if len(values) > 2 else mask
                back = positional[4] if len(values) > 4 else back
            else:
                raise NoRule(f"{name}: cannot tell whether its second argument is DIM or MASK")
        if back is not None and back != "False":
            raise NoRule(f"{name} with BACK=, the last extremum rather than the first")
        find = "np.argmax" if name == "maxloc" else "np.argmin"
        extremum = "max" if name == "maxloc" else "min"
        # NumPy's search answers the first NaN, gfortran's skips them; only
        # an INTEGER array, which holds none, keeps NumPy's spelling.
        integer = bool(values) and self.semantics.is_integer(values[0])
        if dim is not None and mask is not None:
            return f"_f_loc({array}, '{extremum}', mask={mask}, dim={dim})"
        if dim is not None:
            if not integer:
                return f"_f_loc({array}, '{extremum}', dim={dim})"
            return f"({find}({array}, axis=({dim}) - 1) + 1)"
        if mask is None and integer and self._ranked(values[0]) == 1:
            # One axis: row-major and array element order are the same order.
            return f"(np.array(np.unravel_index({find}({array}), np.shape({array}))) + 1)"
        tail = f", mask={mask}" if mask is not None else ""
        return f"_f_loc({array}, '{extremum}'{tail})"

    # -- structure constructors -----------------------------------------------

    def _constructor_is_reference(self, name: str) -> bool:
        """Whether a constructor-parsed ``name(...)`` is really a reference.

        Nothing in scope claims the name as a procedure, a generic or an
        array, and either its canonical spelling is an intrinsic this
        translation maps, or the name is a procedure dummy -- declared one,
        or a scalar dummy of this subprogram used as one.
        """
        if (
            name in self.semantics.procedures
            or name in self.semantics.generics
            or name in self.semantics.companion_generics
            or self.semantics.is_array(name)
        ):
            return False
        canonical = F77_SPECIFIC_TO_GENERIC.get(name, name)
        if canonical in ELEMENTAL_SCALAR or canonical in REDUCTIONS or canonical in ARRAY_TRANSFORM:
            return True
        declared = self.semantics.declaration(name)
        return declared is not None and (
            bool(declared.get("procedure"))
            or (
                not declared.get("dims")
                and any(a["name"] == name for a in self.semantics.subprogram["args"])
            )
        )

    def _structure_constructor(self, node: Any) -> str:
        """fparser reads an ambiguous call as a constructor.

        A reference with character arguments, or one naming a generic, is
        parsed this way because it cannot be told from building a derived type
        without knowing what the name is. Resolving it here rather than in the
        parser keeps that knowledge in one place.
        """
        name = str(node.children[0]).lower()
        items = _items(node.children[1])
        if self._constructor_is_reference(name):
            # An intrinsic -- an F77 specific spelling included -- or a
            # procedure dummy parsed this way is a plain function reference,
            # and ``reference`` owns the mapping. Left here, ``datan2(0d0,
            # -one)`` was emitted verbatim: a call to a name nothing defines.
            return self.reference(node)
        arguments = self._arguments(items)

        if name in self.semantics.generics:
            name = self.semantics.dispatch(name, items)
        call = self._call(name, items, arguments)
        if call is not None:
            return call
        transform = self.function_transforms.get(name)
        if transform is not None:
            return str(transform(list(arguments)))
        external = self.externals.get(name)
        if external is not None and external.get("kind") == "function":
            return f"_ext.{name}({', '.join(arguments)})"
        if name in self.stubs:
            return self.stubs[name]
        # fparser reads an unknown `f(args)` as a constructor whenever the
        # arguments look like components -- a character actual, a keyword.
        # Nothing here defines a type of that name either, so it is a call,
        # which is what the source spelling says.
        return f"{self.names.symbol(name)}({', '.join(arguments)})"


def _is_arithmetic(operator: Any) -> bool:
    """``+ - * /`` between two operands, whose KIND is the wider one's."""
    return isinstance(operator, str) and operator in ("+", "-", "*", "/")


def _signed(node: Any) -> bool:
    """``-x`` or ``+x``: fparser's unary form, a sign and an operand."""
    children: Any = getattr(node, "children", None)
    return (
        bool(children)
        and len(children) == 2
        and isinstance(children[0], str)
        and children[0] in ("+", "-")
    )


def _axis_origin(dims: list[dict[str, Any]], axis: int) -> str:
    """One axis's declared lower bound as ``indexing.describe`` reads it."""
    lower = dims[axis].get("lb")
    return indexing.UNIT_ORIGIN if lower in (None, "", ":") else str(lower)


def _integer_text(text: str) -> int | None:
    """A declared bound that is an integer literal, as its value."""
    try:
        return int(text)
    except ValueError:
        return None


def _literal_product(node: Any) -> int | None:
    """The product of an array constructor of integer literals -- a shape
    written out, ``[2, 3]`` -- or ``None``."""
    if not isinstance(node, f03.Array_Constructor):
        return None
    values = _items(node.children[1])
    if not values or not all(isinstance(v, f03.Int_Literal_Constant) for v in values):
        return None
    product = 1
    for value in values:
        product *= int(value.children[0])
    return product


def _bound_text(node: Any) -> str | None:
    """Fortran text compared as text: case and blanks do not matter."""
    if node is None:
        return None
    return str(node).replace(" ", "").lower()


def _items(arglist: Any) -> list[Any]:
    if arglist is None:
        return []
    return list(arglist.children) if hasattr(arglist, "children") else [arglist]


POWI_TABLE: tuple[int, ...] = (
    0,
    1,
    1,
    2,
    2,
    3,
    3,
    4,
    4,
    6,
    5,
    6,
    6,
    10,
    7,
    9,  # 0 - 15
    8,
    16,
    9,
    16,
    10,
    12,
    11,
    13,
    12,
    17,
    13,
    18,
    14,
    24,
    15,
    26,  # 16 - 31
)
"""GCC's ``powi_table`` (the power-tree method), as far as the exponents this
emitter expands: ``x**n`` is ``x**(n - t[n]) * x**t[n]``, the factors shared.

What ``x**n`` with a literal integer ``n`` compiles to under gfortran at
``-O1`` and above -- the frontend expands ``n`` of -1, 0, 1 and 2 itself and
hands the rest to ``__builtin_powi``, which the middle end expands through
this table (``powi_as_mults``) whenever it optimises at all. Only ``-O0``
leaves the call to libgcc's ``__powidf2``, whose LSB-first square-and-multiply
is what ``expand_power`` used to write out: on ``x**5`` and ``x**6`` the two
chains are one to three ULP apart, and every reference this engine builds
(``-O1``) or replays (a project's ``-O2``/``-O3``) takes the table. Measured
in ``tests/test_gfortran_powi_chain.py``.
"""


def expand_power(base: str, exponent: int) -> str:
    """``x**5`` as ``((x * x) * x) * (x * x)``: GCC's power-tree chain.

    The order gfortran's own expansion uses at every optimising level
    (``POWI_TABLE``), because the point is to round the way the reference
    binary rounds. A ``pow`` call is one to two ULP away from this, which is
    enough to fail a bit-exact gate and not enough for anyone to notice by
    looking; the LSB-first chain of ``__powidf2`` is as far off from ``x**5``
    up. A negative exponent is the reciprocal of the positive power, as both
    the middle end and libgcc take it.
    """
    negative = exponent < 0
    remaining = abs(exponent)
    if remaining >= len(POWI_TABLE):
        raise NoRule(f"integer power {exponent} is beyond the expansion table")
    spelled: dict[int, str] = {1: base}

    def power(n: int) -> str:
        if n not in spelled:
            spelled[n] = f"({power(n - POWI_TABLE[n])} * {power(POWI_TABLE[n])})"
        return spelled[n]

    result = power(remaining)
    return f"(1.0 / {result})" if negative else result


def _complex_half(node: Any) -> str:
    """One component of a complex literal, kind suffix and D exponent gone."""
    return str(node).split("_")[0].replace("d", "e").replace("D", "E")
