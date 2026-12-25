"""What an expression means, without deciding how to write it down.

Migrated from the type and shape reasoning inside the source pipeline's
``Translator``, where it sat among the emitters and could only be reached by
constructing one. It answers questions about Fortran -- what rank is this, is
it integer-valued, is it a compile-time constant, which specific procedure does
this generic call dispatch to -- and every answer would be the same for a
Julia or C++ backend.

That is the test for whether something belongs here: it belongs if it cannot
produce a line of target-language source. ``dim_expr``, which looks like a
sibling, stayed with the emitter because its answer is Python text.

Every method refuses rather than guesses. ``rank`` on an unrecognised
reference raises ``Unanalyzable`` instead of assuming scalar, because scalar is
the answer that silently produces working code with the wrong broadcast. A
Transform turns the refusal into a deferred site; a Verifier turns it into a
block it will not vouch for. Neither is a failure -- an honest gap is what the
agent layer consumes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from recast.errors import RecastError
from recast.fortran._parse import f03
from recast.fortran.intrinsics import ELEMENTAL, STATE_QUERY, TRANSFORMATIONAL

_SCOPE_USE = re.compile(
    r"^\s*use\s*(?:,\s*\w+\s*)?(?:::)?\s*(\w+)\s*(?:,\s*only\s*:\s*(.*))?$", re.I
)

INTEGER_DTYPES = frozenset({"int32", "int64"})

CONCRETE_DTYPES = frozenset({"float32", "float64", "int32", "int64", "bool", "str"})
"""Dtypes settled enough to rule an overload out.

A derived type counts too -- ``DERIVED_TYPE_MARKER`` matches it -- because
``type(cartesian2D_t)`` is exactly as decided as ``float64``, and so does
COMPLEX -- ``COMPLEX_MARKER`` matches it -- because a type with no dtype here
is still a type. What is *not* here is the point: ``UNKNOWN_REAL_KIND(k)``
names a real whose kind this stage could not resolve, and an unresolved kind
must not be allowed to reject a candidate it might have matched."""

ARITHMETIC = frozenset({"+", "-", "*", "/", "**"})

F77_SPECIFIC_TO_GENERIC = {
    "datan2": "atan2",
    "dsign": "sign",
    "dmod": "mod",
    "dacos": "acos",
    "dasin": "asin",
    "dcosh": "cosh",
    "dsinh": "sinh",
    "dtanh": "tanh",
    "dtan": "tan",
    "dint": "aint",
    "dnint": "anint",
    "amax1": "max",
    "amin1": "min",
    "dmax1": "max",
    "dmin1": "min",
    "max0": "max",
    "min0": "min",
    "amax0": "max",
    "amin0": "min",
    "amod": "mod",
    "idint": "int",
    "idnint": "nint",
    "ifix": "int",
    "iabs": "abs",
    "isign": "sign",
    "idim": "dim",
    "ddim": "dim",
    "dabs": "abs",
    "dsqrt": "sqrt",
    "dsin": "sin",
    "dcos": "cos",
    "datan": "atan",
    "dlog": "log",
    "dlog10": "log10",
    "dexp": "exp",
    "alog": "log",
    "alog10": "log10",
    "dimag": "aimag",
    "dconjg": "conjg",
    "dcmplx": "cmplx",
    "cdabs": "abs",
    "zabs": "abs",
    "cabs": "abs",
}
"""F77's specific intrinsic names, and the generic each one spells.

These are alternate spellings, not separate intrinsics, so they are
canonicalised once and every later question -- integer-ness, rank, the
scalar/array split, the elemental dispatch -- is asked about the generic. A
table mapping each specific name straight to Python would answer those
questions about a name none of them know, which is how ``min0`` came out as
Python's ``min`` while ``min`` itself went through the helper that carries
Fortran's NaN semantics.
"""

INTEGER_RESULT_INTRINSICS = frozenset(
    {
        "int",
        "nint",
        "ifix",
        "idint",
        "idnint",
        "floor",
        "ceiling",
        "size",
        "len",
        "len_trim",
        "index",
        "scan",
        "verify",
        "ichar",
        "iachar",
        "count",
        "lbound",
        "ubound",
        "kind",
        "selected_real_kind",
        "selected_int_kind",
        "bit_size",
        "digits",
        "exponent",
        "radix",
        "range",
        "precision",
        "maxexponent",
        "minexponent",
        "popcnt",
        "leadz",
        "trailz",
        "storage_size",
        "shape",
    }
)
"""Intrinsics whose result is INTEGER whatever the argument was."""

INTEGER_WITH_INTEGER_ARGUMENTS = frozenset(
    {
        "abs",
        "max",
        "min",
        "sign",
        "dim",
        "mod",
        "modulo",
        "sum",
        "product",
        "maxval",
        "minval",
        "iand",
        "ior",
        "ieor",
        "ishft",
        "ishftc",
        "ibset",
        "ibclr",
        "ibits",
        "not",
        "huge",
        "tiny",
        "max0",
        "min0",
        "iabs",
        "isign",
        "idim",
    }
)
"""Intrinsics whose result is INTEGER exactly when their arguments are.

``mod`` is here rather than in the table above, which is where this
repository had it: ``mod`` of two REALs is REAL, and calling it INTEGER made
a division by it truncate.
"""

NOT_INTEGER_INTRINSICS = frozenset(
    {
        "real",
        "dble",
        "sngl",
        "float",
        "dfloat",
        "cmplx",
        "dcmplx",
        "aimag",
        "dprod",
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "erf",
        "erfc",
        "gamma",
        "log_gamma",
        "epsilon",
        "fraction",
        "spacing",
        "rrspacing",
        "nearest",
        "scale",
        "set_exponent",
    }
)
"""Intrinsics whose result is never INTEGER, whatever the arguments were:
``real(val, cvmix_r8)`` is REAL even where the kind's module is out of
sight, and CVMix's ``cvmix_put_bkgnd(varname, real(val, cvmix_r8), ...)``
picks the REAL specific by it."""

SAME_TYPE_ARGUMENTS = frozenset(
    {
        "max",
        "min",
        "mod",
        "modulo",
        "dim",
        "sign",
        "iand",
        "ior",
        "ieor",
        "max0",
        "min0",
        "isign",
        "idim",
    }
)
"""Of the above, those Fortran requires to share one type across arguments.

One provably-INTEGER argument therefore types the whole call: a sibling this
analysis cannot type cannot make the result REAL, so ``any`` is the correct
quantifier and ``all`` would lose the answer to the weakest argument.
"""
ARGUMENT_TYPED_INTRINSICS = frozenset(
    {
        "abs",
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "erf",
        "erfc",
        "erfc_scaled",
        "gamma",
        "log_gamma",
        "hypot",
        "bessel_j0",
        "bessel_j1",
        "bessel_y0",
        "bessel_y1",
        "fraction",
        "spacing",
        "rrspacing",
        "nearest",
        "scale",
        "set_exponent",
        "epsilon",
        "huge",
        "tiny",
        "max",
        "min",
        "mod",
        "modulo",
        "sign",
        "dim",
        "iand",
        "ior",
        "ieor",
        "ishft",
        "ishftc",
        "ibset",
        "ibclr",
        "ibits",
        "not",
        "sum",
        "product",
        "maxval",
        "minval",
        "transpose",
        "reshape",
        "spread",
        "cshift",
        "eoshift",
        "pack",
        "merge",
    }
)
"""Intrinsics whose value has the type and kind of their typing arguments
(``SAME_TYPE_ARGUMENTS`` and ``atan2``/``hypot``: all of them, promoted as
an operation's operands are; the rest: the first). ``abs`` of a COMPLEX is
REAL, so a complex argument types nothing here."""

ARGUMENT_TYPED_SEVERAL = frozenset({*SAME_TYPE_ARGUMENTS, "atan2", "hypot", "merge"})

FIRST_FORMALS = ("x", "a", "i", "array", "source", "matrix")
"""The keyword of the typing first argument of the rest, where it is spelled."""

LOGICAL_RESULT_INTRINSICS = frozenset(
    {
        "logical",
        "any",
        "all",
        "btest",
        "lge",
        "lgt",
        "lle",
        "llt",
        "allocated",
        "associated",
        "present",
        "is_contiguous",
        "is_iostat_end",
        "is_iostat_eor",
        "same_type_as",
        "extends_type_of",
        "isnan",
    }
)

CHARACTER_RESULT_INTRINSICS = frozenset(
    {"char", "achar", "trim", "adjustl", "adjustr", "repeat", "new_line"}
)

RELATIONAL_OPERATORS = frozenset(
    {"==", "/=", "<", "<=", ">", ">=", ".eq.", ".ne.", ".lt.", ".le.", ".gt.", ".ge."}
)

LOGICAL_OPERATORS = frozenset({".and.", ".or.", ".eqv.", ".neqv.", ".not."})

F77_SPECIFIC_DTYPES = {
    **{
        name: "float64"
        for name in (
            "datan2",
            "dsign",
            "dmod",
            "dacos",
            "dasin",
            "dcosh",
            "dsinh",
            "dtanh",
            "dtan",
            "dint",
            "dnint",
            "dmax1",
            "dmin1",
            "ddim",
            "dabs",
            "dsqrt",
            "dsin",
            "dcos",
            "datan",
            "dlog",
            "dlog10",
            "dexp",
        )
    },
    **dict.fromkeys(("max0", "min0", "idint", "idnint", "ifix", "iabs", "isign", "idim"), "int"),
    **dict.fromkeys(("amax1", "amin1", "amax0", "amin0", "amod", "alog", "alog10"), "real"),
}
"""The F77 specific intrinsics' own result types: ``dsqrt`` is DOUBLE
PRECISION whatever ``sqrt`` would make of its argument. ``int``/``real``
are the type alone (default integer, default real), the kind left open."""

DERIVED_TYPE_MARKER = re.compile(r"UNKNOWN\((?:TYPE|CLASS)\((\w+)\)\)", re.IGNORECASE)
"""How ``interface.dtype_of`` spells a type it will not reduce to a dtype.

It refuses on purpose -- a derived type has no single numeric type -- and the
name is recoverable from the refusal, which is what makes component lookup
possible without a second pass.
"""

POLYMORPHIC_MARKER = re.compile(r"UNKNOWN\(CLASS\((\w+)\)\)", re.IGNORECASE)
"""How ``interface.dtype_of`` spells a ``class(t)`` declaration: an object
whose dynamic type is ``t`` or any extension of it.

``DERIVED_TYPE_MARKER`` matches it too: the *declared* type of a
``class(t)`` object is ``t``, and every static question -- which
components it has, which binding ``obj%m`` names, which generic specific
an actual of it reaches -- is answered from ``t``'s definition, as a
compiler answers them. Only ``declared_class_of`` tells the two apart,
for the record a translation keeps of having chosen ``t``'s
implementation where an extension's could have run."""

COMPLEX_MARKER = re.compile(r"(UNKNOWN\(COMPLEX\)|complex\d+)$")
"""How ``interface.dtype_of`` spells a COMPLEX whose type is decided.

A resolved complex has a concrete dtype now -- ``complex128``/``complex64`` --
and an unresolved *kind* stays ``UNKNOWN(COMPLEX)``; both name a decided type
even when the second carries no kind. So the *type* is as decided as
``float64`` is: no actual of any real or integer kind reaches a COMPLEX dummy,
and none of any complex kind reaches a real one. Reading a complex as
undecided is what left ``sortpairs(real, real(:,:))`` ambiguous between the
real-vector and the complex-vector overload. (An ``UNKNOWN_COMPLEX_KIND(k)``
is deliberately *not* matched: its kind is unresolved, so like
``UNKNOWN_REAL_KIND(k)`` it must not reject a candidate it might have matched.)
"""


def _is_operator(node: Any, among: frozenset[str] | set[str]) -> bool:
    """Whether a child is one of these operator spellings.

    The ``isinstance`` is what makes this a function rather than an ``in``:
    fparser puts operators in the same child list as nodes, and several node
    types are unhashable, so testing membership directly raises a TypeError on
    an array constructor. Cheap to write, and it took a run over real source
    to notice.
    """
    return isinstance(node, str) and node in among


DIM_REDUCTIONS = frozenset(
    {
        "sum",
        "product",
        "maxval",
        "minval",
        "count",
        "any",
        "all",
        "norm2",
        "iall",
        "iany",
        "iparity",
        "parity",
    }
)
"""Reductions that take a DIM: rank(array) - 1 with it, scalar without."""


class Unanalyzable(RecastError):
    """This expression's meaning could not be settled without guessing."""


class AmbiguousDispatch(Unanalyzable):
    """A generic call matched none of its specifics, or more than one."""


@dataclass(frozen=True)
class BoundCall:
    """What ``obj%binding(...)`` resolves to: the module procedure that runs
    and where the object goes in its argument list.

    ``pass_index`` is the position of the passed-object dummy among the
    procedure's formals, ``None`` for a ``nopass`` binding, where the object
    is not an argument at all. ``record`` is the procedure's interface
    record when it is in scope, and ``None`` for a procedure of a module the
    caller has no record of (a stubbed one), which the caller decides on.
    ``via`` is the type the binding was found on -- the object's declared
    type or a parent of it -- and ``module`` is where the procedure lives.
    """

    name: str
    record: dict[str, Any] | None
    pass_index: int | None
    type_name: str
    via: str
    module: str


@dataclass(frozen=True)
class Designator:
    """An object whose declared type is already known and whose spelling the
    caller owns: the prefix of ``a%b%method(...)`` once a renderer has
    written ``a.b`` down. Stands where a parse node would in ``bound_call``
    and in a renderer's argument list."""

    text: str
    type_name: str

    def __str__(self) -> str:
        return self.text


@dataclass
class Semantics:
    """Type and shape questions, answered for one subprogram.

    Built from an ``interface.extract`` record rather than from a parse tree,
    so it costs nothing beyond the analysis the frontend already did.
    """

    module: dict[str, Any]
    """The whole-file record: module state, parameters, derived types."""

    subprogram: dict[str, Any]
    """The one being reasoned about: its arguments, locals and result."""

    procedures: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Name -> record for every callable in scope, including companions.

    Companion modules are merged in rather than kept apart: a call does not
    care which file its callee was declared in, and keeping two tables was how
    the original ended up with three lookups per question.
    """

    generics: dict[str, list[str]] = field(default_factory=dict)
    """Generic interfaces declared in this module."""

    companion_generics: dict[str, list[str]] = field(default_factory=dict)
    """Generic interfaces reached through a sibling translated module.

    Kept apart from the module's own only because ``rank`` treats them
    differently, and it treats them differently because the pipeline this came
    from did. See ``_reference_rank``.
    """
    types: dict[str, dict[str, Any]] = field(default_factory=dict)
    type_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Type name -> its type-bound procedure table (``interface._type_bindings``),
    this module's and the companions' alike: a type is declared once."""
    companion_state: dict[str, dict[str, Any]] = field(default_factory=dict)
    """A companion module's state, by name: the declaration a use-imported
    variable has, which is what says a ``pftcon`` is a ``pftcon_type``."""
    aliases: dict[str, Any] = field(default_factory=dict)
    """``associate (alias => selector)`` in force: alias -> selector node.
    Filled by whoever walks the construct (the renderer, the read/write
    analysis) for its body's duration; the alias has the selector's declared
    type, which is what ``alias%method(...)`` is resolved on."""
    parameters: frozenset[str] = frozenset()
    """Names that are compile-time constants, including companions'."""

    companion_parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    """A companion module's parameters, by name: the declaration a
    use-imported constant has, read by dispatch alone (``declared_dtype``).
    ``declaration`` does not consult it, so no other answer moves."""

    imported_dtypes: dict[str, str] = field(default_factory=dict)
    """Name -> dtype for constants use-imported from a module the tree
    resolved as a constants module rather than a companion. Read by dispatch
    alone, like ``companion_parameters``."""

    procedure_origins: dict[str, list[str]] = field(default_factory=dict)
    """Procedure name -> the modules that define one of that name, this
    module first. ``procedures`` holds the one a call binds to; this says
    what else the name could have meant, for a refusal to name."""

    def also_defined_in(self, name: str) -> list[str]:
        """The *other* modules defining a procedure called ``name``."""
        return list(self.procedure_origins.get(name.lower(), [])[1:])

    statement_functions: frozenset[str] = frozenset()
    """Names defined by a statement function, which is scalar by definition.

    Supplied by the caller because recognising one needs the execution part,
    which this class deliberately does not read.
    """

    def __post_init__(self) -> None:
        self._declared: dict[str, dict[str, Any]] = {}
        # Host association: an internal procedure sees its host's dummies
        # and locals after its own, before the module's.
        host = next(
            (
                s
                for s in self.module["subprograms"]
                if self.subprogram.get("host") and s["name"] == self.subprogram["host"]
            ),
            None,
        )
        host_declared = (*host["args"], *host["locals"]) if host else ()
        for entry in (
            *self.subprogram["args"],
            *self.subprogram["locals"],
            *self.subprogram["local_parameters"],
            *host_declared,
            *self.module["module_state"],
            *self.module["module_parameters"],
        ):
            self._declared.setdefault(entry["name"], entry)
        # `rank` looks in a narrower table than everything else, and only
        # because the pipeline this came from did: its shape query skipped
        # local parameters where its type and array queries did not. A
        # 16-element lookup table therefore answers "array" to `is_array` and
        # "scalar" to `rank`. Reproduced rather than resolved -- the
        # pipeline's answers are the ones a bit-exact gate has been run
        # against, and every use of such a table in the corpus is subscripted, so
        # nothing in the corpus distinguishes the two.
        local_parameters = {p["name"] for p in self.subprogram["local_parameters"]}
        self._declared_for_rank = {
            name: entry
            for name, entry in self._declared.items()
            if name not in local_parameters
            or any(a["name"] == name for a in self.subprogram["args"])
            or any(loc["name"] == name for loc in self.subprogram["locals"])
        }

    # -- declarations ---------------------------------------------------------

    def declaration(self, name: str) -> dict[str, Any] | None:
        """The nearest declaration of ``name``, innermost scope first.

        A local shadows module state, which is how Fortran scoping works and
        the reason this is a single ordered lookup rather than a search.
        """
        found = self._declared.get(name.lower())
        if found is not None:
            return found
        # A function's result variable shadows a use-imported variable of the
        # same name: MFC's ``function f_isentrope_exponent(gamma) result(n)``
        # is real, whatever m_global_parameters' integer ``n`` is.
        is_result = (
            self.subprogram.get("kind") == "function"
            and self.subprogram.get("result") == name.lower()
        )
        if name.lower() in self.companion_state and not is_result:
            return self.companion_state[name.lower()]
        if is_result and (
            self.subprogram.get("result_dims") or name.lower() in self.companion_state
        ):
            return {
                "name": name.lower(),
                "dtype": self.subprogram.get("result_dtype"),
                "dims": self.subprogram.get("result_dims") or [],
                "intent": "OUT",
                "optional": False,
            }
        return None

    def is_array(self, name: str) -> bool:
        declared = self.declaration(name)
        return bool(declared and declared.get("dims"))

    def derived_type_of(self, name: str) -> str | None:
        """The derived type ``name`` was declared with, if it has one."""
        lowered = name.lower()
        if self.subprogram.get("kind") == "function" and lowered == self.subprogram.get("result"):
            dtype = self.subprogram.get("result_dtype")
        else:
            declared = self.declaration(lowered)
            dtype = declared.get("dtype") if declared else None
        match = DERIVED_TYPE_MARKER.match(str(dtype or ""))
        return match.group(1).lower() if match else None

    def component(self, root: str, name: str) -> dict[str, Any] | None:
        """``b % q`` -> the record for ``q``, if ``b``'s type is known here."""
        type_name = self.derived_type_of(root)
        if type_name is None:
            return None
        return self.types.get(type_name, {}).get(name.lower())

    # -- type-bound procedures ------------------------------------------------

    def static_type(self, node: Any) -> str | None:
        """The declared derived type of an object designator: a name, an
        element of an array of the type (``states(id)``), or a component
        chain (``this%pop``), followed link by link through the type
        definitions. ``None`` where any link is out of sight."""
        if isinstance(node, Designator):
            return node.type_name.lower()
        if isinstance(node, f03.Name):
            aliased = self.aliases.get(str(node).lower())
            if aliased is not None:
                return self.static_type(aliased)
            return self.derived_type_of(str(node))
        if isinstance(node, f03.Part_Ref):
            aliased = self.aliases.get(str(node.children[0]).lower())
            if aliased is not None:
                # An element of an aliased array of the type.
                return self.static_type(aliased)
            return self.derived_type_of(str(node.children[0]))
        if isinstance(node, f03.Data_Ref):
            return self.chain_type(list(node.children))
        return None

    def declared_class_of(self, node: Any) -> str | None:
        """The type name a ``class(t)`` declaration gives an object, or
        ``None`` for a ``type(t)`` one (or an object with no declaration
        here): whether a binding on it was a *choice* -- the declared
        type's implementation, where an extension's could have run -- or
        the only one there is."""
        if isinstance(node, Designator):
            return None
        root = node
        if isinstance(node, f03.Data_Ref):
            # The class-ness of a chain is its last link's, read from the
            # component's declaration in its type.
            record = self._dataref_component(node)
            dtype = str((record or {}).get("dtype") or "")
            match = POLYMORPHIC_MARKER.match(dtype)
            return match.group(1).lower() if match else None
        if isinstance(node, f03.Part_Ref):
            root = node.children[0]
        if not isinstance(root, f03.Name):
            return None
        aliased = self.aliases.get(str(root).lower())
        if aliased is not None:
            return self.declared_class_of(aliased)
        declared = self.declaration(str(root))
        match = POLYMORPHIC_MARKER.match(str((declared or {}).get("dtype") or ""))
        return match.group(1).lower() if match else None

    def chain_type(self, parts: list[Any]) -> str | None:
        """The type at the end of ``parts[0] % parts[1] % ...``."""
        if not parts:
            return None
        type_name = self.static_type(parts[0])
        for part in parts[1:]:
            if type_name is None:
                return None
            if isinstance(part, f03.Name):
                component = str(part).lower()
            elif isinstance(part, f03.Part_Ref):
                component = str(part.children[0]).lower()
            else:
                return None
            record = self.component_of(type_name, component)
            if record is None:
                return None
            match = DERIVED_TYPE_MARKER.match(str(record.get("dtype") or ""))
            type_name = match.group(1).lower() if match else None
        return type_name

    def component_of(self, type_name: str, component: str) -> dict[str, Any] | None:
        """``component``'s record on ``type_name`` or on the nearest parent
        that declares it: an extension inherits its parent's components."""
        for owner in self._ancestry(type_name):
            record: dict[str, Any] | None = self.types.get(owner, {}).get(component)
            if record is not None:
                return record
        return None

    def is_procedure_component(self, type_name: str, name: str) -> bool:
        """Whether ``name`` on ``type_name`` can only be a procedure component:
        every type in the ancestry is on record, and none has it as data or
        as a binding."""
        return (
            all(owner in self.types for owner in self._ancestry(type_name))
            and self.component_of(type_name, name) is None
            and self.binding_of(type_name, name) is None
        )

    def _ancestry(self, type_name: str) -> list[str]:
        """``type_name`` and its parents, nearest first, cycles cut."""
        chain: list[str] = []
        current: str | None = type_name.lower()
        while current is not None and current not in chain:
            chain.append(current)
            current = (self.type_bindings.get(current) or {}).get("extends")
        return chain

    def binding_of(self, type_name: str, name: str) -> tuple[str, dict[str, Any]] | None:
        """The binding ``name`` an object of ``type_name`` carries, and the
        type it was found on -- its own or the nearest parent's, since an
        extension inherits (and may override) its parent's bindings."""
        for owner in self._ancestry(type_name):
            entry = (self.type_bindings.get(owner) or {}).get("bindings", {}).get(name.lower())
            if entry is not None:
                return owner, entry
        return None

    def bound_call(self, obj: Any, method: str, actuals: list[Any]) -> BoundCall:
        """Resolve ``obj%method(actuals)`` to the procedure it names.

        The object's *declared* type decides -- for a ``class(t)`` object
        that is ``t``, the choice a compiler makes when no extension
        overrides the binding -- and the binding is looked up on that type
        and its parents. A specific binding names its procedure outright; a
        generic one is dispatched over its specifics the way a generic
        interface is, with the object standing at the passed-object dummy's
        position. Refuses on an object of unknown type, a binding the type
        does not carry, a ``deferred`` binding (an abstract interface names
        no procedure), and an ambiguous generic.
        """
        type_name = self.static_type(obj)
        if type_name is None:
            raise Unanalyzable(
                f"type-bound call {obj}%{method}: the object's type is not declared here"
            )
        found = self.binding_of(type_name, method)
        if found is None:
            raise Unanalyzable(
                f"type-bound call {obj}%{method}: type {type_name!r} carries no binding {method!r}"
                + (
                    ""
                    if type_name in self.type_bindings
                    else " (its type definition is out of sight)"
                )
            )
        via, entry = found
        module = str(self.type_bindings[via]["module"])
        if "generic" in entry:
            specifics = [self.binding_of(via, specific) for specific in entry["generic"]]
            candidates = [
                self._specific_binding(obj, method, s[1], via, module)
                for s in specifics
                if s is not None and "generic" not in s[1]
            ]
            matches = [
                c
                for c in candidates
                if c.record is not None and self._matches_bound(c, obj, actuals)
            ]
            if len(matches) == 1:
                return matches[0]
            raise AmbiguousDispatch(
                f"type-bound generic {obj}%{method}: "
                + (f"ambiguous between {[m.name for m in matches]}" if matches else "no match")
            )
        return self._specific_binding(obj, method, entry, via, module)

    def _specific_binding(
        self, obj: Any, method: str, entry: dict[str, Any], via: str, module: str
    ) -> BoundCall:
        if entry.get("deferred"):
            raise Unanalyzable(
                f"type-bound call {obj}%{method}: deferred binding, the procedure is "
                "chosen by the object's dynamic type"
            )
        name = str(entry["procedure"])
        record = self.procedures.get(name)
        pass_index: int | None
        if entry.get("nopass"):
            pass_index = None
        elif record is None:
            pass_index = 0
        elif entry.get("pass"):
            names = [a["name"].lower() for a in record["args"]]
            if entry["pass"] not in names:
                raise Unanalyzable(
                    f"type-bound call {obj}%{method}: pass({entry['pass']}) names no dummy "
                    f"of {name}"
                )
            pass_index = names.index(entry["pass"])
        else:
            pass_index = 0
        return BoundCall(
            name=name,
            record=record,
            pass_index=pass_index,
            type_name=self.static_type(obj) or via,
            via=via,
            module=module,
        )

    def _matches_bound(self, call: BoundCall, obj: Any, actuals: list[Any]) -> bool:
        """Whether the actuals of ``obj%generic(actuals)`` fit one specific:
        the object fills the passed-object dummy, the actuals the rest."""
        assert call.record is not None
        positional = [
            a for a in actuals if not isinstance(a, (f03.Actual_Arg_Spec, f03.Component_Spec))
        ]
        keyword = {
            str(a.children[0]).lower(): a.children[1]
            for a in actuals
            if isinstance(a, (f03.Actual_Arg_Spec, f03.Component_Spec))
        }
        return self._matches(call.record, positional, keyword, passed=(call.pass_index, obj))

    # -- shape ----------------------------------------------------------------

    def rank_declared(self, node: Any) -> bool:
        """Whether ``rank`` of this name is a fact of a declaration this
        analysis saw, rather than the 0 it returns for a name it has no
        declaration for."""
        return str(node).lower() in self._declared_for_rank

    def rank(self, node: Any) -> int:
        """Rank of an expression; 0 is scalar.

        Refuses on anything it cannot settle. Guessing scalar here is how a
        translation compiles, runs, and broadcasts one element where the
        Fortran operated on a whole array.
        """
        if isinstance(
            node,
            (
                f03.Real_Literal_Constant,
                f03.Int_Literal_Constant,
                f03.Char_Literal_Constant,
                f03.Logical_Literal_Constant,
            ),
        ):
            return 0
        if isinstance(node, f03.Name):
            declared = self._declared_for_rank.get(str(node).lower())
            return len(declared["dims"]) if declared and declared.get("dims") else 0
        if isinstance(node, f03.Parenthesis):
            return self.rank(node.children[1])
        if isinstance(node, (f03.Part_Ref, f03.Intrinsic_Function_Reference)):
            return self._reference_rank(node)
        if isinstance(node, f03.Array_Constructor):
            return 1
        if isinstance(node, f03.Structure_Constructor):
            return 0  # looks like a call, constructs one value
        if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            return self.rank(node.children[1])
        if isinstance(node, f03.Data_Ref):
            return self._dataref_rank(node)
        children = getattr(node, "children", None)
        if children and len(children) == 2 and isinstance(children[0], str):
            return self.rank(children[1])
        if children and len(children) == 3 and isinstance(children[1], str):
            return max(self.rank(children[0]), self.rank(children[2]))
        if isinstance(node, f03.And_Operand):
            return self.rank(node.children[1])
        raise Unanalyzable(f"rank of {type(node).__name__}")

    def dummy_procedure(self, name: str) -> dict[str, Any] | None:
        """The interface a dummy procedure argument was declared with.

        ``procedure(func) :: fcn`` makes ``fcn`` an argument whose value is
        something to call, and the abstract interface ``func`` is the only
        statement of what calling it means. ``None`` for a name that is not a
        dummy procedure of this subprogram, and for one whose declaration
        names no interface -- there is nothing to bind actuals against, and
        guessing is how an OUT argument silently becomes an IN one.
        """
        argument = next(
            (
                a
                for a in self.subprogram["args"]
                if a["name"] == name and a.get("procedure") and a.get("interface")
            ),
            None,
        )
        if argument is None:
            return None
        interfaces: dict[str, dict[str, Any]] = self.module.get("interfaces") or {}
        return interfaces.get(str(argument["interface"]))

    def _arguments(self, node: Any) -> list[Any]:
        if node.children[1] is None:
            return []
        args = node.children[1]
        return list(args.children) if hasattr(args, "children") else [args]

    def _reference_rank(self, node: Any) -> int:
        """A ``name(...)`` is a slice, an intrinsic, or a call, in that order."""
        name = str(node.children[0]).lower()
        items = self._arguments(node)

        if self.is_array(name):
            # Subscripting drops a rank per scalar index; a triplet keeps one.
            return sum(1 for s in items if isinstance(s, f03.Subscript_Triplet))
        if name in self.statement_functions:
            return 0
        if name in self.procedures:
            return self._call_rank(self.procedures[name], items)
        if name in self.companion_generics or name in self.generics:
            # The overload decides: CLUBB's ``sat_mixrat_liq_api( ...,
            # thlm2T_in_K_api( nzt, ngrdcol, thlm, exner, rcm ), ... )`` is
            # an actual whose rank is the inner generic's 2-D specific's
            # result rank, and the outer generic's dispatch needs it.
            try:
                specific = self.dispatch(name, items)
            except AmbiguousDispatch:
                return 0
            record = self.procedures.get(specific)
            return self._call_rank(record, items) if record is not None else 0
        if name in DIM_REDUCTIONS:
            return self._reduction_rank(name, items)
        if name in TRANSFORMATIONAL or name in STATE_QUERY - {"merge"}:
            return 0
        if name in ELEMENTAL or name == "merge":
            return self._broadcast_rank(items)
        # No declaration, no procedure, no intrinsic: a variable this file
        # use-imports without the dimensions, read as a subscript wherever it
        # appears. Its rank is then what the subscripts leave -- one per
        # triplet, none for a scalar index.
        return sum(1 for s in items if isinstance(s, f03.Subscript_Triplet))

    def _reduction_rank(self, name: str, items: list[Any]) -> int:
        """A reduction is scalar, but with DIM it keeps every other dimension
        of its array: ``count(cloudMask, dim = 2)`` over a rank-2 mask is
        rank 1 (COSP2's modis_column divides by ``max(1, count(cloudMask,
        dim = 2))``, an elemental MAX over that array). DIM is the keyword, or
        a second positional that is not the logical MASK."""
        positional = [a for a in items if not isinstance(a, f03.Actual_Arg_Spec)]
        keywords = {
            str(a.children[0]).lower(): a.children[1]
            for a in items
            if isinstance(a, f03.Actual_Arg_Spec)
        }
        array = keywords.get("mask" if name in ("count", "any", "all") else "array")
        if array is None and positional:
            array = positional[0]
        dim = "dim" in keywords or (
            len(positional) > 1 and not self.is_logical_or_character(positional[1])
        )
        if array is None or not dim:
            return 0
        return max(self.rank(array) - 1, 0)

    def _call_rank(self, record: dict[str, Any], items: list[Any]) -> int:
        """An ELEMENTAL function broadcasts; anything else returns its result
        -- an array where the result is declared with dimensions."""
        if any("ELEMENTAL" in str(p).upper() for p in (record.get("prefixes") or [])):
            return self._broadcast_rank(items)
        return len(record.get("result_dims") or [])

    def _broadcast_rank(self, items: list[Any]) -> int:
        return max(
            (self.rank(a) for a in items if not isinstance(a, f03.Actual_Arg_Spec)), default=0
        )

    def _dataref_rank(self, node: Any) -> int:
        # A section of an array of records followed by a component
        # (``a(:)%c``, ``a(i:j)%c%d(2)``) is an array of the section's rank:
        # Fortran allows one part of nonzero rank in a chain, wherever it is.
        ranked = 0
        for part in node.children:
            if isinstance(part, f03.Part_Ref) and part.children[1] is not None:
                items = getattr(part.children[1], "children", None) or [part.children[1]]
                ranked += sum(1 for s in items if isinstance(s, f03.Subscript_Triplet))
            elif isinstance(part, f03.Data_Ref):
                ranked += self._dataref_rank(part)
        # A bare last component: its declared shape is in the type, which this
        # answer does not consult. Scalar is the assumption, and an array
        # component used in a scalar context fails loudly rather than quietly.
        return ranked

    # -- type -----------------------------------------------------------------

    def is_integer(self, node: Any) -> bool:
        """Whether an expression is integer-valued.

        Drives the one rule where getting the type wrong changes arithmetic
        rather than just spelling: Fortran's ``/`` between two integers
        truncates. Answering False when unsure keeps real division, which is
        the direction that stays visible.
        """
        if isinstance(node, f03.Int_Literal_Constant):
            return True
        if isinstance(
            node,
            (
                f03.Real_Literal_Constant,
                f03.Char_Literal_Constant,
                f03.Logical_Literal_Constant,
            ),
        ):
            return False
        if isinstance(node, f03.Name):
            declared = self.declaration(str(node))
            if declared is not None:
                return declared.get("dtype") in INTEGER_DTYPES
            if self.subprogram.get("result") == str(node).lower():
                # A scalar result has no declaration record -- ``declaration``
                # synthesises one only for an array result, whose shape it
                # needs -- so the result name would otherwise answer False in
                # its own function.
                return self.subprogram.get("result_dtype") in INTEGER_DTYPES
            return False
        if isinstance(node, f03.Parenthesis):
            return self.is_integer(node.children[1])
        if isinstance(node, f03.Data_Ref):
            component = self._dataref_component(node)
            return component is not None and component.get("dtype") in INTEGER_DTYPES
        if isinstance(
            node,
            (
                f03.Part_Ref,
                f03.Intrinsic_Function_Reference,
                f03.Function_Reference,
                f03.Structure_Constructor,
            ),
        ):
            # fparser spells an unknown zero-or-keyword-argument call as a
            # Structure_Constructor, so a call can arrive under any of these.
            name = str(node.children[0]).lower()
            if self.is_array(name):
                # Subscripted array: an element or a section, typed by the
                # array, not by whatever intrinsic shares its name.
                declared = self.declaration(name)
                return declared is not None and declared.get("dtype") in INTEGER_DTYPES
            if name in INTEGER_RESULT_INTRINSICS:
                return True
            if name in INTEGER_WITH_INTEGER_ARGUMENTS:
                return self._arguments_are_integer(name, self._arguments(node))
            if name in self.statement_functions:
                # Its type lives in the execution part, which this class does
                # not read. Unsure answers False.
                return False
            record = self.procedures.get(name)
            return record is not None and record.get("result_dtype") in INTEGER_DTYPES
        children = getattr(node, "children", None)
        if children and len(children) == 2 and isinstance(children[0], str):
            return self.is_integer(children[1])
        if children and len(children) == 3 and _is_operator(children[1], ARITHMETIC):
            return self.is_integer(children[0]) and self.is_integer(children[2])
        return False

    def is_complex(self, node: Any) -> bool:
        """Whether an expression is complex-valued (of any kind).

        Drives complex division, which the compiler expands its own way
        (``_f_cdiv``). Answering False when unsure keeps the operator as it
        was."""
        if isinstance(node, f03.Complex_Literal_Constant):
            return True
        if isinstance(node, f03.Name):
            declared = self.declaration(str(node))
            if declared is not None:
                return str(declared.get("dtype") or "").startswith("complex")
            if self.subprogram.get("result") == str(node).lower():
                return str(self.subprogram.get("result_dtype") or "").startswith("complex")
            return False
        if isinstance(node, f03.Parenthesis):
            return self.is_complex(node.children[1])
        if isinstance(node, f03.Data_Ref):
            component = self._dataref_component(node)
            return component is not None and str(component.get("dtype") or "").startswith("complex")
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
            if self.is_array(name):
                declared = self.declaration(name)
                return declared is not None and str(declared.get("dtype") or "").startswith(
                    "complex"
                )
            if name in ("cmplx", "dcmplx", "conjg", "dconjg"):
                return True
            if name in ("sin", "cos", "tan", "exp", "log", "sqrt", "sinh", "cosh", "tanh"):
                # an elemental intrinsic keeps its argument's type
                # (``1 / exp(ci * x)`` is a complex quotient)
                listed = node.children[1]
                actuals = (
                    listed.children if isinstance(listed, f03.Actual_Arg_Spec_List) else [listed]
                )
                return isinstance(node, f03.Intrinsic_Function_Reference) and any(
                    self.is_complex(a) for a in actuals if not isinstance(a, f03.Actual_Arg_Spec)
                )
            record = self.procedures.get(name)
            return record is not None and str(record.get("result_dtype") or "").startswith(
                "complex"
            )
        children = getattr(node, "children", None)
        if children and len(children) == 2 and isinstance(children[0], str):
            return self.is_complex(children[1])
        if children and len(children) == 3 and _is_operator(children[1], ARITHMETIC):
            return self.is_complex(children[0]) or self.is_complex(children[2])
        return False

    def canonical_intrinsic(self, name: str) -> str:
        """An F77 specific intrinsic name, as its generic.

        Only when nothing in scope claims the name as a callable or an array:
        a subprogram, a companion procedure, a procedure dummy or an array
        declaration means ``dsign`` is that entity, and Fortran lets a program
        declare one. A plain scalar declaration does not claim it -- that is
        the F77 typing of an intrinsic, which declares no variable.
        """
        lowered = name.lower()
        if lowered not in F77_SPECIFIC_TO_GENERIC:
            return lowered
        if lowered in self.procedures:
            return lowered
        declared = self.declaration(lowered)
        if declared is not None and (declared.get("procedure") or declared.get("dims")):
            return lowered
        return F77_SPECIFIC_TO_GENERIC[lowered]

    def _typing_arguments(self, name: str, items: list[Any]) -> list[Any]:
        """The actuals of an argument-typed intrinsic that carry its type."""
        values = [
            argument.children[1]
            if isinstance(argument, (f03.Actual_Arg_Spec, f03.Component_Spec))
            else argument
            for argument in items
        ]
        if name in ("sum", "product", "maxval", "minval"):
            # DIM and MASK follow the array and say nothing about its type.
            return values[:1]
        return values

    def _arguments_are_integer(self, name: str, items: list[Any]) -> bool:
        """Whether an argument-typed intrinsic call is INTEGER here."""
        values = self._typing_arguments(name, items)
        if name in SAME_TYPE_ARGUMENTS and len(values) > 1:
            return any(self.is_integer(value) for value in values)
        return bool(values) and all(self.is_integer(value) for value in values)

    def _arguments_integral_or_unknown(self, name: str, items: list[Any]) -> bool | None:
        """``_arguments_are_integer`` for dispatch: unsure stays ``None``."""
        answers = [self._integral_or_unknown(v) for v in self._typing_arguments(name, items)]
        if not answers:
            return None
        if name in SAME_TYPE_ARGUMENTS and len(answers) > 1:
            return _any_integral(answers)
        return _all_integral(answers)

    def _dataref_component(self, node: Any) -> dict[str, Any] | None:
        """``root%comp``, ``root(i)%comp``, ``root%comp(i)`` and any longer
        chain (``model%geometry%thck``) -> the last component's record.

        Each link is followed through the type definition of the one before
        it: the root's declared type names the first component's record,
        that record's dtype names the next type, and so on. A link whose
        type is out of sight ends the chain with ``None``.
        """
        if len(node.children) < 2:
            return None

        def part_name(part: Any) -> str | None:
            if isinstance(part, f03.Name):
                return str(part)
            if isinstance(part, f03.Part_Ref):
                return str(part.children[0])
            return None

        root_name = part_name(node.children[0])
        if root_name is None:
            return None
        type_name = self.derived_type_of(root_name)
        record: dict[str, Any] | None = None
        for part in node.children[1:]:
            component = part_name(part)
            if type_name is None or component is None:
                return None
            record = self.types.get(type_name, {}).get(component.lower())
            if record is None:
                return None
            match = DERIVED_TYPE_MARKER.match(str(record.get("dtype") or ""))
            type_name = match.group(1).lower() if match else None
        return record

    def _component_rank(self, node: Any) -> int | None:
        """The rank of ``a%b%c`` read from ``c``'s declaration in its type,
        less one per scalar subscript on the last part; ``None`` when the
        type is out of sight. Dispatch's answer, not ``rank``'s: ``rank``
        keeps its scalar assumption for a bare component, and this reads
        the declared shape only where a specific has to be chosen by it.
        """
        record = self._dataref_component(node)
        if record is None:
            return None
        declared = len(record["dims"]) if record.get("dims") else 0
        last = node.children[-1]
        if isinstance(last, f03.Part_Ref):
            items = last.children[1].children if last.children[1] is not None else []
            return sum(1 for s in items if isinstance(s, f03.Subscript_Triplet))
        return declared

    def is_scalar_integer_target(self, node: Any) -> bool:
        """Whether an assignment target is an INTEGER *scalar*.

        Fortran converts on assignment, so a REAL expression stored into an
        INTEGER truncates toward zero. Only scalars are asked about: an
        integer array element or section is stored through numpy, which
        truncates on store by itself, and wrapping those would change the
        emitted text without changing what it computes.
        """
        if isinstance(node, f03.Name):
            name = str(node).lower()
            declared = self.declaration(name)
            if declared is not None:
                return not declared.get("dims") and declared.get("dtype") in INTEGER_DTYPES
            if self.subprogram.get("result") == name and not self.subprogram.get("result_dims"):
                return self.subprogram.get("result_dtype") in INTEGER_DTYPES
            return False
        if isinstance(node, f03.Data_Ref) and isinstance(node.children[-1], f03.Name):
            component = self._dataref_component(node)
            return (
                component is not None
                and not component.get("dims")
                and component.get("dtype") in INTEGER_DTYPES
            )
        return False

    def scalar_target_dtype(self, node: Any) -> str | None:
        """The declared dtype of the scalar ``is_scalar_integer_target``
        answered for, or ``None`` where it had no declaration to read.

        The conversion on assignment is into the *target's* kind: a REAL
        stored into an ``integer(8)`` holds values an ``integer`` does not,
        and converting it as a default integer saturates it at the int32
        edge (FNP-D0005)."""
        if isinstance(node, f03.Name):
            name = str(node).lower()
            declared = self.declaration(name)
            if declared is not None:
                return declared.get("dtype")
            if self.subprogram.get("result") == name:
                return self.subprogram.get("result_dtype")
            return None
        if isinstance(node, f03.Data_Ref):
            component = self._dataref_component(node)
            return component.get("dtype") if component is not None else None
        return None

    def is_logical_or_character(self, node: Any) -> bool:
        """Whether an expression is LOGICAL or CHARACTER valued.

        Neither converts to INTEGER on assignment, so neither takes the
        truncation the integer-assignment rule applies.
        """
        if isinstance(node, (f03.Logical_Literal_Constant, f03.Char_Literal_Constant)):
            return True
        if isinstance(node, (f03.Name, f03.Part_Ref)):
            # a logical array's section (``box_cloudy2(1:ncol)``) as well
            name = node if isinstance(node, f03.Name) else node.children[0]
            declared = self.declaration(str(name))
            return declared is not None and declared.get("dtype") in ("bool", "str")
        children = getattr(node, "children", None)
        if (
            children
            and len(children) == 3
            and isinstance(children[1], str)
            # the parser spells the dotted operators upper case (``.AND.``):
            # ``sum(x, a .and. b > t)`` is SUM(ARRAY, MASK)
            and children[1].lower()
            in (
                ".and.",
                ".or.",
                ".eqv.",
                ".neqv.",
                "==",
                "/=",
                "<",
                "<=",
                ">",
                ">=",
                ".eq.",
                ".ne.",
                ".lt.",
                ".le.",
                ".gt.",
                ".ge.",
                "//",
            )
        ):
            return True
        return isinstance(node, f03.And_Operand)

    def is_character(self, node: Any) -> bool:
        if isinstance(node, f03.Char_Literal_Constant):
            return True
        if isinstance(node, f03.Name):
            declared = self.declaration(str(node))
            return declared is not None and declared.get("dtype") == "str"
        return False

    def is_constant(self, node: Any) -> bool:
        """Whether an expression is fixed at compile time.

        Literals and named parameters over ``+ - * / **``. It matters because a
        compiler evaluates an intrinsic over such an expression while
        compiling, at a precision no run-time library reproduces.
        """
        if isinstance(node, (f03.Real_Literal_Constant, f03.Int_Literal_Constant)):
            return True
        if isinstance(node, f03.Name):
            return str(node).lower() in self.parameters
        if isinstance(node, f03.Parenthesis):
            return self.is_constant(node.children[1])
        children = getattr(node, "children", None)
        if children and len(children) == 2 and _is_operator(children[0], {"+", "-"}):
            return self.is_constant(children[1])
        if children and len(children) == 3 and _is_operator(children[1], ARITHMETIC):
            return self.is_constant(children[0]) and self.is_constant(children[2])
        return False

    def integer_literal(self, node: Any) -> int | None:
        """The value of an integer literal, through parens and a sign.

        ``None`` for anything else. Used where a literal exponent changes how
        the expression is lowered, so a wrong answer would change arithmetic
        and a missing one only forgoes a rewrite.
        """
        if isinstance(node, f03.Int_Literal_Constant):
            return int(node.children[0])
        if isinstance(node, f03.Parenthesis):
            return self.integer_literal(node.children[1])
        children = getattr(node, "children", None)
        if children and len(children) == 2 and str(children[0]) in ("+", "-"):
            value = self.integer_literal(children[1])
            if value is not None:
                return -value if str(children[0]) == "-" else value
        return None

    def integral_real_literal(self, node: Any) -> int | None:
        """The whole-number value of a *real* literal, through parens and a sign.

        ``None`` for a real literal that is not a whole number, and for
        anything that is not a real literal. ``x**2._r8`` is a real power in
        the source and a multiplication in the object code, because a compiler
        folds the powers it can fold exactly; which of them it folds is the
        emitter's business, and this only reads the value.
        """
        if isinstance(node, f03.Real_Literal_Constant):
            text = str(node).split("_")[0].replace("d", "e").replace("D", "E")
            try:
                value = float(text)
            except ValueError:
                return None
            return int(value) if value.is_integer() else None
        if isinstance(node, f03.Parenthesis):
            return self.integral_real_literal(node.children[1])
        children = getattr(node, "children", None)
        if children and len(children) == 2 and str(children[0]) in ("+", "-"):
            inner = self.integral_real_literal(children[1])
            if inner is not None:
                return -inner if str(children[0]) == "-" else inner
        return None

    def integral_real_parameter(self, node: Any) -> int | None:
        """The whole-number value of a named *real* PARAMETER, read off its
        initialization (``real(dp), parameter :: Two = 2.0d0``).

        The compiler substitutes a named constant before it folds, so
        ``lam**Two`` is ``lam**2.0d0`` to it. ``None`` for anything else: a
        variable (an initialized local is SAVEd, not constant), a parameter
        that is not real or not a whole number, or one whose initialization
        is not a single real literal.
        """
        if isinstance(node, f03.Parenthesis):
            return self.integral_real_parameter(node.children[1])
        if not isinstance(node, f03.Name):
            return None
        name = str(node).lower()
        declared = self.declaration(name)
        parameters = (*self.subprogram["local_parameters"], *self.module["module_parameters"])
        if declared is None or not any(p is declared for p in parameters):
            return None
        if str(declared.get("dtype")) not in ("float64", "float32"):
            return None
        text = str(declared.get("init_expr") or "").strip()
        if not re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?(_\w+)?", text):
            return None
        value = float(text.split("_")[0].replace("d", "e").replace("D", "E"))
        return int(value) if value.is_integer() else None

    # -- dispatch -------------------------------------------------------------

    def dispatch(self, name: str, actuals: list[Any]) -> str:
        """Which specific procedure a generic call resolves to.

        Matched on the two axes the corpus's generics overload along: the rank of each
        actual, and whether a scalar one is integer. Exactly one match is an
        answer; none or several raises.

        There were two implementations of this, and they disagreed -- this one
        refuses, and the read/write analysis scored the candidates and took the
        best. They agreed on the thirty translated modules only because all
        three of their generic call sites match cleanly. Refusing is the right
        half of that disagreement to keep: an overload picked wrongly changes
        which arguments are written, and nothing downstream re-checks it.
        """
        candidates = self.generics.get(name) or self.companion_generics.get(name)
        if not candidates:
            raise AmbiguousDispatch(f"{name!r} is not a generic interface here")
        if len(candidates) == 1 and self.procedures.get(candidates[0]) is not None:
            # One specific behind the interface: there is nothing to choose,
            # and the argument matching below can only take it away -- an
            # actual whose rank this stage cannot tell would refuse a call
            # the compiler resolves without looking.
            return candidates[0]

        positional = [
            a for a in actuals if not isinstance(a, (f03.Actual_Arg_Spec, f03.Component_Spec))
        ]
        keyword = {
            str(a.children[0]).lower(): a.children[1]
            for a in actuals
            if isinstance(a, (f03.Actual_Arg_Spec, f03.Component_Spec))
        }
        matches = [
            specific
            for specific in candidates
            if (record := self.procedures.get(specific)) is not None
            and self._matches(record, positional, keyword)
        ]
        if len(matches) == 1:
            return matches[0]
        raise AmbiguousDispatch(
            f"generic {name!r}: " + (f"ambiguous between {matches}" if matches else "no match")
        )

    def integer_bits(self, node: Any) -> int | None:
        """The width, in bits, of an integer operand of a bit intrinsic, where
        a declaration with an explicit KIND says it, else ``None``.

        ``ishft(mixbits(u, v), -1_im)`` shifts the 32 bits of an
        ``integer(kind=im)``; a scalar of the kind is a Python int in the
        translation, and an unbounded int shifted right keeps its sign. A
        declared kind -- a dummy, a local, a component, an element, a
        function's result, or a bit intrinsic over one of them -- gives the
        width. A default-kind declaration does not: its width is the
        compiler's (``-fdefault-integer-8``), so it stays unbounded."""
        widths = {"int8": 8, "int16": 16, "int32": 32, "int64": 64}
        if isinstance(node, (f03.Parenthesis, f03.Actual_Arg_Spec, f03.Component_Spec)):
            return self.integer_bits(node.children[1])
        if isinstance(node, f03.Int_Literal_Constant):
            kind = str(node.items[1] or "").lower()
            return widths.get(self._kind_map().get(kind, "")) if kind else None
        if isinstance(node, f03.Name):
            declared = self.declaration(str(node))
            if declared is None or not declared.get("kind"):
                return None
            return widths.get(str(declared.get("dtype")))
        if isinstance(node, f03.Data_Ref):
            component = self._dataref_component(node)
            if component is None or not component.get("kind"):
                return None
            return widths.get(str(component.get("dtype")))
        if isinstance(
            node, (f03.Part_Ref, f03.Intrinsic_Function_Reference, f03.Function_Reference)
        ):
            name = str(node.children[0]).lower()
            if self.is_array(name):
                declared = self.declaration(name)
                if declared is None or not declared.get("kind"):
                    return None
                return widths.get(str(declared.get("dtype")))
            if name in ("iand", "ior", "ieor", "ishft"):
                found = [
                    self.integer_bits(a)
                    for a in self._arguments(node)[: 2 if name != "ishft" else 1]
                ]
                known = [b for b in found if b is not None]
                return max(known) if known else None
            record = self.procedures.get(name)
            if record is not None:
                return widths.get(str(record.get("result_dtype")))
        return None

    def declared_dtype(self, node: Any) -> str | None:
        """The dtype an actual argument was *declared* with, or ``None``.

        Deliberately not an inference. Only an entity that has a declaration
        answers -- a dummy, a local, module state, a parameter, or an element
        of a declared array. Every computed expression returns ``None`` and
        so constrains nothing, because a wrong dtype here does not refuse a
        call, it picks a different overload.
        """
        if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            return self.declared_dtype(node.children[1])
        if isinstance(node, f03.Parenthesis):
            return self.declared_dtype(node.children[1])
        if isinstance(node, f03.Name):
            declared = self._dispatch_declaration(str(node))
            return declared.get("dtype") if declared else None
        if isinstance(node, f03.Part_Ref):
            # An element or section of an array has the array's dtype. If the
            # name is not an array this is a call, and a result dtype is not
            # a declared one.
            root = str(node.children[0]).lower()
            if not self.is_array(root):
                return None
            declared = self.declaration(root)
            return declared.get("dtype") if declared else None
        if isinstance(node, f03.Data_Ref):
            # A component is declared too -- in its type. ``a%b%c`` is typed
            # by ``c``'s declaration, followed link by link.
            component = self._dataref_component(node)
            return component.get("dtype") if component is not None else None
        if isinstance(node, f03.Real_Literal_Constant):
            # A literal's kind is its own declaration: the suffix names it,
            # a ``d`` exponent makes it double, and neither makes it the
            # default real. A suffix nothing resolves stays an unresolved
            # real kind -- still a *real*, which is what separates it from a
            # LOGICAL or CHARACTER specific of the same arity.
            return self._real_literal_dtype(node)
        if isinstance(node, f03.Int_Literal_Constant):
            kind = str(node.items[1] or "").lower()
            resolved = self._kind_map().get(kind, "")
            if resolved.startswith("int"):
                return resolved
            return "int64" if kind == "8" else "int32"
        if isinstance(node, f03.Logical_Literal_Constant):
            return "bool"
        if isinstance(node, f03.Char_Literal_Constant):
            return "str"
        return None

    def value_dtype(self, node: Any) -> str | None:
        """The type and kind of an actual's *value*, for dispatch: what a
        declaration says (``declared_dtype``), else what Fortran's typing of
        the expression settles from its operands. ``None`` where it does not.

        A relational or logical operation is LOGICAL and ``//`` CHARACTER,
        whatever their operands. ``+ - * / **`` and a sign take the type and
        kind of their operands, promoted: INTEGER below REAL, the wider kind
        above the narrower (``f4*2.0d0`` is REAL(8)). An intrinsic's value is
        its typing arguments' (``log10(max(beta, 1.d-99))``: ``beta``'s, as
        CISM's ``point_diag`` call has it), or the type it names (``dble``,
        ``int``, ``logical``, ``real(n, 4)``); a function's, its result's.
        Where an operand's dtype is unknown, or a kind cannot be resolved,
        the answer is the type alone (``_class_only``) or ``None``, so that
        nothing beyond what Fortran settles rules a specific out.
        """
        declared = self.declared_dtype(node)
        if declared is not None:
            return declared
        if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec, f03.Parenthesis)):
            return self.value_dtype(node.children[1])
        if isinstance(node, f03.And_Operand):
            return "bool"
        if isinstance(
            node,
            (
                f03.Part_Ref,
                f03.Intrinsic_Function_Reference,
                f03.Function_Reference,
            ),
        ):
            return self._reference_dtype(node)
        children = getattr(node, "children", None)
        if children and len(children) == 2 and isinstance(children[0], str):
            operator = children[0].lower()
            if operator in LOGICAL_OPERATORS:
                return "bool"
            if operator in ("+", "-"):
                return _numeric(self.value_dtype(children[1]))
            return None
        if children and len(children) == 3 and isinstance(children[1], str):
            operator = children[1].lower()
            if operator in RELATIONAL_OPERATORS or operator in LOGICAL_OPERATORS:
                return "bool"
            if operator == "//":
                return "str"
            if operator in ARITHMETIC:
                return _promoted([self.value_dtype(children[0]), self.value_dtype(children[2])])
        return None

    def _reference_dtype(self, node: Any) -> str | None:
        """``value_dtype`` of ``name(...)`` that is not an array's element
        or section: a function's result, else an intrinsic's."""
        name = str(node.children[0]).lower()
        items = self._arguments(node)
        if self.is_array(name) or name in self.statement_functions:
            return None
        record = self.procedures.get(name)
        if record is not None:
            return record.get("result_dtype") or None
        if name in self.generics or name in self.companion_generics:
            try:
                specific = self.procedures.get(self.dispatch(name, items))
            except Unanalyzable:
                return None
            return (specific or {}).get("result_dtype") or None
        if self._dispatch_declaration(name) is not None:
            # declared here: an external or dummy function, or a variable
            # that shadows the intrinsic -- not the intrinsic's type
            return None
        if name in F77_SPECIFIC_DTYPES:
            return _class_only(F77_SPECIFIC_DTYPES[name])
        if name in LOGICAL_RESULT_INTRINSICS:
            return "bool"
        if name in CHARACTER_RESULT_INTRINSICS:
            return "str"
        kind = self._kind_argument(name, items)
        if name in ("dble", "dfloat"):
            return "float64"
        if name in ("real", "float", "sngl"):
            if kind is not None:
                resolved = self._resolved_kind(kind, "float")
                return resolved or _class_only("real")
            return _class_only("real")
        if name in INTEGER_RESULT_INTRINSICS:
            if kind is not None:
                return self._resolved_kind(kind, "int") or "int"
            return "int"
        positional = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
        keyword = {
            str(item.children[0]).lower(): item.children[1]
            for item in items
            if isinstance(item, f03.Actual_Arg_Spec)
        }
        if name in ("aint", "anint"):
            if kind is not None:
                return self._resolved_kind(kind, "float") or _class_only("real")
            first = positional[:1] or [keyword[k] for k in ("a",) if k in keyword]
            return _numeric(self.value_dtype(first[0])) if first else None
        if name not in ARGUMENT_TYPED_INTRINSICS:
            return None
        if name == "merge":
            values = [keyword[k] for k in ("tsource", "fsource") if k in keyword]
            values += positional[: 2 - len(values)]
        elif name in ARGUMENT_TYPED_SEVERAL:
            values = self._typing_arguments(name, items)
        else:
            values = positional[:1] or [keyword[k] for k in FIRST_FORMALS if k in keyword][:1]
        dtypes = [self.value_dtype(value) for value in values]
        if any(d is not None and _type_class(d) == "complex" for d in dtypes):
            return None
        return _promoted(dtypes, same_type=True)

    def _kind_argument(self, name: str, items: list[Any]) -> Any:
        """The KIND= actual of a conversion, by keyword or by position."""
        for item in items:
            if isinstance(item, f03.Actual_Arg_Spec) and str(item.children[0]).lower() == "kind":
                return item.children[1]
        positional = [item for item in items if not isinstance(item, f03.Actual_Arg_Spec)]
        if (
            name in ("real", "int", "nint", "floor", "ceiling", "logical", "aint", "anint")
            and len(positional) > 1
        ):
            return positional[1]
        return None

    def _resolved_kind(self, kind: Any, family: str) -> str | None:
        """A KIND actual as a dtype of ``family`` (``float``/``int``): a
        literal byte count, or a name this unit's kinds resolve."""
        spelling = str(kind).strip().lower()
        literal = {
            "float": {"4": "float32", "8": "float64"},
            "int": {"1": "int8", "2": "int16", "4": "int32", "8": "int64"},
        }[family]
        resolved = self._kind_map().get(spelling) or literal.get(spelling)
        if resolved is None:
            declared = self._dispatch_declaration(spelling)
            text = str((declared or {}).get("init_expr") or "").strip()
            resolved = literal.get(text)
        return resolved if resolved and resolved.startswith(family) else None

    def _dispatch_declaration(self, name: str) -> dict[str, Any] | None:
        """``declaration``, then the use-imported constants dispatch may also
        read: a companion's parameters and a constants module's resolved
        names. Dispatch only -- ``declaration`` itself stays as it is, so the
        integer-division and shape answers built on it do not move."""
        declared = self.declaration(name)
        if declared is not None:
            return declared
        lowered = name.lower()
        found = self.companion_parameters.get(lowered)
        if found is not None:
            return found
        dtype = self.imported_dtypes.get(lowered)
        return {"name": lowered, "dtype": dtype} if dtype else None

    def _kind_map(self) -> dict[str, str]:
        table: dict[str, str] = dict(self.module.get("kind_map") or {})
        table.update(self.subprogram.get("kind_map") or {})
        return {k.lower(): v for k, v in table.items()}

    def _real_literal_dtype(self, node: Any) -> str:
        text, kind = node.items
        if kind is not None:
            spelling = str(kind).lower()
            resolved = self._kind_map().get(spelling, "")
            if resolved.startswith("float"):
                return resolved
            if spelling in ("4", "8"):
                return "float64" if spelling == "8" else "float32"
            return f"UNKNOWN_REAL_KIND({spelling})"
        if "d" in str(text).lower():
            return "float64"
        # The default real: single, unless the build widened it and the
        # frontend's ``default_real`` recorded that as the table's "" entry.
        assumed = self._kind_map().get("", "")
        return assumed if assumed in ("float32", "float64") else "float32"

    def _signature(self, node: Any) -> tuple[int | None, bool | None, str | None]:
        """``(rank, integer-ness, declared dtype)``, ``None`` where untold.

        An unanalyzable actual makes that argument a wildcard rather than
        making the whole call unanalyzable -- the other arguments usually
        discriminate, and refusing on the first hard one would refuse almost
        every call.

        The dtype is read even when rank and integer-ness could not be, and
        that is not tidiness: an actual whose *shape* is undecidable often
        still has a declaration, and the type axis alone is enough to
        separate two overloads that differ only by derived type.

        A derived-type component's rank is read from its type here, where
        ``rank`` assumes scalar: ``model%geometry%thck`` passed to a generic
        over pointer dummies of ranks one to three has to reach the rank-2
        specific, and a scalar answer matched none of them.
        """
        dtype = self.value_dtype(node)
        bare = node
        if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec)):
            bare = node.children[1]
        try:
            rank = self._actual_rank(bare)
            return rank, self._integral_or_unknown(node), dtype
        except Unanalyzable:
            return None, None, dtype

    def _actual_rank(self, node: Any) -> int:
        """``rank`` of an actual, a component's read from its type through a
        sign, parentheses and the operands of an operator: CVMix's
        ``cvmix_init_bkgnd(..., -CVMix_vars%zw_iface, ...)`` passes a rank-1
        component negated, which ``rank``'s scalar assumption for a bare
        component made scalar, and no specific matched."""
        if isinstance(node, f03.Data_Ref):
            declared = self._component_rank(node)
            return self.rank(node) if declared is None else declared
        if isinstance(node, f03.Parenthesis):
            return self._actual_rank(node.children[1])
        children = getattr(node, "children", None)
        if children and len(children) == 2 and _is_operator(children[0], {"+", "-"}):
            return self._actual_rank(children[1])
        if children and len(children) == 3 and _is_operator(children[1], ARITHMETIC):
            return max(self._actual_rank(children[0]), self._actual_rank(children[2]))
        return self.rank(node)

    def _integral_or_unknown(self, node: Any) -> bool | None:
        """Integer-ness of an actual for dispatch, ``None`` where untold.

        ``is_integer`` answers False when unsure, which is the right side to
        err on for the division rule and the wrong one here: a component of
        a derived type this scope cannot see (ELM's ``bounds % begp`` where
        ``decompMod`` is a stub, not a companion) answered False, and that
        rejected the one overload of the right arity for a call the compiler
        resolves without looking. What has no declaration in reach is a
        wildcard, like an actual whose rank cannot be told.

        Only *that* False becomes ``None``. A computed actual whose type the
        expression itself settles -- ``n + 1``, ``size(x)``, ``-1``,
        ``max(n, 2)``, ``2.0_dp * x(1)`` -- keeps its definite answer, and
        that is the whole discrimination for a generic whose overloads differ
        by type alone.
        """
        if isinstance(node, f03.Int_Literal_Constant):
            return True
        if isinstance(
            node,
            (f03.Real_Literal_Constant, f03.Char_Literal_Constant, f03.Logical_Literal_Constant),
        ):
            return False
        if isinstance(node, (f03.Parenthesis, f03.Actual_Arg_Spec, f03.Component_Spec)):
            return self._integral_or_unknown(node.children[1])
        if isinstance(node, f03.Name):
            declared = self._dispatch_declaration(str(node))
            if declared is not None:
                return _integral_of(declared.get("dtype"))
            if self.subprogram.get("result") == str(node).lower():
                return _integral_of(self.subprogram.get("result_dtype"))
            return None
        if isinstance(node, f03.Data_Ref):
            component = self._dataref_component(node)
            return _integral_of(component.get("dtype")) if component is not None else None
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
            if self.is_array(name):
                declared = self.declaration(name)
                return _integral_of(declared.get("dtype")) if declared is not None else None
            if name in INTEGER_RESULT_INTRINSICS:
                return True
            if name in INTEGER_WITH_INTEGER_ARGUMENTS:
                return self._arguments_integral_or_unknown(name, self._arguments(node))
            if name in self.statement_functions:
                return None
            record = self.procedures.get(name)
            if record is not None:
                return _integral_of(record.get("result_dtype"))
            if name in NOT_INTEGER_INTRINSICS and self._dispatch_declaration(name) is None:
                return False
            imported = self._dispatch_declaration(name)
            # A subscripted use-imported array parameter (``table(3)``):
            # typed by the constant, which is all the subscript leaves.
            return _integral_of(imported.get("dtype")) if imported is not None else None
        children = getattr(node, "children", None)
        if children and len(children) == 2 and isinstance(children[0], str):
            return self._integral_or_unknown(children[1])
        if children and len(children) == 3 and _is_operator(children[1], ARITHMETIC):
            return _all_integral(
                [
                    self._integral_or_unknown(children[0]),
                    self._integral_or_unknown(children[2]),
                ]
            )
        return None

    def _matches(
        self,
        record: dict[str, Any],
        positional: list[Any],
        keyword: dict[str, Any],
        passed: tuple[int | None, Any] | None = None,
    ) -> bool:
        """Whether the actuals fit ``record``'s formals. ``passed`` is a
        type-bound call's ``(pass_index, object)``: the object takes that
        formal, and the positional actuals take the formals around it."""
        formals = record["args"]
        pairs: list[tuple[dict[str, Any], Any]] = []
        if passed is not None and passed[0] is not None:
            # The passed object fits its dummy by construction -- the
            # binding was found on the object's type or a parent of it --
            # so only the spelled actuals are matched, against the formals
            # around that dummy.
            formals = [f for at, f in enumerate(formals) if at != passed[0]]
        names = [f["name"] for f in formals]
        if any(k not in names for k in keyword):
            return False
        required = sum(1 for f in formals if not f["optional"])
        supplied = len(positional) + len(keyword)
        if not required <= supplied <= len(formals):
            return False

        elemental = "ELEMENTAL" in (record.get("prefixes") or [])
        pairs += [(formals[names.index(k)], v) for k, v in keyword.items()]
        pairs += list(zip(formals, positional, strict=False))
        for formal, actual in pairs:
            rank, integral, dtype = self._signature(actual)
            formal_rank = len(formal["dims"]) if formal.get("dims") else 0
            # An elemental procedure's scalar formal legally takes any rank.
            if not elemental and rank is not None and rank != formal_rank:
                return False
            formal_integral = formal["dtype"] in INTEGER_DTYPES
            # Integer-ness settles the type at any rank: an array expression
            # with no declaration to read (``acab * effective_areafrac``)
            # cannot reach an integer specific of cism_parallel's
            # ``parallel_global_sum``, nor a real one an integer array.
            if (
                integral is not None
                and rank is not None
                and formal_integral != integral
                and formal["dtype"] != "str"
                and not DERIVED_TYPE_MARKER.match(str(formal.get("dtype") or ""))
            ):
                return False
            if not _dtype_match(dtype, formal.get("dtype")):
                return False
            # The value of ``+ - * / **`` is numeric whatever its operands'
            # declarations say: CISM's ``point_diag(taudx*dx*dy/vol0, ...)``
            # cannot reach the LOGICAL specific beside the real one
            if formal.get("dtype") in ("bool", "str") and _arithmetic(actual):
                return False
        return True


def _arithmetic(node: Any) -> bool:
    """Whether an actual is an arithmetic operation (a sign or ``+ - * / **``
    at its top, through parentheses and a keyword)."""
    if isinstance(node, (f03.Actual_Arg_Spec, f03.Component_Spec)):
        return _arithmetic(node.children[1])
    if isinstance(node, f03.Parenthesis):
        return _arithmetic(node.children[1])
    children = getattr(node, "children", None)
    if children and len(children) == 2 and _is_operator(children[0], {"+", "-"}):
        return True
    return bool(children and len(children) == 3 and _is_operator(children[1], ARITHMETIC))


def _class_only(spelling: str) -> str:
    """A dtype naming the type alone where the kind is open: a REAL of a
    kind not resolved (``UNKNOWN_REAL_KIND()``), an INTEGER (``int``) --
    a class ``_dtype_match`` compares and never a concrete kind."""
    return {"real": "UNKNOWN_REAL_KIND()", "int": "int"}.get(spelling, spelling)


def _numeric(dtype: str | None) -> str | None:
    """A sign's value: its operand's dtype, if that is a number."""
    if dtype is None or _type_class(dtype) not in ("real", "int"):
        return None
    return dtype


def _promoted(dtypes: list[str | None], *, same_type: bool = False) -> str | None:
    """The dtype of an operation over values of these dtypes (Fortran's
    promotion: INTEGER below REAL, the wider kind). ``same_type`` is an
    intrinsic whose arguments share one type (``max``, ``merge``, ...):
    one known argument types it, the kind then open. Anything else unknown,
    a COMPLEX, a LOGICAL or CHARACTER operand, or two types a same-type
    intrinsic cannot mix: ``None``."""
    known = [d for d in dtypes if d is not None]
    if not known or (len(known) < len(dtypes) and not same_type):
        return None
    classes = {_type_class(d) for d in known}
    if len(classes) == 1 and classes <= {"bool", "str"} and same_type:
        return known[0]
    if not classes <= {"real", "int"} or (same_type and len(classes) > 1):
        return None
    family = "real" if "real" in classes else "int"
    members = [d for d in known if _type_class(d) == family]
    if len(known) < len(dtypes) or not all(_concrete_dtype(d) for d in members):
        return _class_only(family)
    order = ["float32", "float64"] if family == "real" else ["int32", "int64"]
    return max(members, key=order.index)


def _all_integral(answers: list[bool | None]) -> bool | None:
    """Three-valued AND. One definite non-integer settles a mixed expression
    -- Fortran promotes it to real -- and one unknown clouds the rest."""
    if any(answer is False for answer in answers):
        return False
    return True if all(answer is True for answer in answers) else None


def _any_integral(answers: list[bool | None]) -> bool | None:
    """Three-valued OR, for the intrinsics whose arguments share one type."""
    if any(answer is True for answer in answers):
        return True
    return False if all(answer is False for answer in answers) else None


def _integral_of(dtype: str | None) -> bool | None:
    """Whether a declared dtype is an integer one; ``None`` unless the dtype
    is concrete (an unresolved kind says nothing either way)."""
    if dtype is None or not _concrete_dtype(dtype):
        return None
    return dtype in INTEGER_DTYPES


def _concrete_dtype(dtype: str) -> bool:
    return (
        dtype in CONCRETE_DTYPES
        or bool(DERIVED_TYPE_MARKER.match(dtype))
        or bool(COMPLEX_MARKER.match(dtype))
    )


def _type_class(dtype: str) -> str | None:
    """The Fortran *type* a dtype spelling names, kind set aside: ``real``,
    ``int``, ``bool``, ``str``, ``complex`` or ``derived``; ``None`` for a
    spelling that says nothing (``UNKNOWN(...)`` of no recognisable type)."""
    if dtype.startswith("float") or dtype.startswith("UNKNOWN_REAL_KIND("):
        return "real"
    if dtype.startswith("int"):
        return "int"
    if dtype in ("bool", "str"):
        return dtype
    if COMPLEX_MARKER.match(dtype) or dtype.startswith("UNKNOWN_COMPLEX_KIND("):
        return "complex"
    if DERIVED_TYPE_MARKER.match(dtype):
        return "derived"
    return None


def _dtype_match(actual: str | None, formal: str | None) -> bool:
    """Whether a declared actual dtype can reach a formal of this dtype.

    Fortran's TKR matching is exact on type and kind, so two concrete dtypes
    that differ cannot be the same call. An unresolved *kind* is still a
    decided *type*: ``UNKNOWN_REAL_KIND(r8)`` is a real of some width, and no
    real of any width reaches a LOGICAL or CHARACTER dummy, so two dtypes
    whose type classes differ cannot be the same call either. Beyond that,
    anything less than concrete on either side matches: this axis exists to
    *narrow* an already-ambiguous set, and a rule that could reject on an
    unresolved kind would flip resolutions that were unique before it was
    added.
    """
    if actual is None or formal is None:
        return True
    derived_actual = DERIVED_TYPE_MARKER.match(actual)
    derived_formal = DERIVED_TYPE_MARKER.match(formal)
    if derived_actual and derived_formal:
        # Derived types match by name, ``type(t)`` and ``class(t)`` alike.
        # A ``class(p)`` formal also takes any extension of ``p``, whose
        # ancestry this spelling does not carry: an object of another
        # named type is left possible rather than ruled out, and the other
        # axes narrow the call as they did when a class dummy was untyped.
        if derived_actual.group(1).lower() == derived_formal.group(1).lower():
            return True
        return bool(POLYMORPHIC_MARKER.match(formal))
    if _concrete_dtype(actual) and _concrete_dtype(formal):
        return actual == formal
    actual_class, formal_class = _type_class(actual), _type_class(formal)
    if actual_class is not None and formal_class is not None:
        return actual_class == formal_class
    return True


def for_subprogram(
    record: dict[str, Any],
    name: str,
    *,
    companions: tuple[dict[str, Any], ...] = (),
    statement_functions: frozenset[str] = frozenset(),
    imported_dtypes: dict[str, str] | None = None,
) -> Semantics:
    """Build ``Semantics`` for one subprogram of an ``interface.extract`` record.

    ``companions`` are other modules' records, merged in so that a call does
    not have to know which file declared its callee. ``imported_dtypes`` is
    name -> dtype for the constants this unit use-imports from a module the
    tree resolved as a constants module (``use_constants``): the base type
    (``real`` / ``int`` / ``str`` / ``logical``) or a dtype; either is read
    by dispatch and by nothing else.
    """
    procedures = {s["name"]: s for s in record["subprograms"]}
    # This module's own INTERFACE declarations of procedures it defines
    # nowhere -- LAPACK's ``dgeev``, declared in the subroutine that calls it
    # -- bind the same way a companion's do below: the interface is the whole
    # statement of what calling it means. ``setdefault`` again, and before the
    # companions, so a body anywhere outranks a declaration here.
    for declared in (record.get("interfaces") or {}).values():
        if declared.get("kind") in ("subroutine", "function"):
            procedures.setdefault(declared["name"], declared)
    generics = dict(record["generics"])
    companion_generics: dict[str, list[str]] = {}
    types = dict(record["types"])
    type_bindings = dict(record.get("type_bindings") or {})
    parameters = {p["name"] for p in record["module_parameters"]}
    companion_state: dict[str, dict[str, Any]] = {}
    companion_parameters: dict[str, dict[str, Any]] = {}
    # A procedure this module defines is the one a call in it means: Fortran
    # scoping puts the module's own procedures ahead of anything a USE
    # brings in, and a sibling that happens to define a procedure of the
    # same name (MARBL's ``set_surface_particulate_terms`` in both the
    # interior-tendency module and its carbon-isotope sibling, ten formals
    # against two) must not bind the call. A companion's body still
    # outranks an INTERFACE *declaration* here -- ``own`` is bodies only.
    own = {s["name"] for s in record["subprograms"]}
    here = str(record["module"])
    origins: dict[str, list[str]] = {s["name"]: [here] for s in record["subprograms"]}
    for other in companions:
        for s in other["subprograms"]:
            origins.setdefault(s["name"], []).append(str(other.get("module", "?")))
            if s["name"] not in own:
                procedures[s["name"]] = s
        for parameter in other.get("module_parameters", ()):
            companion_parameters.setdefault(str(parameter["name"]).lower(), parameter)
        # A module that declares a procedure through an explicit INTERFACE
        # block and defines no body for it is the interface module a library
        # is reached through -- ``use lapack, only: dgesv``. The name is in
        # scope here exactly as a module procedure would be, and the
        # interface is the whole statement of what calling it means, so it
        # binds like one. ``setdefault``: a sibling that actually defines the
        # procedure outranks another's declaration of it.
        for declared in (other.get("interfaces") or {}).values():
            if declared.get("kind") in ("subroutine", "function"):
                procedures.setdefault(declared["name"], declared)
        companion_generics.update(other["generics"])
        types.update(other["types"])
        # A companion's bindings are a companion's fact: its own record wins
        # over another's of the same type name, the way its types do.
        for type_name, table in (other.get("type_bindings") or {}).items():
            type_bindings.setdefault(type_name, table)
        parameters |= {p["name"] for p in other["module_parameters"]}
        for parameter in other["module_parameters"]:
            companion_parameters.setdefault(str(parameter["name"]).lower(), parameter)
        for state in other.get("module_state", ()):
            companion_state.setdefault(str(state["name"]).lower(), state)

    # ``name`` may be the key form ``host/name`` for an internal procedure.
    host, _, plain = name.rpartition("/")
    subprogram = next(
        (s for s in record["subprograms"] if s["name"] == plain and (s.get("host") or "") == host),
        None,
    )
    if subprogram is None and not host:
        subprogram = procedures.get(plain)
        if subprogram is not None and subprogram not in record["subprograms"]:
            subprogram = None
    if subprogram is None:
        raise Unanalyzable(f"{name!r} is not a subprogram of {record['module']!r}")
    # Host association: inside a host, and inside its other internal
    # procedures, the host's internals shadow any same-named procedure.
    scope_host = subprogram.get("host") or subprogram["name"]
    for s in record["subprograms"]:
        if s.get("host") == scope_host:
            procedures[s["name"]] = s
    parameters |= {p["name"] for p in subprogram["local_parameters"]}
    # The scope's own USE (its host's for an internal procedure, its own
    # over those) says which companion's variable a name is: RRTMG's cmbgb3
    # uses rrlw_kg03's kbo(5,5,13:59,no3), not rrlw_kg01's kbo(5,13:59,no1)
    # that registered first, and indexed it by kg01's bounds.
    by_module = {str(c.get("module") or "").lower(): c for c in companions}
    host_record = next(
        (
            s
            for s in record["subprograms"]
            if s["name"] == subprogram.get("host") and not s.get("host")
        ),
        None,
    )
    for scope in (host_record, subprogram):
        for statement in (scope or {}).get("use_statements") or ():
            match = _SCOPE_USE.match(statement)
            if match is None or match.group(2) is None:
                continue
            used = by_module.get(match.group(1).lower())
            if used is None:
                continue
            states = {str(v["name"]).lower(): v for v in used.get("module_state", ())}
            for item in match.group(2).split(","):
                local, _, remote = (x.strip().lower() for x in item.partition("=>"))
                if local and (remote or local) in states:
                    companion_state[local] = states[remote or local]
    # A component whose lower bounds only the run knows (the tree allocates
    # it from more than one base, ``run_bound_components``) is marked on the
    # type as this unit reads it; the companions' records are not touched.
    for type_name, members in (record.get("run_bound_components") or {}).items():
        table = types.get(type_name)
        if table is None:
            continue
        table = dict(table)
        for member in members:
            if member in table and not table[member].get("allocated_dims"):
                table[member] = {**table[member], "run_bounds": True}
        types[type_name] = table

    return Semantics(
        module=record,
        subprogram=subprogram,
        procedures=procedures,
        generics=generics,
        companion_generics=companion_generics,
        types=types,
        type_bindings=type_bindings,
        companion_state=companion_state,
        parameters=frozenset(parameters),
        companion_parameters=companion_parameters,
        procedure_origins=origins,
        imported_dtypes={
            k.lower(): dtype
            for k, v in (imported_dtypes or {}).items()
            if (dtype := _imported_dtype(v)) is not None
        },
        statement_functions=statement_functions,
    )


IMPORTED_BASE_TYPES = {
    "real": "UNKNOWN_REAL_KIND(imported)",
    "int": "int32",
    "integer": "int32",
    "str": "str",
    "character": "str",
    "logical": "bool",
    "bool": "bool",
}
"""How a constants module's base-type vocabulary reads as a dtype. A real
of unstated kind is a real of *unknown* kind -- decided as a type, open as
a width -- which is exactly what ``_dtype_match`` needs to know."""


def _imported_dtype(spelling: str | None) -> str | None:
    if not spelling:
        return None
    if _concrete_dtype(spelling) or spelling.startswith("UNKNOWN"):
        return spelling
    return IMPORTED_BASE_TYPES.get(spelling.lower())
