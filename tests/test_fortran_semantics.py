"""Tests for the type and shape questions the frontend answers.

Everything here would have the same answer for a Julia or C++ backend, which
is the test for whether it belongs in the frontend at all. Where a method
refuses, the refusal is the behaviour being tested: guessing scalar produces a
translation that compiles, runs, and broadcasts one element where the Fortran
worked on a whole array.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran import interface, semantics
from recast.fortran._parse import f03, parse, walk

KINDS = {"wp_r8": "float64", "wp_r4": "float32", "wp_i8": "int64"}
"""What the fixtures' own precision module would have said, supplied the way
the frontend documents: a kind the tree use-imports from a file it does not
contain."""


SOURCE = """\
module shapes_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
  real(r8), parameter :: pi = 3.14159_r8
  integer :: counter
  real(r8) :: field(10)

  type grid_t
    real(r8), allocatable :: lat(:)
    real(r8) :: dx
  end type grid_t

  interface scale_it
    module procedure scale_scalar, scale_vector
  end interface scale_it
contains
  subroutine drive(v, n, g, label)
    real(r8), intent(inout) :: v(:)
    integer, intent(in) :: n
    type(grid_t), intent(in) :: g
    character(len=8), intent(in) :: label
    real(r8), parameter :: table(4) = [1._r8, 2._r8, 3._r8, 4._r8]
    real(r8) :: s
    integer :: i
    s = table(1) + v(n) + g % dx + pi
    i = n / 2
    call scale_it(v, s)
  end subroutine drive

  subroutine scale_scalar(x, f)
    real(r8), intent(inout) :: x
    real(r8), intent(in) :: f
    x = x * f
  end subroutine scale_scalar

  subroutine scale_vector(x, f)
    real(r8), intent(inout) :: x(:)
    real(r8), intent(in) :: f
    x = x * f
  end subroutine scale_vector

  elemental function twice(x) result(y)
    real(r8), intent(in) :: x
    real(r8) :: y
    y = 2._r8 * x
  end function twice
end module shapes_mod
"""


@pytest.fixture
def sem(tmp_path: Path) -> semantics.Semantics:
    src = tmp_path / "shapes.f90"
    src.write_text(SOURCE)
    return semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "drive")


@pytest.fixture
def body(tmp_path: Path) -> Any:
    src = tmp_path / "shapes.f90"
    src.write_text(SOURCE)
    sub = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "drive"
    )
    return next(c for c in sub.children if isinstance(c, f03.Execution_Part))


def _find(node: Any, text: str) -> Any:
    """The first node in ``node`` whose source text matches, spacing ignored."""
    return next(n for n in walk(node) if str(n).replace(" ", "") == text.replace(" ", ""))


def _name(text: str) -> Any:
    """A bare identifier node, for asking about a symbol not in the body."""
    from fparser.two.Fortran2003 import Name

    return Name(text)


# --- declarations ------------------------------------------------------------


def test_a_local_shadows_module_state(sem) -> None:
    assert sem.declaration("s")["dtype"] == "float64"
    assert sem.declaration("counter")["name"] == "counter", "module state is still visible"
    assert sem.declaration("nothing_here") is None


def test_a_local_parameter_array_answers_array_to_one_question_and_scalar_to_the_other(
    sem,
) -> None:
    """The pipeline this came from looked for local parameters in its type and
    array queries and not in its shape query, so a 16-element lookup table is
    an array to ``is_array`` and a scalar to ``rank``.

    Reproduced rather than resolved. These are the answers a bit-exact gate has
    been run against, and nothing in CAM distinguishes them -- every use of
    such a table there is subscripted, which goes through ``is_array``.
    """
    assert sem.is_array("table")
    assert sem.rank(_name("table")) == 0


# --- rank --------------------------------------------------------------------


def test_a_literal_and_a_scalar_are_rank_zero(sem, body) -> None:
    assert sem.rank(_find(body, "pi")) == 0
    assert sem.rank(_find(body, "2")) == 0


def test_subscripting_drops_a_rank(sem, body) -> None:
    assert sem.rank(_find(body, "v(n)")) == 0, "one scalar index into a rank-1 array"


def test_an_assumed_shape_dummy_keeps_its_rank(sem) -> None:
    assert sem.rank(_name("v")) == 1


def test_a_bare_derived_type_component_is_assumed_scalar(sem, body) -> None:
    """Its declared shape is in the type, which this answer does not consult.
    An array component used in a scalar context fails loudly at run time,
    which is the failure mode to prefer over a quiet wrong broadcast."""
    assert sem.rank(_find(body, "g % dx")) == 0


def test_an_undeclared_reference_ranks_by_its_subscripts(sem) -> None:
    """No declaration, no procedure, no intrinsic: a variable this file
    use-imports without the dimensions, read as a subscript wherever it
    appears. Its rank is then what the subscripts leave -- one per triplet,
    none for a scalar index."""
    from fparser.two.Fortran2003 import Part_Ref

    assert sem.rank(Part_Ref("mystery(1)")) == 0
    assert sem.rank(Part_Ref("mystery(1, :)")) == 1
    assert sem.rank(Part_Ref("mystery(:, :)")) == 2


def test_an_elemental_function_broadcasts_its_actuals(tmp_path: Path) -> None:
    """A non-elemental function returns its declared result rank; an elemental
    one takes the rank of what it is given."""
    src = tmp_path / "shapes.f90"
    src.write_text(SOURCE)
    record = interface.extract(src, kind_assumptions=KINDS)
    sem = semantics.for_subprogram(record, "drive")
    from fparser.two.Fortran2003 import Part_Ref

    assert sem.rank(Part_Ref("twice(v)")) == 1
    assert sem.rank(Part_Ref("twice(pi)")) == 0


def test_a_call_to_the_modules_own_generic_interface_ranks_by_its_subscripts(
    tmp_path: Path,
) -> None:
    """The module's own generic name is in no procedure table -- the overload
    decides, and which overload is a separate question -- so it takes the
    same answer any undeclared reference does. Which for a call written with
    scalar actuals is 0, the answer the pipeline gives it."""
    src = tmp_path / "shapes.f90"
    src.write_text(SOURCE)
    sem = semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "drive")
    from fparser.two.Fortran2003 import Part_Ref

    assert sem.rank(Part_Ref("scale_it(v, pi)")) == 0
    assert sem.dispatch("scale_it", list(f03.Actual_Arg_Spec_List("v, pi").children)) == (
        "scale_vector"
    ), "dispatch is a separate question and still has an answer"


# --- type --------------------------------------------------------------------


def test_integer_division_needs_both_operands_integer(sem, body) -> None:
    """The one rule where a wrong type answer changes arithmetic rather than
    spelling: Fortran's ``/`` truncates between two integers."""
    assert sem.is_integer(_find(body, "n / 2"))
    assert not sem.is_integer(_find(body, "pi"))


def test_an_unresolvable_expression_is_reported_not_integer(sem) -> None:
    """The safe direction: real division stays visible, truncation does not."""
    from fparser.two.Fortran2003 import Part_Ref

    assert not sem.is_integer(Part_Ref("mystery(1)"))


def test_a_character_dummy_is_recognised(sem) -> None:
    assert sem.is_character(_name("label"))
    assert not sem.is_character(_name("s"))


def test_a_constant_expression_is_literals_and_parameters(sem, body) -> None:
    assert sem.is_constant(_find(body, "pi"))
    assert not sem.is_constant(_name("s")), "a local variable is not constant"


def test_an_array_constructor_does_not_crash_the_constant_test(tmp_path: Path) -> None:
    """fparser puts operators and nodes in the same child list, and several
    node types are unhashable, so testing operator membership without a type
    check raises on an array constructor. Found by running over real source,
    not by reading."""
    src = tmp_path / "ctor.f90"
    src.write_text(
        "module c_mod\n  implicit none\ncontains\n"
        "  subroutine go(out)\n    real, intent(out) :: out(3)\n"
        "    out = [1.0, 2.0, 3.0]\n  end subroutine go\nend module c_mod\n"
    )
    sem = semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "go")
    sub = walk(parse(src), f03.Subroutine_Subprogram)[0]
    part = next(c for c in sub.children if isinstance(c, f03.Execution_Part))
    for node in walk(part):
        sem.is_constant(node)
        sem.is_integer(node)


def test_an_integer_literal_is_read_through_parens_and_a_sign(sem, body) -> None:
    from fparser.two.Fortran2003 import Level_2_Unary_Expr

    assert sem.integer_literal(_find(body, "2")) == 2
    assert sem.integer_literal(Level_2_Unary_Expr("- 3")) == -3
    assert sem.integer_literal(_name("n")) is None


# --- derived types -----------------------------------------------------------


def test_a_component_is_found_through_its_declared_type(sem) -> None:
    assert sem.derived_type_of("g") == "grid_t"
    assert sem.component("g", "dx")["dtype"] == "float64"
    assert sem.component("g", "lat")["allocatable"] is True
    assert sem.component("g", "nope") is None
    assert sem.derived_type_of("s") is None


# --- dispatch ----------------------------------------------------------------


def test_a_generic_call_resolves_on_argument_rank(sem, body) -> None:
    call = walk(body, f03.Call_Stmt)[0]
    actuals = list(call.children[1].children)
    assert sem.dispatch("scale_it", actuals) == "scale_vector"


def test_a_generic_call_with_a_scalar_picks_the_scalar_overload(sem) -> None:
    from fparser.two.Fortran2003 import Actual_Arg_Spec_List

    actuals = list(Actual_Arg_Spec_List("s, pi").children)
    assert sem.dispatch("scale_it", actuals) == "scale_scalar"


def test_a_generic_call_that_matches_nothing_refuses(sem) -> None:
    """Refusing is the point. Two implementations of this existed and the other
    one scored the candidates and took the best -- and an overload picked
    wrongly changes which arguments are written, which nothing downstream
    re-checks."""
    from fparser.two.Fortran2003 import Actual_Arg_Spec_List

    actuals = list(Actual_Arg_Spec_List("s").children)
    with pytest.raises(semantics.AmbiguousDispatch, match="no match"):
        sem.dispatch("scale_it", actuals)


def test_a_name_that_is_not_generic_refuses(sem) -> None:
    with pytest.raises(semantics.AmbiguousDispatch, match="not a generic"):
        sem.dispatch("scale_scalar", [])


def test_a_complex_overload_does_not_match_a_real_actual(tmp_path: Path) -> None:
    """``interface.dtype_of`` has no dtype for COMPLEX and spells it
    ``UNKNOWN(COMPLEX)``. Read as undecided, that marker matched anything, and
    the corpus's ``call sortpairs(len2, vecs)`` -- two reals -- was ambiguous
    between the real-vector and the complex-vector overload, which deferred
    the only call site in the subprogram.

    Unreduced is not undecided: no real actual reaches a complex dummy.
    """
    src = tmp_path / "pairs.f90"
    src.write_text(
        "module pairs_mod\n"
        "  implicit none\n"
        "  interface sortpairs\n"
        "    module procedure real_vecs, complex_vecs\n"
        "  end interface sortpairs\n"
        "contains\n"
        "  subroutine drive(nums, vecs)\n"
        "    real(8), intent(inout) :: nums(:)\n"
        "    real(8), intent(inout) :: vecs(:,:)\n"
        "    call sortpairs(nums, vecs)\n"
        "  end subroutine drive\n"
        "  subroutine real_vecs(nums, vecs)\n"
        "    real(8), intent(inout) :: nums(:)\n"
        "    real(8), intent(inout) :: vecs(:,:)\n"
        "  end subroutine real_vecs\n"
        "  subroutine complex_vecs(nums, vecs)\n"
        "    real(8), intent(inout) :: nums(:)\n"
        "    complex(8), intent(inout) :: vecs(:,:)\n"
        "  end subroutine complex_vecs\n"
        "end module pairs_mod\n"
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    sem = semantics.for_subprogram(record, "drive")
    sub = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "drive"
    )
    call = walk(sub, f03.Call_Stmt)[0]
    assert sem.dispatch("sortpairs", list(call.children[1].children)) == "real_vecs"


def test_double_complex_is_complex_and_not_a_double(tmp_path: Path) -> None:
    """``DOUBLE COMPLEX`` starts with DOUBLE and was answered ``float64``,
    which now that COMPLEX rules an overload out would offer a complex actual
    to a real dummy -- the silent wrong pick dispatch refuses to make.

    Upstream now gives a complex a concrete dtype (``complex128``) rather than
    the ``UNKNOWN(COMPLEX)`` marker the lab used before COMPLEX had one; what
    this still checks is that DOUBLE COMPLEX reads as *complex*, not as the
    float64 that ``startswith('DOUBLE')`` would otherwise hand back."""
    assert interface.dtype_of("DOUBLE COMPLEX", None, {}) == "complex128"
    assert interface.dtype_of("DOUBLE PRECISION", None, {}) == "float64"


UNSEEN_TYPE = """\
module norm_mod
  use bounds_mod, only: bounds_type
  implicit none
  interface normalize
    module procedure normalize_plain, normalize_filtered
  end interface normalize
contains
  subroutine drive(bounds, n, filt, arr)
    type(bounds_type), intent(in) :: bounds
    integer, intent(in) :: n, filt(:)
    real(8), intent(inout) :: arr(:, :)
    call normalize(bounds%begp, bounds%endp, n, filt, arr)
  end subroutine drive
  subroutine normalize_plain(which, arr)
    integer, intent(in) :: which
    real(8), intent(inout) :: arr(:, :)
  end subroutine normalize_plain
  subroutine normalize_filtered(lb, ub, n, filt, arr)
    integer, intent(in) :: lb, ub, n, filt(:)
    real(8), intent(inout) :: arr(lb:, :)
  end subroutine normalize_filtered
end module norm_mod
"""

SEEN_REAL_TYPE = """\
module bounds_mod
  implicit none
  type bounds_type
    real(8) :: begp
    real(8) :: endp
  end type bounds_type
end module bounds_mod
"""


def test_a_component_of_a_type_out_of_sight_is_a_wildcard_for_dispatch(tmp_path: Path) -> None:
    """``bounds % begp`` where ``bounds_type`` comes from a module that is
    not a companion (ELM's ``decompMod``, a stub): nothing here says what
    the component is, so it constrains nothing, and the arity picks the
    overload -- as the compiler does. Answered as a definite non-integer,
    the only five-argument specific was rejected and the call refused."""
    src = tmp_path / "norm_mod.f90"
    src.write_text(UNSEEN_TYPE)
    sem = semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "drive")
    call = walk(parse(src), f03.Call_Stmt)[0]
    actuals = list(call.children[1].children)
    assert sem._signature(actuals[0]) == (0, None, None)
    assert sem.dispatch("normalize", actuals) == "normalize_filtered"


def test_a_component_of_a_type_in_sight_still_decides(tmp_path: Path) -> None:
    """The same call with the type visible as a companion and the component
    declared REAL: now the answer is known and it rules the integer formal out."""
    src = tmp_path / "norm_mod.f90"
    src.write_text(UNSEEN_TYPE)
    types = tmp_path / "bounds_mod.f90"
    types.write_text(SEEN_REAL_TYPE)
    companion = interface.extract(types, kind_assumptions=KINDS)
    sem = semantics.for_subprogram(
        interface.extract(src, kind_assumptions=KINDS), "drive", companions=(companion,)
    )
    call = walk(parse(src), f03.Call_Stmt)[0]
    actuals = list(call.children[1].children)
    # The component's declaration is in its type, and dispatch reads it:
    # a REAL, rank 0, definitely not integral.
    assert sem._signature(actuals[0]) == (0, False, "float64")
    with pytest.raises(semantics.AmbiguousDispatch, match="no match"):
        sem.dispatch("normalize", actuals)


COMPUTED_ACTUALS = """\
module g_mod
  implicit none
  integer, parameter :: dp = kind(1.0d0)
  interface takes
    module procedure takes_int, takes_real
  end interface takes
contains
  subroutine go(n, x)
    integer, intent(in) :: n
    real(dp), intent(in) :: x(:)
    call takes(n + 1)
    call takes(size(x))
    call takes(-1)
    call takes(max(n, 2))
    call takes(x(1))
    call takes(2.0_dp * x(1))
  end subroutine go
  subroutine takes_int(v)
    integer, intent(in) :: v
  end subroutine takes_int
  subroutine takes_real(v)
    real(dp), intent(in) :: v
  end subroutine takes_real
end module g_mod
"""


@pytest.mark.parametrize(
    ("expression", "specific"),
    [
        ("n + 1", "takes_int"),
        ("size(x)", "takes_int"),
        ("-1", "takes_int"),
        ("max(n, 2)", "takes_int"),
        ("x(1)", "takes_real"),
        ("2.0_dp * x(1)", "takes_real"),
    ],
)
def test_a_computed_actual_keeps_the_type_its_expression_settles(
    tmp_path: Path, expression: str, specific: str
) -> None:
    """Reading integer-ness as "unknown unless declared" made every computed
    actual a wildcard, and a generic whose overloads differ by type alone --
    the common shape -- became ambiguous on ``takes(n + 1)``. Only what has
    no declaration in reach is untold; arithmetic, a sign, an integer-result
    intrinsic and an argument-typed one all still say what they are."""
    src = tmp_path / "g_mod.f90"
    src.write_text(COMPUTED_ACTUALS)
    sem = semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "go")
    actuals = list(f03.Actual_Arg_Spec_List(expression).children)
    assert sem.dispatch("takes", actuals) == specific


# --- dispatch over actuals the resolver has to type for itself ---------------


TYPED_SETTERS = """\
module put_mod
  use consts_mod, only: zero_r8, n_default
  implicit none
  integer, parameter :: r8 = selected_real_kind(15)
  type params_t
    logical :: flag
    real(r8) :: ri_crit
  end type params_t
  interface put
    module procedure put_real, put_int, put_logical
  end interface put
contains
  subroutine drive(p)
    type(params_t), intent(inout) :: p
    call put('ri_crit', 0.3_r8, p)
    call put('flag', .true., p)
    call put('n', 0, p)
    call put('ri_crit', p%ri_crit, p)
    call put('flag', p%flag, p)
    call put('ri_crit', zero_r8, p)
    call put('n', n_default, p)
  end subroutine drive
  subroutine put_real(name, val, p)
    character(len=*), intent(in) :: name
    real(r8), intent(in) :: val
    type(params_t), intent(inout) :: p
    p%ri_crit = val
  end subroutine put_real
  subroutine put_int(name, val, p)
    character(len=*), intent(in) :: name
    integer, intent(in) :: val
    type(params_t), intent(inout) :: p
    p%ri_crit = real(val, r8)
  end subroutine put_int
  subroutine put_logical(name, val, p)
    character(len=*), intent(in) :: name
    logical, intent(in) :: val
    type(params_t), intent(inout) :: p
    p%flag = val
  end subroutine put_logical
end module put_mod
"""

CONSTS_MOD = """\
module consts_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(15)
  real(r8), parameter :: zero_r8 = 0.0_r8
  integer, parameter :: n_default = 4
end module consts_mod
"""

SETTER_EXPECTED = [
    "put_real",  # a real literal with a kind suffix
    "put_logical",  # a logical literal
    "put_int",  # an integer literal
    "put_real",  # a REAL component, typed through its type definition
    "put_logical",  # a LOGICAL component
    "put_real",  # a use-imported real constant
    "put_int",  # a use-imported integer constant
]


def _calls_of(src: Path, sub: str) -> list[list[Any]]:
    body = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == sub
    )
    return [list(call.children[1].children) for call in walk(body, f03.Call_Stmt)]


def test_same_arity_specifics_are_told_apart_by_the_actuals_type(tmp_path: Path) -> None:
    """CVMix's ``cvmix_put_kpp`` has REAL, INTEGER and LOGICAL specifics
    that differ only in ``val``, and the init routines call it with a
    literal, a component or a use-imported constant. A literal's kind is
    its own declaration, a component's is in its type, and a companion's
    parameter has one too; none of them constrained the call before, and
    every setter was "ambiguous between real and logical"."""
    src = tmp_path / "put_mod.f90"
    src.write_text(TYPED_SETTERS)
    consts = tmp_path / "consts_mod.f90"
    consts.write_text(CONSTS_MOD)
    companion = interface.extract(consts, kind_assumptions=KINDS)
    sem = semantics.for_subprogram(
        interface.extract(src, kind_assumptions=KINDS), "drive", companions=(companion,)
    )
    resolved = [sem.dispatch("put", actuals) for actuals in _calls_of(src, "drive")]
    assert resolved == SETTER_EXPECTED


def test_a_constants_module_types_a_use_imported_actual(tmp_path: Path) -> None:
    """The same constants reached as a *constants module* rather than as a
    companion: the frontend records their declared dtypes on the unit, and
    dispatch reads that table. A real of unstated width is still a REAL."""
    src = tmp_path / "put_mod.f90"
    src.write_text(TYPED_SETTERS)
    sem = semantics.for_subprogram(
        interface.extract(src, kind_assumptions=KINDS),
        "drive",
        imported_dtypes={"zero_r8": "real", "n_default": "int"},
    )
    resolved = [sem.dispatch("put", actuals) for actuals in _calls_of(src, "drive")]
    assert resolved == SETTER_EXPECTED


def test_a_use_imported_constant_nobody_typed_is_still_a_wildcard(tmp_path: Path) -> None:
    src = tmp_path / "put_mod.f90"
    src.write_text(TYPED_SETTERS)
    sem = semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "drive")
    calls = _calls_of(src, "drive")
    with pytest.raises(semantics.AmbiguousDispatch, match="ambiguous"):
        sem.dispatch("put", calls[5])


POINTER_ALLOCATOR = """\
module coords_mod
  implicit none
  integer, parameter :: dp = kind(1.d0)
  integer, parameter :: sp = kind(1.0)
  type geometry_t
    real(dp), dimension(:,:), pointer :: thck => null()
    real(sp), dimension(:,:), pointer :: thck_s => null()
    integer, dimension(:), pointer :: mask => null()
    real(dp), dimension(:,:,:), pointer :: flwa => null()
  end type geometry_t
  type model_t
    type(geometry_t) :: geometry
  end type model_t
  interface allocate_field
    module procedure allocate_d, allocate_s, allocate_i, allocate_d3
  end interface allocate_field
contains
  subroutine drive(model, upn)
    type(model_t), intent(inout) :: model
    integer, intent(in) :: upn
    call allocate_field(model%geometry%thck)
    call allocate_field(model%geometry%thck_s)
    call allocate_field(model%geometry%mask)
    call allocate_field(upn, model%geometry%flwa)
  end subroutine drive
  subroutine allocate_d(field)
    real(dp), dimension(:,:), pointer :: field
    allocate(field(2, 2))
    field = 0.d0
  end subroutine allocate_d
  subroutine allocate_s(field)
    real(sp), dimension(:,:), pointer :: field
    allocate(field(2, 2))
    field = 0.0
  end subroutine allocate_s
  subroutine allocate_i(field)
    integer, dimension(:), pointer :: field
    allocate(field(2))
    field = 0
  end subroutine allocate_i
  subroutine allocate_d3(nup, field)
    integer, intent(in) :: nup
    real(dp), dimension(:,:,:), pointer :: field
    allocate(field(nup, 2, 2))
    field = 0.d0
  end subroutine allocate_d3
end module coords_mod
"""


def test_a_pointer_dummy_takes_a_nested_component_of_its_rank_and_kind(tmp_path: Path) -> None:
    """CISM's ``coordsystem_allocate`` is a generic over POINTER dummies of
    ranks one to three, called some 250 times with a pointer component of
    the model object (``model%geometry%thck``). A bare component ranked
    scalar and typed nothing, so no specific matched. The component's
    declaration is in its type, two links down; dispatch follows them."""
    src = tmp_path / "coords_mod.f90"
    src.write_text(POINTER_ALLOCATOR)
    sem = semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "drive")
    calls = _calls_of(src, "drive")
    assert sem._signature(calls[0][0]) == (2, False, "float64")
    assert [sem.dispatch("allocate_field", actuals) for actuals in calls] == [
        "allocate_d",
        "allocate_s",
        "allocate_i",
        "allocate_d3",
    ]
    # ``rank`` itself keeps its scalar answer for a bare component: only
    # dispatch reads the declared shape.
    assert sem.rank(calls[0][0]) == 0


KIND_NUMBER_SPECIFICS = """\
module dist_mod
  implicit none
  interface dist
    module procedure dist_r4, dist_r8
  end interface dist
contains
  subroutine drive(x4, x8, y)
    real(4), intent(in) :: x4
    real(8), intent(in) :: x8
    real, intent(in) :: y
    real :: d
    d = dist(x4, y)
    d = dist(x8, 1.d0)
  end subroutine drive
  function dist_r4(a, b) result(d)
    real(4), intent(in) :: a, b
    real(4) :: d
    d = a - b
  end function dist_r4
  function dist_r8(a, b) result(d)
    real(8), intent(in) :: a, b
    real(8) :: d
    d = a - b
  end function dist_r8
end module dist_mod
"""


def test_a_bare_kind_number_is_the_languages_own_width(tmp_path: Path) -> None:
    """``real(4)`` is single precision by the language, not a parameter of
    some module; read as an unresolved kind it made every default-real
    actual of WW3's ``w3gsrumd`` a wildcard between a ``_r4`` and a
    ``_r8`` specific."""
    assert interface.dtype_of("REAL", "4", {}) == "float32"
    assert interface.dtype_of("REAL", "8", {}) == "float64"
    src = tmp_path / "dist_mod.f90"
    src.write_text(KIND_NUMBER_SPECIFICS)
    sem = semantics.for_subprogram(interface.extract(src, kind_assumptions=KINDS), "drive")
    references = [
        n
        # fparser spells an unknown call three ways depending on its
        # arguments; the emitter meets all of them and so does dispatch.
        for n in walk(parse(src), (f03.Part_Ref, f03.Function_Reference, f03.Structure_Constructor))
        if str(n.children[0]).lower() == "dist"
    ]
    assert [sem.dispatch("dist", list(n.children[1].children)) for n in references] == [
        "dist_r4",
        "dist_r8",
    ]


# --- call binding across same-named entities ---------------------------------


OWN_ROUTINE = """\
module tendency_mod
  use ciso_mod, only: ciso_compute
  implicit none
  type share_t
    real(8) :: set_terms
  end type share_t
contains
  subroutine drive(poc, pop, share)
    real(8), intent(inout) :: poc(:), pop(:)
    type(share_t), intent(inout) :: share
    call set_terms(poc, pop, share%set_terms)
    call ciso_compute(poc)
  end subroutine drive
  subroutine set_terms(poc, pop, total)
    real(8), intent(inout) :: poc(:), pop(:)
    real(8), intent(out) :: total
    total = sum(poc) + sum(pop)
  end subroutine set_terms
end module tendency_mod
"""

SIBLING_ROUTINE = """\
module ciso_mod
  implicit none
contains
  subroutine ciso_compute(poc)
    real(8), intent(inout) :: poc(:)
    call set_terms(poc)
  end subroutine ciso_compute
  subroutine set_terms(poc_ciso)
    real(8), intent(inout) :: poc_ciso(:)
    poc_ciso = 0.d0
  end subroutine set_terms
end module ciso_mod
"""


def test_the_modules_own_procedure_outranks_a_same_named_siblings(tmp_path: Path) -> None:
    """MARBL's interior-tendency module and its carbon-isotope sibling each
    define ``set_surface_particulate_terms`` -- ten formals against two --
    and the sibling is a companion. Merging the companions' procedures
    over the module's own bound the sibling's, and the whole body was
    refused with "more actuals (10) than formals (2)". The module's own
    procedure is what a call in it means; the sibling's is what a call in
    the sibling means; and the refusal, when there is one, names both."""
    src = tmp_path / "tendency_mod.f90"
    src.write_text(OWN_ROUTINE)
    sibling = tmp_path / "ciso_mod.f90"
    sibling.write_text(SIBLING_ROUTINE)
    companion = interface.extract(sibling, kind_assumptions=KINDS)
    sem = semantics.for_subprogram(
        interface.extract(src, kind_assumptions=KINDS), "drive", companions=(companion,)
    )
    assert [a["name"] for a in sem.procedures["set_terms"]["args"]] == ["poc", "pop", "total"]
    assert sem.procedure_origins["set_terms"] == ["tendency_mod", "ciso_mod"]
    assert sem.also_defined_in("set_terms") == ["ciso_mod"]
    # The same-named component of ``share_t`` is not a candidate at all.
    assert sem.component("share", "set_terms")["dtype"] == "float64"
    # From the sibling's side, its own two-formal routine is the one bound.
    sibling_sem = semantics.for_subprogram(
        companion,
        "ciso_compute",
        companions=(interface.extract(src, kind_assumptions=KINDS),),
    )
    assert [a["name"] for a in sibling_sem.procedures["set_terms"]["args"]] == ["poc_ciso"]
