"""Language-level facts the Fortran analysis must report.

Separate from ``test_fortran_frontend.py``, which tests the ``Frontend``
contract. These test what the analysis *says about Fortran*, on the smallest
source that exercises each rule.

Every case here was found by diffing this package against the pipeline it was
migrated from, run over ~500KB of real CAM source. That corpus lives in a
domain repository and cannot ship with the engine -- so the behaviours it
surfaced are pinned here on synthetic source instead, which is where a language
fact belongs anyway. Without this file, the coverage would leave with the
corpus.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran import chunk, constants, expr, interface, use
from recast.fortran._parse import f03, parse, walk

KINDS = {"wp_r8": "float64", "wp_r4": "float32", "wp_i8": "int64"}
"""What the fixtures' own precision module would have said, supplied the way
the frontend documents: a kind the tree use-imports from a file it does not
contain."""


STATE = """\
module state_mod
  implicit none
  real, allocatable :: table(:)
  integer :: counter
  real :: threshold
contains
  subroutine setup(n)
    integer, intent(in) :: n
    allocate(table(n))
    counter = 0
  end subroutine setup

  subroutine teardown
    deallocate(table)
  end subroutine teardown

  subroutine bump
    if (counter > threshold) counter = counter + 1
  end subroutine bump
end module state_mod
"""

SHAPES = """\
module shapes_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
  integer, parameter :: rk = selected_real_kind(12)
  integer, parameter :: sk = selected_real_kind(6)

  type grid_t
    real(r8), allocatable :: lat(:)
    real(r8), pointer :: lon(:)
    real(r8) :: dx
  end type grid_t

  interface swap
    module procedure swap_int, swap_real
  end interface swap
contains
  function profile(n, a, b) result(p)
    integer, intent(in) :: n
    real(r8), intent(in) :: a(n)
    real(r8), intent(in) :: b(:)
    real(r8), allocatable :: c(:)
    real(r8) :: p(n)
    real(mystery) :: scratch
    p = a + b
  end function profile

  subroutine swap_int(i, j)
    integer, intent(inout) :: i, j
  end subroutine swap_int

  subroutine swap_real(x, y)
    real(r8), intent(inout) :: x, y
  end subroutine swap_real
end module shapes_mod
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


# --- module state effects ----------------------------------------------------


def test_deallocate_is_a_write_not_a_read(tmp_path: Path) -> None:
    """``deallocate(table)`` sets the allocation status to unallocated, which a
    translation spells ``table = None``. The pipeline this was migrated from
    counted it as a read, which put the one statement that destroys module
    state on the wrong side of every read/write gate."""
    record = interface.extract(_write(tmp_path, "state.f90", STATE), kind_assumptions=KINDS)
    subs = {s["name"]: s for s in record["subprograms"]}
    assert subs["teardown"]["module_state_written"] == ["table"]
    assert subs["teardown"]["module_state_read"] == []


def test_module_state_and_parameters_are_separated(tmp_path: Path) -> None:
    record = interface.extract(_write(tmp_path, "state.f90", STATE), kind_assumptions=KINDS)
    assert {s["name"] for s in record["module_state"]} == {"table", "counter", "threshold"}
    assert record["module_parameters"] == []


def test_a_read_in_a_condition_counts(tmp_path: Path) -> None:
    """Reads outside assignments are still reads. A kernel whose behaviour
    depends on module state it never assigns still cannot be called in
    isolation."""
    record = interface.extract(_write(tmp_path, "state.f90", STATE), kind_assumptions=KINDS)
    bump = {s["name"]: s for s in record["subprograms"]}["bump"]
    assert "threshold" in bump["module_state_read"]
    assert bump["module_state_written"] == ["counter"]


# --- shapes, kinds, derived types --------------------------------------------


def test_explicit_and_assumed_bounds_are_distinguished(tmp_path: Path) -> None:
    """``ub`` of ``None`` means the bound has to be recovered at call time.
    Collapsing the two makes an assumed-shape dummy look allocatable-free and a
    generated wrapper allocate the wrong thing."""
    record = interface.extract(_write(tmp_path, "shapes.f90", SHAPES), kind_assumptions=KINDS)
    args = {a["name"]: a for a in record["subprograms"][0]["args"]}
    assert args["a"]["dims"] == [{"lb": "1", "ub": "n"}]
    assert args["b"]["dims"] == [{"lb": "1", "ub": None}]


def test_an_array_valued_function_reports_its_result_shape(tmp_path: Path) -> None:
    record = interface.extract(_write(tmp_path, "shapes.f90", SHAPES), kind_assumptions=KINDS)
    profile = record["subprograms"][0]
    assert profile["result"] == "p"
    assert profile["result_dtype"] == "float64"
    assert profile["result_dims"] == [{"lb": "1", "ub": "n"}]


def test_derived_type_components_report_allocatable_and_pointer(tmp_path: Path) -> None:
    """Both change what a translation has to emit before first use, and neither
    is recoverable from the dtype."""
    record = interface.extract(_write(tmp_path, "shapes.f90", SHAPES), kind_assumptions=KINDS)
    grid = record["types"]["grid_t"]
    assert (grid["lat"]["allocatable"], grid["lat"]["pointer"]) == (True, False)
    assert (grid["lon"]["allocatable"], grid["lon"]["pointer"]) == (False, True)
    assert (grid["dx"]["allocatable"], grid["dx"]["pointer"]) == (False, False)


def test_public_types_follow_the_type_statement_and_the_module_default(tmp_path: Path) -> None:
    """A reference wrapper that spells a derived-type dummy component by
    component has to ``use`` the type, so which types the module exports is
    a fact the record carries. ``type, public :: t`` decides on the type
    statement, which the ``Access_Stmt`` walk behind ``public`` never sees;
    a type saying nothing follows the module's default and its lists."""
    hidden = _write(
        tmp_path,
        "hidden.f90",
        """\
module hidden_mod
  implicit none
  private
  public :: listed_t
  type, public :: marked_t
    real :: a
  end type marked_t
  type :: listed_t
    real :: b
  end type listed_t
  type :: quiet_t
    real :: c
  end type quiet_t
end module hidden_mod
""",
    )
    assert interface.extract(hidden)["public_types"] == ["listed_t", "marked_t"]
    open_ = _write(
        tmp_path,
        "open.f90",
        """\
module open_mod
  implicit none
  type :: shown_t
    real :: a
  end type shown_t
  type, private :: kept_t
    real :: b
  end type kept_t
end module open_mod
""",
    )
    assert interface.extract(open_)["public_types"] == ["shown_t"]


def test_a_component_carries_a_shape_spelled_on_the_dimension_attribute(tmp_path: Path) -> None:
    """``real, dimension(4) :: edge`` says what ``real :: edge(4)`` says, and
    reading only the second reported the component as a scalar -- not a
    refusal but a wrong answer, which every reader of the record inherits.
    Where an entity carries its own shape it wins, because Fortran lets
    ``dimension(4) :: a, b(7)`` give the two different ones."""
    src = _write(
        tmp_path,
        "comps.f90",
        """\
module comp_mod
  implicit none
  type box_t
    real, dimension(4) :: viaattr
    real :: viaentity(4)
    real, dimension(4) :: shared, own(7)
    real, dimension(:), allocatable :: dyn
  end type box_t
end module comp_mod
""",
    )
    box = interface.extract(src)["types"]["box_t"]
    four = [{"lb": "1", "ub": "4"}]
    assert box["viaattr"]["dims"] == four
    assert box["viaentity"]["dims"] == four
    assert box["shared"]["dims"] == four
    assert box["own"]["dims"] == [{"lb": "1", "ub": "7"}]
    assert box["dyn"]["dims"] == [{"lb": "1", "ub": None}], "a deferred shape is still rank 1"


def test_kinds_resolve_from_both_a_use_rename_and_selected_real_kind(tmp_path: Path) -> None:
    record = interface.extract(_write(tmp_path, "shapes.f90", SHAPES), kind_assumptions=KINDS)
    assert record["kind_map"]["r8"] == "float64", "use precision_mod, only: r8 => wp_r8"
    assert record["kind_map"]["rk"] == "float64", "selected_real_kind(12)"
    assert record["kind_map"]["sk"] == "float32", "selected_real_kind(6)"


def test_an_unresolvable_kind_is_named_not_defaulted(tmp_path: Path) -> None:
    """A silently wrong precision is the one error this stage can cause that no
    downstream type check catches -- it surfaces much later as a tolerance
    failure nobody can attribute."""
    record = interface.extract(_write(tmp_path, "shapes.f90", SHAPES), kind_assumptions=KINDS)
    locals_ = {loc["name"]: loc for loc in record["subprograms"][0]["locals"]}
    assert locals_["scratch"]["dtype"] == "UNKNOWN_REAL_KIND(mystery)"


LOCAL_KINDS = """\
module local_kinds_mod
  use precision_mod, only: r4 => wp_r4
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
contains
  subroutine single(x, n)
    integer, parameter :: rk = r4
    integer, parameter :: n_max = 4
    real(rk), intent(in) :: x
    integer, intent(out) :: n
    n = n_max
  end subroutine single

  subroutine double(x, z)
    integer, parameter :: wk = r8
    integer, parameter :: rk = wk
    real(rk), intent(in) :: x
    complex(rk), intent(out) :: z
    real(rk) :: y
    y = x
    z = cmplx(y, y, rk)
  end subroutine double

  subroutine outright(x)
    integer, parameter :: rk = 8
    real(rk), intent(inout) :: x
    x = x
  end subroutine outright
end module local_kinds_mod
"""


def test_a_routine_local_kind_parameter_types_the_routine(tmp_path: Path) -> None:
    """``integer, parameter :: rk = r4`` inside a routine is a kind alias of
    that scope: ``real(rk)`` resolves through it, to the module's kind, the
    extension's assumption, or a kind spelled outright, and through a chain
    of local aliases. Unresolved, it was ``UNKNOWN_REAL_KIND(rk)`` and every
    consumer read that as a double -- for the single kind, a silent
    widening (#97). A count is not a kind: ``n_max = 4`` is not taken."""
    source = _write(tmp_path, "local_kinds.f90", LOCAL_KINDS)
    record = interface.extract(source, kind_assumptions=KINDS)
    subs = {sub["name"]: sub for sub in record["subprograms"]}
    assert subs["single"]["kind_map"] == {"rk": "float32"}
    assert subs["single"]["args"][0]["dtype"] == "float32"
    assert subs["double"]["kind_map"] == {"wk": "float64", "rk": "float64"}
    assert {a["name"]: a["dtype"] for a in subs["double"]["args"]} == {
        "x": "float64",
        "z": "complex128",
    }
    assert subs["double"]["locals"][0]["dtype"] == "float64"
    assert subs["outright"]["kind_map"] == {"rk": "float64"}
    assert subs["outright"]["args"][0]["dtype"] == "float64"
    # The module's own map is untouched by a routine's aliases.
    assert "rk" not in record["kind_map"]


def test_kind_assumptions_supply_what_the_tree_does_not_contain(tmp_path: Path) -> None:
    """The same knob as intent overrides, for the same reason: the fact is real,
    the source does not state it, and the frontend must not invent it."""
    src = _write(tmp_path, "shapes.f90", SHAPES.replace("r8 => wp_r8", "r8 => other_r8"))
    assert interface.extract(src, kind_assumptions=KINDS)["kind_map"].get("r8") is None
    assumed = interface.extract(src, kind_assumptions={"other_r8": "float64"})
    assert assumed["kind_map"]["r8"] == "float64"


SPELLINGS = """\
module spellings_mod
  use, intrinsic :: iso_fortran_env
  implicit none
  integer, parameter :: rk = real64
  integer, parameter :: wp = rk
  integer, parameter :: sp = real32
  integer, parameter :: qp = real128
  integer, parameter :: dp = kind(0.d0)
  integer, parameter :: def = kind(1.0)
  integer, parameter :: big = selected_int_kind(18)
  integer, parameter :: small = selected_int_kind(9)
contains
  subroutine spelled(a, b, c, n, m)
    real(wp), intent(in) :: a
    real(dp), intent(in) :: b
    real(qp), intent(in) :: c
    integer(big), intent(in) :: n
    integer(small), intent(in) :: m
  end subroutine spelled
end module spellings_mod
"""


def test_kinds_spelled_by_iso_fortran_env_resolve(tmp_path: Path) -> None:
    """``real64`` is how Fortran written since 2008 spells a double, and a
    frontend that only reads ``selected_real_kind`` leaves every argument of
    such a module untyped -- which reaches the f2py oracle as a dummy it
    cannot declare, and drops the subprogram out of the bit-exact gate."""
    record = interface.extract(_write(tmp_path, "spellings.f90", SPELLINGS))
    assert record["kind_map"]["rk"] == "float64"
    assert record["kind_map"]["sp"] == "float32"
    assert record["kind_map"]["dp"] == "float64", "kind(0.d0)"
    assert record["kind_map"]["def"] == "float32", "kind(1.0) is default real"


RENAMED = """\
module renamed_mod
  use iso_fortran_env, only: wp => real64
  implicit none
contains
  subroutine renamed(a, n)
    real(wp), intent(in) :: a
    integer, intent(in) :: n
  end subroutine renamed
end module renamed_mod
"""


def test_a_kind_renamed_from_iso_fortran_env_resolves(tmp_path: Path) -> None:
    """``use iso_fortran_env, only: wp => real64`` is how a modern file names
    its working precision, and the module is intrinsic -- no source declares
    ``real64``, so it is in no supplied kind table. Left unresolved, every
    ``real(wp)`` reaches the f2py oracle as a dummy it cannot spell and the
    whole module drops out of the bit-exact gate."""
    record = interface.extract(_write(tmp_path, "renamed.f90", RENAMED))
    assert record["kind_map"]["wp"] == "float64"
    args = {a["name"]: a for a in record["subprograms"][0]["args"]}
    assert args["a"]["dtype"] == "float64"


def test_another_module_s_real64_is_its_own(tmp_path: Path) -> None:
    """The intrinsic names are read only for a ``use`` of the intrinsic
    module. A kinds module of somebody's own that happens to export
    ``real64`` says what it says, and this must not answer for it."""
    source = RENAMED.replace("use iso_fortran_env, only:", "use local_kinds, only:")
    record = interface.extract(_write(tmp_path, "local.f90", source))
    assert "wp" not in record["kind_map"]


def test_a_kind_named_after_another_kind_resolves(tmp_path: Path) -> None:
    """``wp = rk`` where ``rk = real64``. Both are module parameters, and the
    alias is often declared before the thing it aliases, so one pass down the
    declarations is not enough."""
    record = interface.extract(_write(tmp_path, "spellings.f90", SPELLINGS))
    assert record["kind_map"]["wp"] == "float64"
    args = {a["name"]: a for a in record["subprograms"][0]["args"]}
    assert args["a"]["dtype"] == "float64"


def test_real128_stays_unresolved(tmp_path: Path) -> None:
    """numpy has no portable 128-bit float. Reporting float64 for one would be
    exactly the silent precision loss the UNKNOWN marker exists to prevent."""
    record = interface.extract(_write(tmp_path, "spellings.f90", SPELLINGS))
    assert "qp" not in record["kind_map"]
    args = {a["name"]: a for a in record["subprograms"][0]["args"]}
    assert args["c"]["dtype"] == "UNKNOWN_REAL_KIND(qp)"


def test_integer_kinds_are_read_by_width_not_assumed_default(tmp_path: Path) -> None:
    """``selected_int_kind(18)`` does not fit in 32 bits. An unresolvable
    integer kind still reports the default -- that is where the pipeline
    stood -- but a resolvable one is not thrown away."""
    record = interface.extract(_write(tmp_path, "spellings.f90", SPELLINGS))
    args = {a["name"]: a for a in record["subprograms"][0]["args"]}
    assert args["n"]["dtype"] == "int64"
    assert args["m"]["dtype"] == "int32"


def test_a_real_does_not_take_its_kind_from_an_integer_kind_parameter(tmp_path: Path) -> None:
    """One kind map holds both widths now. Reading it without the base type
    would turn ``real(big)`` into an int64 argument."""
    record = interface.extract(_write(tmp_path, "spellings.f90", SPELLINGS))
    assert interface.dtype_of("REAL", "big", record["kind_map"]) == "UNKNOWN_REAL_KIND(big)"


def test_a_complex_takes_its_dtype_from_its_real_kind() -> None:
    """``complex(kind = core_rknd)`` is two float64s and reads as complex128;
    the default complex is single like the default real; a kind nothing
    resolves is an UNKNOWN marker, not a float64 by default (#20)."""
    kinds = {"core_rknd": "float64", "sp": "float32"}
    assert interface.dtype_of("COMPLEX", "core_rknd", kinds) == "complex128"
    assert interface.dtype_of("COMPLEX", "8", {}) == "complex128"
    assert interface.dtype_of("COMPLEX", "sp", kinds) == "complex64"
    assert interface.dtype_of("COMPLEX", "", {}) == "complex64"
    assert interface.dtype_of("DOUBLE COMPLEX", None, {}) == "complex128"
    assert interface.dtype_of("COMPLEX", "big", kinds) == "UNKNOWN_COMPLEX_KIND(big)"


def test_an_assumed_size_dummy_has_the_rank_it_was_declared_with(tmp_path: Path) -> None:
    """``dx(*)`` is one dimension. fparser hangs two ``None`` children off the
    node, and a walk that descends into them reports rank 2 -- which the
    read/write check then refuses as a sequence-association rank mismatch, and
    the f2py wrapper declares as ``dx(None, None)``, which is not Fortran."""
    src = _write(
        tmp_path,
        "blas.f90",
        """\
module blas_mod
  implicit none
contains
  subroutine dscal(n, da, dx, work)
    integer, intent(in) :: n
    real, intent(in) :: da
    real, intent(inout) :: dx(*)
    real, intent(inout) :: work(3, *)
  end subroutine dscal
end module blas_mod
""",
    )
    args = {a["name"]: a for a in interface.extract(src)["subprograms"][0]["args"]}
    # The assumed-size dimension carries a marker: its ``ub`` of None is
    # otherwise indistinguishable from an assumed-shape ``(:)``, and only
    # assumed-size means the caller owns storage the callee cannot size.
    assert args["dx"]["dims"] == [{"lb": "1", "ub": None, "assumed_size": True}]
    assert args["work"]["dims"] == [
        {"lb": "1", "ub": "3"},
        {"lb": "1", "ub": None, "assumed_size": True},
    ]


def test_generic_interfaces_map_to_their_specific_procedures(tmp_path: Path) -> None:
    record = interface.extract(_write(tmp_path, "shapes.f90", SHAPES), kind_assumptions=KINDS)
    assert record["generics"] == {"swap": ["swap_int", "swap_real"]}


# --- the zero-literal rule ---------------------------------------------------

LITERALS = """\
module lit_mod
  implicit none
  integer, parameter :: pcols = 16
contains
  subroutine work(x, n)
    real, intent(inout) :: x(:)
    integer, intent(in) :: n
    real :: buffer(pcols, 5)
    integer :: i
    do i = 1, n
      x(i) = x(i) * 2 + 0.5
      if (x(i) > 273.15) x(i) = 1.0e12
      x(i) = x(i) + 273.15_r8
    end do
  end subroutine work
end module lit_mod
"""


def test_structural_literals_are_left_alone(tmp_path: Path) -> None:
    """``do i = 1, n`` and ``* 2`` are structure, not physics. Hoisting them
    would bury the constants that matter in noise."""
    got = constants.extract(_write(tmp_path, "lit.f90", LITERALS))
    values = {e["value"] for e in got["hoisted_literals"].values()}
    assert not {"1", "2", "0.5"} & values


def test_physical_literals_are_hoisted_to_deterministic_names(tmp_path: Path) -> None:
    """Deterministic because both sides of a differential check have to be able
    to point at the same constant by the same name."""
    got = constants.extract(_write(tmp_path, "lit.f90", LITERALS))
    assert got["hoisted_literals"]["F32_273P15"]["value"] == "273.15"
    assert got["hoisted_literals"]["F32_1P0E12"]["value"] == "1.0e12"
    assert got["literal_map"]["work"]["273.15"] == "F32_273P15"


def test_a_default_kind_literal_is_a_different_constant_from_a_suffixed_one(
    tmp_path: Path,
) -> None:
    """``273.15`` is default REAL -- single precision -- and the value the
    program sees is that single promoted, 273.1499938964844. ``273.15_r8``
    is 273.15. Same digits, different numbers, so different names."""
    got = constants.extract(_write(tmp_path, "lit.f90", LITERALS))
    assert got["hoisted_literals"]["F32_273P15"]["value"] == "273.15"
    assert got["hoisted_literals"]["F_273P15"]["value"] == "273.15"
    assert got["literal_map"]["work"]["273.15_r8"] == "F_273P15"


def test_declaration_bounds_are_hoisted_too(tmp_path: Path) -> None:
    """The prologue that allocates ``buffer(pcols, 5)`` has to name the 5."""
    got = constants.extract(_write(tmp_path, "lit.f90", LITERALS))
    assert "I_5" in got["hoisted_literals"]
    assert any(loc.endswith(":decl") for loc in got["hoisted_literals"]["I_5"]["locations"])


def test_local_parameter_initializers_are_hoisted_too(tmp_path: Path) -> None:
    """``cos(94.0_wp*deg2rad)`` sits in the specification part, where the
    execution-part sweep never looks. The prologue re-renders it as a local
    assignment and needs a name for the 94.0 the way any statement would;
    a bare or whitelisted literal is still left alone."""
    src = """\
module rot_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
  real(wp), parameter :: deg2rad = acos(-1.0_wp) / 180.0_wp
contains
  subroutine rot(x)
    real(wp), intent(inout) :: x
    real(wp), parameter :: cosr = cos(94.0_wp * deg2rad)
    real(wp), parameter :: small = 10.0_wp**int(log(epsilon(1.0_wp)))
    real(wp), parameter :: half = 0.5_wp
    real(wp), parameter :: plain = 3.5_wp
    parameter (twist = sin(86.0_wp * deg2rad))
    real(wp) :: twist
    x = x * cosr + small + half + plain + twist
  end subroutine rot
end module rot_mod
"""
    got = constants.extract(_write(tmp_path, "rot.f90", src))
    hoisted = got["hoisted_literals"]
    assert got["literal_map"]["rot"]["94.0_wp"] == "F_94P0"
    assert got["literal_map"]["rot"]["10.0_wp"] == "F_10P0"
    assert got["literal_map"]["rot"]["86.0_wp"] == "F_86P0"
    for name in ("F_94P0", "F_10P0", "F_86P0"):
        assert hoisted[name]["locations"] == ["rot:param"]
    # The module-level initializer is the constants file's alone: not hoisted.
    assert "F_180P0" not in hoisted
    # Whitelisted values keep being written out where they are read.
    assert "0.5_wp" not in got["literal_map"]["rot"]
    assert "1.0_wp" not in got["literal_map"]["rot"]


def test_an_unclassifiable_initializer_refuses(tmp_path: Path) -> None:
    """An initializer over a name nothing defines is reported as unresolved
    rather than approximated."""
    src = """\
module refuse_mod
  implicit none
  real(8), parameter :: derived = mystery_constant * 2.0d0
end module refuse_mod
"""
    rec = constants.extract(_write(tmp_path, "refuse.f90", src))["module_parameters"][0]
    assert rec["kind"] == "skip"
    assert "mystery_constant" in rec["payload"], "the refusal names what it could not resolve"

    # Telling it the name comes from a sibling translation turns the refusal
    # into a resolvable expression, without the frontend having gone looking
    # for a generated file to import.
    known = constants.extract(
        _write(tmp_path, "refuse.f90", src), extern_names={"mystery_constant"}
    )["module_parameters"][0]
    assert known["kind"] == "expr"
    assert {"t": "ref", "v": "mystery_constant", "dtype": None} in known["payload"]


# --- one expression, two languages -------------------------------------------

CONSTS_A = """\
module phys_a
  implicit none
  real, parameter :: pi = 3.14159265358979
  real, parameter :: two_pi = 2.0 * pi
end module phys_a
"""

CONSTS_B = """\
module phys_b
  implicit none
  real, parameter :: r_earth = 6.371e6
  real, parameter :: circumference = two_pi * r_earth
end module phys_b
"""


def test_one_tree_renders_the_same_arithmetic_in_two_languages(tmp_path: Path) -> None:
    """The reason ``Expr`` exists. The ancestor of this code printed the same
    initializer twice, once as Fortran and once as Python, so that a stand-in
    module and a translated constants file would agree; two independently
    written printers is exactly how they stop agreeing. A fold over one tree
    cannot drift, because grouping is decided in ``render`` and not in either
    callback."""
    _write(tmp_path, "a.f90", CONSTS_A)
    _write(tmp_path, "b.f90", CONSTS_B)
    resolved = use.resolve(["circumference"], [tmp_path / "a.f90", tmp_path / "b.f90"])
    tree = {r["name"]: r["expr"] for r in resolved}["two_pi"]

    fortran = expr.render(tree, real=lambda t: f"{t}_r8", integer=str, name=str)
    python = expr.render(tree, real=str, integer=str, name=lambda n: f"C.{n}")
    assert fortran == "(2.0_r8 * pi)"
    assert python == "(2.0 * C.pi)"


def test_use_resolution_orders_dependencies_first(tmp_path: Path) -> None:
    """Safe to emit or evaluate top to bottom, across files."""
    _write(tmp_path, "a.f90", CONSTS_A)
    _write(tmp_path, "b.f90", CONSTS_B)
    resolved = use.resolve(["circumference"], [tmp_path / "a.f90", tmp_path / "b.f90"])
    order = [r["name"] for r in resolved]
    assert order.index("pi") < order.index("two_pi") < order.index("circumference")
    assert order.index("r_earth") < order.index("circumference")


def test_a_transitively_pulled_constant_is_marked_as_such(tmp_path: Path) -> None:
    _write(tmp_path, "a.f90", CONSTS_A)
    _write(tmp_path, "b.f90", CONSTS_B)
    resolved = use.resolve(["circumference"], [tmp_path / "a.f90", tmp_path / "b.f90"])
    got = {r["name"]: r for r in resolved}
    assert got["circumference"]["requested"] is True
    assert got["pi"]["requested"] is False


def test_a_missing_constant_fails_rather_than_vanishing(tmp_path: Path) -> None:
    """A physical constant that silently becomes undefined downstream costs far
    more to diagnose than a failure here that names it."""
    _write(tmp_path, "a.f90", CONSTS_A)
    with pytest.raises(use.UnresolvedConstant, match="gravit"):
        use.resolve(["gravit"], [tmp_path / "a.f90"])


def test_an_initializer_too_rich_to_model_refuses(tmp_path: Path) -> None:
    """These are sums, products and powers over literals, and the intrinsics
    both sides fold to the same bits. A transcendental is not approximated,
    it is declined: gfortran folds ``exp`` with MPFR and libm need not agree
    in the last bit."""
    src = """\
module rich_mod
  implicit none
  real, parameter :: weird = exp(2.0)
end module rich_mod
"""
    _write(tmp_path, "rich.f90", src)
    with pytest.raises(expr.UnsupportedExpression):
        use.resolve(["weird"], [tmp_path / "rich.f90"])


CONSTS_INTRINSIC = """\
module tol_mod
  implicit none
  integer, parameter :: r8 = 8
  real(r8), parameter :: pi = 3.14159265358979_r8
  real(r8), parameter :: eps = max( 1.0e-10_r8, epsilon(pi) )
  real(r8), parameter :: tol = max( 1.e-10_r8, epsilon(tol) )
  real(r8), parameter :: three = real( 3, kind = r8 )
  real(r8), parameter :: root = sqrt( 2.0_r8 )
  integer, parameter :: half = int( 7.9_r8 ) / 2
end module tol_mod
"""


def test_intrinsic_calls_in_initializers_fold_the_same_on_both_sides(tmp_path: Path) -> None:
    """CLUBB's ``eps = max( 1.0e-10, epsilon(pi) )`` (constants_clubb) and
    ``bicgstab_tol = max( 1.e-10, epsilon(bicgstab_tol) )``: a whitelist of
    intrinsics the compiler and NumPy fold to the same value, including the
    one legal self-reference, a kind inquiry on the constant being declared."""
    import numpy as np

    from recast.transform.numpy.constants import use_constants_module

    _write(tmp_path, "tol.f90", CONSTS_INTRINSIC)
    resolved = use.resolve(["eps", "tol", "three", "root", "half"], [tmp_path / "tol.f90"])
    got = {r["name"]: r["expr"] for r in resolved}
    assert got["eps"].kind == "call" and got["eps"].text == "max"
    # The self-reference is gone from the tree, so it is not a dependency.
    assert "tol" not in expr.names_used(got["tol"])
    scope: dict[str, object] = {}
    exec(use_constants_module(resolved, "tol_mod"), scope)  # generated text under test
    assert scope["EPS"] == np.float64(1.0e-10)
    assert scope["TOL"] == np.float64(1.0e-10)
    assert scope["THREE"] == np.float64(3.0) and type(scope["THREE"]) is np.float64
    assert scope["ROOT"] == np.sqrt(np.float64(2.0))
    assert scope["HALF"] == 3


def test_a_renderer_without_a_call_spelling_refuses_a_call(tmp_path: Path) -> None:
    _write(tmp_path, "tol.f90", CONSTS_INTRINSIC)
    resolved = use.resolve(["eps"], [tmp_path / "tol.f90"])
    tree = {r["name"]: r["expr"] for r in resolved}["eps"]
    with pytest.raises(expr.UnsupportedExpression):
        expr.render(tree, real=str, integer=str, name=str)


def test_a_conversion_to_single_is_folded_at_single(tmp_path: Path) -> None:
    """``real( 3, kind = sp )`` with ``sp = 4`` is a single-precision value;
    the fold used to refuse it for want of a 32-bit spelling. It has one:
    the conversion is ``np.float32`` and the constant, declared single, is
    rounded to single before it is widened -- exactly what the compiler
    stores."""
    import numpy as np

    from recast.transform.numpy.constants import use_constants_module

    src = """\
module sp_mod
  implicit none
  integer, parameter :: sp = 4
  real(sp), parameter :: x = real( 3, kind = sp )
  real(sp), parameter :: tenth = 0.1
  real(8), parameter :: promoted = 0.1
  real(8), parameter :: exact = 0.1d0
end module sp_mod
"""
    _write(tmp_path, "sp.f90", src)
    resolved = use.resolve(["x", "tenth", "promoted", "exact"], [tmp_path / "sp.f90"])
    text = use_constants_module(resolved, "sp_mod")
    scope: dict[str, object] = {}
    exec(text, scope)  # generated text under test
    assert scope["X"] == np.float64(3.0) and "np.float32(3)" in text
    assert scope["TENTH"] == np.float64(np.float32(0.1)) != np.float64(0.1)
    assert scope["PROMOTED"] == np.float64(np.float32(0.1)), "default real, then widened"
    assert scope["EXACT"] == np.float64(0.1)


def test_a_kind_nothing_defines_refuses_the_fold(tmp_path: Path) -> None:
    """``real( 3, kind = wp )`` where no source and no assumption says what
    ``wp`` is: the fold does not guess a width. Told by ``kind_assumptions``,
    it folds at that width."""
    src = """\
module wp_mod
  implicit none
  real(8), parameter :: x = real( 3, kind = wp )
  real(8), parameter :: e = epsilon( 1.0_wp )
end module wp_mod
"""
    _write(tmp_path, "wp.f90", src)
    with pytest.raises(expr.UnsupportedExpression, match="wp"):
        use.resolve(["x"], [tmp_path / "wp.f90"])
    with pytest.raises(expr.UnsupportedExpression, match="wp"):
        use.resolve(["e"], [tmp_path / "wp.f90"])
    resolved = use.resolve(["x", "e"], [tmp_path / "wp.f90"], {"wp": "float32"})
    assert {r["name"]: r["expr"].dtype for r in resolved} == {"x": "float32", "e": "float32"}


def test_a_fold_the_compiler_does_in_single_is_folded_in_single_through_use(tmp_path: Path) -> None:
    """``0.1 * 3`` in a double constant: a default-real operand and an
    integer (promoted to single, not double) are multiplied in single by
    the compiler, then stored widened; ``0.1 * 3.0`` in a single constant
    likewise. The fold evaluates them in NumPy float32 (``fold32``), never
    in double. One default-real literal beside a double is exact, and
    stays."""
    import numpy as np

    from recast.transform.numpy.constants import use_constants_module

    src = """\
module mix_mod
  implicit none
  real(8), parameter :: pi = 3.141592653589793d0
  real(8), parameter :: fine = 0.5 * pi
  real(8), parameter :: coarse = 0.1 * 3
  real(4), parameter :: single = 0.1 * 3.0
end module mix_mod
"""
    _write(tmp_path, "mix.f90", src)
    fine = use.resolve(["fine"], [tmp_path / "mix.f90"])
    assert "np.float32('0.5')" in use_constants_module(fine, "mix_mod")
    want = np.float64(np.float32(np.float32(0.1) * np.float32(3)))
    for name in ("coarse", "single"):
        table = use_constants_module(use.resolve([name], [tmp_path / "mix.f90"]), "mix_mod")
        scope: dict[str, object] = {}
        exec(table, scope)
        assert scope[name.upper()] == want, table


# --- block boundaries as shared vocabulary -----------------------------------


def test_chunking_gives_one_id_per_statement_or_whole_construct(tmp_path: Path) -> None:
    """Every later stage -- translation, instrumentation, read/write sets --
    addresses code by these ids, so a construct must be one block and not one
    block per statement inside it."""
    src = _write(tmp_path, "lit.f90", LITERALS)
    sub = walk(parse(src), f03.Subroutine_Subprogram)[0]
    blocks = chunk.blocks_of(sub, LITERALS.splitlines())
    assert [b["id"] for b in blocks] == ["B001"]
    assert blocks[0]["type"] == "Block_Nonlabel_Do_Construct"
    assert blocks[0]["known_type"] is True
    assert "end do" in blocks[0]["fortran"].lower(), "the whole construct, not its first line"


# --- local parameters, both spellings ----------------------------------------

LOCAL_PARAMS = """\
module local_mod
  implicit none
contains
  subroutine work(x)
    real, intent(inout) :: x
    real, parameter :: alpha = 0.61
    real :: beta
    parameter (beta = 9.80616)
    x = x * alpha + beta
  end subroutine work
end module local_mod
"""


def test_local_parameters_are_found_in_both_declaration_forms(tmp_path: Path) -> None:
    """F77's separate ``parameter (beta = ...)`` statement is still in the
    sources being modernized, and a constant missed there reappears as a bare
    magic number in the translation."""
    record = interface.extract(_write(tmp_path, "local.f90", LOCAL_PARAMS), kind_assumptions=KINDS)
    params = {p["name"]: p for p in record["subprograms"][0]["local_parameters"]}
    assert set(params) == {"alpha", "beta"}
    assert params["beta"]["init_expr"] == "9.80616"
    assert "beta" not in {loc["name"] for loc in record["subprograms"][0]["locals"]}, (
        "a named constant is not a local variable"
    )


def test_local_parameters_are_namespaced_by_subprogram(tmp_path: Path) -> None:
    """Two subprograms may each define ``alpha``. The emitted name has to keep
    them apart without the operator arranging it."""
    got = constants.extract(_write(tmp_path, "local.f90", LOCAL_PARAMS))
    consts = {p["name"]: p for p in got["local_parameters"]}
    assert consts["alpha"]["const"] == "WORK__ALPHA"
    assert consts["alpha"]["form"] == "declaration"
    assert consts["beta"]["form"] == "parameter_stmt"


# --- the three shapes a Fortran file comes in --------------------------------


def test_a_main_program_borrows_its_own_name(tmp_path: Path) -> None:
    src = "program driver\n  implicit none\n  call go()\nend program driver\n"
    record = interface.extract(_write(tmp_path, "driver.f90", src), kind_assumptions=KINDS)
    assert record["module"] == "driver"


def test_a_file_of_bare_subprograms_is_named_after_the_file_stem(tmp_path: Path) -> None:
    """There is no module name to use, but a Unit still needs a stable uid:
    the synthetic module ``<stem>_mod`` the frontend reads the file as, its
    procedures recorded as externals (``is_module`` false)."""
    src = "subroutine loose(x)\n  real :: x\n  x = x + 1.0\nend subroutine loose\n"
    record = interface.extract(_write(tmp_path, "helpers.f90", src), kind_assumptions=KINDS)
    assert record["module"] == "helpers_mod"
    assert record["is_module"] is False
    assert [s["name"] for s in record["subprograms"]] == ["loose"]


# --- per-block read and write sets -------------------------------------------

RW = """\
module rw_mod
  implicit none
  real, allocatable :: pool(:)
contains
  subroutine fill(out, n, flag)
    real, intent(out) :: out(:)
    integer, intent(in) :: n
    logical, intent(in) :: flag
    integer :: i
    real :: acc
    acc = 0.0
    do i = 1, n
      acc = acc + real(pool(i), kind(acc))
      if (flag) out(i) = acc
    end do
    do while (acc > 1.0)
      acc = acc * 0.5
    end do
    allocate(pool(n))
    deallocate(pool)
    call sink(acc, out)
  end subroutine fill

  subroutine sink(x, y)
    real, intent(in) :: x
    real, intent(out) :: y(:)
    y = x
  end subroutine sink
  function bump(x, cnt) result(y)
    real, intent(in) :: x
    integer, intent(inout) :: cnt
    real :: y
    cnt = cnt + 1
    y = x * 2.0
  end function bump
  subroutine search(x, cnt, alpha)
    real, intent(in) :: x
    integer, intent(inout) :: cnt
    real, intent(out) :: alpha
    alpha = bump(x, cnt)
  end subroutine search
end module rw_mod
"""


def _blocks(tmp_path: Path, sub_name: str = "fill") -> dict[str, dict[str, Any]]:
    from recast.fortran import rwset

    src = _write(tmp_path, "rw.f90", RW)
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(
        s
        for s in walk(parse(src), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(s, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == sub_name
    )
    scope = rwset.scope_for(record, sub_name)
    return {b["id"]: b for b in rwset.block_rwsets(node, scope)}


def test_a_counted_loop_writes_its_counter_and_reads_its_bounds(tmp_path: Path) -> None:
    loop = _blocks(tmp_path)["B002"]
    assert "i" in loop["writes"]
    assert "n" in loop["reads"]


def test_a_do_while_reads_its_condition_and_writes_no_counter(tmp_path: Path) -> None:
    """The pipeline this was migrated from assumed every DO was counted and
    raised a TypeError on the other two forms -- which crashed the read/write
    analysis outright on four of CAM's thirty translated modules."""
    loop = _blocks(tmp_path)["B003"]
    assert "acc" in loop["reads"]
    assert loop["writes"] == ["acc"], "the body's assignment, not a loop counter"


def test_a_kind_argument_is_not_a_read(tmp_path: Path) -> None:
    """``real(x, kind(acc))`` reads ``x``. Counting the kind would fire on
    nearly every line of CESM physics."""
    loop = _blocks(tmp_path)["B002"]
    assert "pool" in loop["reads"]
    assert "kind" not in loop["reads"]


def test_allocate_and_deallocate_are_writes(tmp_path: Path) -> None:
    blocks = _blocks(tmp_path)
    assert blocks["B004"]["writes"] == ["pool"] and "n" in blocks["B004"]["reads"]
    assert blocks["B005"] == {"id": "B005", "reads": [], "writes": ["pool"]}


def test_a_function_reference_writes_its_inout_actuals(tmp_path: Path) -> None:
    """``alpha = bump(x, cnt)`` changes ``cnt`` as surely as a CALL would;
    the translation hands it back beside the result and unpacks it, so this
    side counts the write too, or the two disagreed on every line search."""
    block = _blocks(tmp_path, "search")["B001"]
    assert block["reads"] == ["cnt", "x"]
    assert block["writes"] == ["alpha", "cnt"]


def test_a_call_splits_its_arguments_by_declared_intent(tmp_path: Path) -> None:
    call = _blocks(tmp_path)["B006"]
    # ``y(:)`` is an intent(out) the callee cannot size, so it is the
    # caller's buffer (#36): passed in as well as returned, which the
    # emitter renders as a call argument and an unpack target -- so this
    # side records the read as well as the write (#38).
    assert call["reads"] == ["acc", "out"], "intent(in), and the buffer OUT"
    assert call["writes"] == ["out"], "intent(out)"


DERIVED = """\
module derived_mod
  implicit none
  type bundle_t
    real, allocatable :: q(:)
  end type bundle_t
contains
  subroutine drive(b, n)
    type(bundle_t), intent(inout) :: b
    integer, intent(in) :: n
    call refill(b % q, n)
    b % q(n) = 0.0
  end subroutine drive

  subroutine refill(slot, n)
    real, intent(out) :: slot(:)
    integer, intent(in) :: n
    slot = real(n)
  end subroutine refill
end module derived_mod
"""


def test_a_component_name_is_not_a_read_on_the_out_argument_path(tmp_path: Path) -> None:
    """``b % q`` writes ``b``. On an assignment, ``q`` is an attribute and not
    a symbol; passed to an intent(out) dummy, the pipeline this came from
    counted it as a read as well.

    The disagreement was preserved until a translation showed the tidier
    answer: CLUBB's pdf_closure passes ``pdf_params%chi_1`` and six more
    components as OUT actuals, the candidate spells attributes and reads no
    variable of those names, and the gate scored six blocks as disagreeing
    over reads of variables the scope does not have. SLSQP's
    ``slsqpb(..., sdat%t, sdat%f0, ...)`` is the same shape.
    """
    from recast.fortran import rwset

    src = _write(tmp_path, "derived.f90", DERIVED)
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "drive"
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "drive"))}
    # ``slot(:)`` is a caller-buffer OUT (#36), so ``b`` is read as well as
    # written on the call (#38); ``q`` is an attribute on both paths, not a read.
    assert blocks["B001"] == {"id": "B001", "reads": ["b", "n"], "writes": ["b"]}, "out-argument"
    assert blocks["B002"] == {"id": "B002", "reads": ["n"], "writes": ["b"]}, "assignment"


def test_a_local_shadows_an_intrinsic_of_the_same_name(tmp_path: Path) -> None:
    """Fortran lets a variable be called ``sum``. Treating it as the intrinsic
    loses a real dataflow edge."""
    from recast.fortran import rwset

    src = _write(
        tmp_path,
        "shadow.f90",
        "module s_mod\ncontains\n"
        "  subroutine go(out)\n"
        "    real, intent(out) :: out\n"
        "    real :: sum\n"
        "    sum = 1.0\n"
        "    out = sum\n"
        "  end subroutine go\n"
        "end module s_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    node = walk(parse(src), f03.Subroutine_Subprogram)[0]
    blocks = rwset.block_rwsets(node, rwset.scope_for(record, "go"))
    assert blocks[1] == {"id": "B002", "reads": ["sum"], "writes": ["out"]}


def test_locating_an_extreme_value_is_a_call_and_not_a_read(tmp_path: Path) -> None:
    """``imin = minloc(a2(i:), 1) + i - 1`` reads ``a2`` and ``i``. Reading a
    variable called ``minloc`` too is a read the translation -- ``np.argmin``
    -- does not make, and it failed the only two blocks of the corpus's
    sorting module that the static rwset gate rejected."""
    from recast.fortran import rwset

    src = _write(
        tmp_path,
        "locate.f90",
        "module l_mod\ncontains\n"
        "  subroutine go(a2, i, imin)\n"
        "    real, intent(in) :: a2(:)\n"
        "    integer, intent(in) :: i\n"
        "    integer, intent(out) :: imin\n"
        "    imin = minloc(a2(i:), 1) + i - 1\n"
        "  end subroutine go\n"
        "end module l_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    node = walk(parse(src), f03.Subroutine_Subprogram)[0]
    blocks = rwset.block_rwsets(node, rwset.scope_for(record, "go"))
    assert blocks[0] == {"id": "B001", "reads": ["a2", "i"], "writes": ["imin"]}


def test_replicating_an_array_is_a_call_and_not_a_read(tmp_path: Path) -> None:
    """``x2 = spread(x, 1, size(y))`` reads ``x`` and ``y``. Reading a variable
    called ``spread`` too is a read the translation -- ``np.repeat`` -- does
    not make, and it failed both blocks of ``meshgrid`` in the corpus's mesh
    module."""
    from recast.fortran import rwset

    src = _write(
        tmp_path,
        "grid.f90",
        "module g_mod\ncontains\n"
        "  subroutine go(x, y, x2)\n"
        "    real, intent(in) :: x(:), y(:)\n"
        "    real, intent(out) :: x2(:, :)\n"
        "    x2 = spread(x, 1, size(y))\n"
        "  end subroutine go\n"
        "end module g_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    node = walk(parse(src), f03.Subroutine_Subprogram)[0]
    blocks = rwset.block_rwsets(node, rwset.scope_for(record, "go"))
    assert blocks[0] == {"id": "B001", "reads": ["x", "y"], "writes": ["x2"]}


def test_the_intrinsic_table_carries_names_not_translations(tmp_path: Path) -> None:
    """The read/write analysis asked "is this an intrinsic" and never once what
    it maps to, so only the names are a Fortran fact. Keeping the mapping out
    is what lets this run without the 2,883-line emitter."""
    from recast.fortran import intrinsics

    assert {"sqrt", "sum", "present"} <= intrinsics.ALL
    assert all(isinstance(n, str) and n.islower() for n in intrinsics.ALL)


CONSTRUCTS = """\
module cons_mod
  implicit none
  real, pointer :: hook(:) => null()
  interface scale_it
    module procedure scale_scalar, scale_vector
  end interface scale_it
contains
  subroutine drive(v, m, mode, label, target_arr)
    real, intent(inout) :: v(:)
    logical, intent(in) :: m(:)
    integer, intent(in) :: mode
    character(len=32), intent(out) :: label
    real, intent(in), target :: target_arr(:)
    real :: s
    s = 1.0
    where (m)
      v = v * 2.0
    elsewhere
      v = 0.0
    end where
    select case (mode)
    case (1)
      s = 2.0
    case default
      s = 3.0
    end select
    call scale_it(v, s)
    call scale_it(s, s)
    hook => target_arr
    nullify(hook)
    write(label, *) s
    call endrun(label)
  end subroutine drive

  subroutine scale_scalar(x, f)
    real, intent(inout) :: x
    real, intent(in) :: f
    x = x * f
  end subroutine scale_scalar

  subroutine scale_vector(x, f)
    real, intent(inout) :: x(:)
    real, intent(in) :: f
    x = x * f
  end subroutine scale_vector
end module cons_mod
"""


def _construct_blocks(tmp_path: Path, **kw: Any) -> dict[str, dict[str, Any]]:
    from recast.fortran import rwset

    src = _write(tmp_path, "cons.f90", CONSTRUCTS)
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "drive"
    )
    scope = rwset.scope_for(record, "drive", **kw)
    return {b["id"]: b for b in rwset.block_rwsets(node, scope)}


def test_a_where_construct_reads_its_mask(tmp_path: Path) -> None:
    block = _construct_blocks(tmp_path)["B002"]
    assert "m" in block["reads"] and block["writes"] == ["v"]


def test_a_select_case_reads_the_selector_and_the_case_values(tmp_path: Path) -> None:
    block = _construct_blocks(tmp_path)["B003"]
    assert "mode" in block["reads"] and block["writes"] == ["s"]


def test_a_generic_call_dispatches_on_argument_rank(tmp_path: Path) -> None:
    """Scalar and vector overloads share their arities, so rank is the only
    discriminator -- and picking the wrong one swaps which argument is written.
    Here both overloads write their first argument, so the check is that
    dispatch resolved at all rather than falling through to the unknown-callee
    path, which would have read both arguments and written neither."""
    blocks = _construct_blocks(tmp_path)
    assert blocks["B004"] == {"id": "B004", "reads": ["s", "v"], "writes": ["v"]}
    assert blocks["B005"] == {"id": "B005", "reads": ["s"], "writes": ["s"]}


def test_pointer_association_and_nullify_are_writes(tmp_path: Path) -> None:
    blocks = _construct_blocks(tmp_path)
    assert blocks["B006"] == {"id": "B006", "reads": ["target_arr"], "writes": ["hook"]}
    assert blocks["B007"] == {"id": "B007", "reads": [], "writes": ["hook"]}


HOLDER = """\
module holder_mod
  implicit none
  type inner_t
    real, pointer :: mask(:, :) => null()
  end type inner_t
  type outer_t
    type(inner_t) :: general
  end type outer_t
contains
  subroutine repoint(model, buf, k, spare)
    type(outer_t), intent(inout) :: model
    real, intent(in), target :: buf(:, :)
    integer, intent(in) :: k
    real, pointer :: spare(:)
    model % general % mask => buf
    nullify(model % general % mask)
    nullify(model % general % mask, spare)
    model % general % mask(k, 1) = 0.0
  end subroutine repoint
end module holder_mod
"""


def test_a_pointer_component_repointed_or_nullified_writes_its_object(tmp_path: Path) -> None:
    """``nullify(model%general%mask)`` writes ``model``: a component name is
    an attribute on either side, and the translation says
    ``model.general.mask = None``. Walking every name of the object list
    reported ``general`` and ``mask`` as writes nothing on the target side
    spells, which failed the one block of CISM's ``glissade_initialise``
    that stopped being deferred once its logger call became a no-op. A
    pointer component re-pointed is the same write, and used to be no
    write at all -- the one direction this analysis may not err in."""
    from recast.fortran import rwset

    src = _write(tmp_path, "holder.f90", HOLDER)
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "repoint"
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "repoint"))}
    assert blocks["B001"] == {"id": "B001", "reads": ["buf"], "writes": ["model"]}, "=> buf"
    assert blocks["B002"] == {"id": "B002", "reads": [], "writes": ["model"]}, "nullify"
    assert blocks["B003"] == {"id": "B003", "reads": [], "writes": ["model", "spare"]}
    # The assignment path, for comparison: the same root, the subscript read.
    assert blocks["B004"] == {"id": "B004", "reads": ["k"], "writes": ["model"]}


def test_an_internal_write_writes_its_unit(tmp_path: Path) -> None:
    """``write(label, *) s`` fills a character variable; ``write(6, *) s`` goes
    to a log and carries no dataflow at all."""
    block = _construct_blocks(tmp_path)["B008"]
    assert block == {"id": "B008", "reads": ["s"], "writes": ["label"]}


def test_an_unknown_callee_reads_its_arguments_and_writes_none(tmp_path: Path) -> None:
    """The safe default. Over-reporting a read costs a block a review."""
    block = _construct_blocks(tmp_path)["B009"]
    assert block == {"id": "B009", "reads": ["label"], "writes": []}


def test_an_externals_entry_says_which_arguments_a_procedure_writes(tmp_path: Path) -> None:
    """Without it the analysis has to assume a procedure it cannot see writes
    nothing, which is wrong in whichever direction it actually behaves."""
    blocks = _construct_blocks(tmp_path, externals={"endrun": {"out_positions": [0]}})
    assert blocks["B009"] == {"id": "B009", "reads": [], "writes": ["label"]}


POINTER_COMPONENTS = """\
module links_mod
  implicit none
  type slot_t
    real, pointer :: r => null()
  end type slot_t
  type cell_t
    type(cell_t), pointer :: next => null()
    type(slot_t) :: slots(3)
  end type cell_t
contains
  subroutine link(this, first, x, k, other)
    type(cell_t), intent(inout) :: this
    type(cell_t), pointer, intent(in) :: first
    real, target, intent(in) :: x
    integer, intent(in) :: k
    real, pointer :: other
    this%next => first
    this%next%next => null()
    this%slots(k)%r => x
    nullify(this%slots(k)%r, other)
  end subroutine link
end module links_mod
"""


def test_a_component_pointer_assignment_writes_the_object(tmp_path: Path) -> None:
    """``this%next => first`` writes ``this`` and reads ``first``, as
    ``this%next = first`` would; a component target (fparser's
    ``Data_Pointer_Object``) used to record no write at all. ``nullify`` of
    a component is the same write; taking every name under it counted the
    component and the subscript as writes of their own."""
    from recast.fortran import rwset

    src = _write(tmp_path, "links.f90", POINTER_COMPONENTS)
    record = interface.extract(src)
    node = next(s for s in walk(parse(src), f03.Subroutine_Subprogram))
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "link"))}
    assert blocks["B001"] == {"id": "B001", "reads": ["first"], "writes": ["this"]}
    assert blocks["B002"] == {"id": "B002", "reads": [], "writes": ["this"]}
    assert blocks["B003"] == {"id": "B003", "reads": ["k", "x"], "writes": ["this"]}
    assert blocks["B004"] == {"id": "B004", "reads": ["k"], "writes": ["other", "this"]}


LOOKED_UP = """\
module lookup_mod
  implicit none
  type table_t
    real :: states(3)
    character(len=8) :: names(3)
  end type table_t
contains
  integer function find_index(names, name)
    character(len=*), intent(in) :: names(:), name
    find_index = 1
  end function find_index

  subroutine looked_up(t, urban)
    type(table_t), intent(in) :: t
    real, intent(out) :: urban
    urban = t%states(find_index(t%names, 'urban'))
  end subroutine looked_up
end module lookup_mod
"""


def test_a_component_actual_of_a_constructor_shaped_call_reads_its_root(tmp_path: Path) -> None:
    """``find_index(t%names, 'urban')`` parses as a structure constructor
    and its component actual as ``Proc_Component_Ref``; the read is of
    ``t``, as through a ``Data_Ref`` -- walking the children counted
    ``names`` as a read of its own, which no translation makes."""
    from recast.fortran import rwset

    src = _write(tmp_path, "lookup.f90", LOOKED_UP)
    record = interface.extract(src)
    node = next(s for s in walk(parse(src), f03.Subroutine_Subprogram))
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "looked_up"))}
    assert blocks["B001"] == {"id": "B001", "reads": ["t"], "writes": ["urban"]}


# --- source-side rwset: shadowing and companion knowledge --------------------

SHADOWED = """\
module shadow_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
contains
  subroutine interpolate(gamhat, n)
    real(r8), intent(out) :: gamhat(n)
    integer, intent(in) :: n
    real(r8) :: gamma(4)
    integer :: i
    do i = 1, n
      gamhat(i) = gamma(i)
    end do
    call qsat_water(gamhat(1), gamhat(2), gamma(1), gamma(2))
    gamhat(1) = wv_sat_svp_water(gamma(1))
  end subroutine interpolate
end module shadow_mod
"""


def test_a_declared_array_shadows_an_intrinsic_name(tmp_path: Path) -> None:
    """zm_conv declares ``gamma(pcols,pver)``; reading ``gamma(i,k)`` is
    dataflow, not a call to GAMMA. The pipeline's source half skipped it as
    an intrinsic while its target half counted it -- one of the places the
    pipeline disagreed with itself, and here a corpus block showed the
    difference, so the tidier answer wins on both halves."""
    from recast.fortran import rwset

    record = interface.extract(_write(tmp_path, "shadow.f90", SHADOWED), kind_assumptions=KINDS)
    scope = rwset.scope_for(record, "interpolate")
    blocks = {b["id"]: b for b in rwset.block_rwsets(_sub_node(tmp_path, "interpolate"), scope)}
    assert "gamma" in blocks["B001"]["reads"]


def test_companion_externals_carry_the_siblings_intents(tmp_path: Path) -> None:
    """A call into an already-translated sibling resolves outside this file.
    Without its intents, every actual is conservatively a read; with them,
    the out positions are writes and a function reference is a call rather
    than a read -- the fact the pipeline's --companions flag carried."""
    from recast.fortran import rwset

    record = interface.extract(_write(tmp_path, "shadow.f90", SHADOWED), kind_assumptions=KINDS)
    node = _sub_node(tmp_path, "interpolate")

    blind = rwset.scope_for(record, "interpolate")
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, blind)}
    assert "gamhat" in blocks["B002"]["reads"]  # unknown callee: reads only
    assert "wv_sat_svp_water" in blocks["B003"]["reads"]

    informed = rwset.scope_for(
        record,
        "interpolate",
        externals={
            "qsat_water": {"kind": "subroutine", "out_positions": [2, 3]},
            "wv_sat_svp_water": {"kind": "function", "out_positions": []},
        },
    )
    informed_blocks = {b["id"]: b for b in rwset.block_rwsets(node, informed)}
    assert "gamma" in informed_blocks["B002"]["writes"]
    assert "wv_sat_svp_water" not in informed_blocks["B003"]["reads"]


def test_a_siblings_inout_position_is_read_as_well_as_written(tmp_path: Path) -> None:
    """``dscal(n, alpha, s, 1)`` into a translated BLAS sibling: the callee's
    ``dx`` is intent(inout), and the emitted call passes ``s`` in and unpacks
    it, so the target side reads it. With the sibling's table saying only
    which positions are written, this side recorded the write alone, and
    every INOUT call into a sibling disagreed (SLSQP's line searches)."""
    from recast.fortran import rwset

    record = interface.extract(_write(tmp_path, "shadow.f90", SHADOWED), kind_assumptions=KINDS)
    node = _sub_node(tmp_path, "interpolate")
    written_only = rwset.scope_for(
        record,
        "interpolate",
        externals={"qsat_water": {"kind": "subroutine", "out_positions": [2, 3]}},
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, written_only)}
    assert "gamma" in blocks["B002"]["writes"] and "gamma" not in blocks["B002"]["reads"]

    # A position the caller reads as well as writes -- an INOUT dummy -- is
    # named in ``read_positions`` (upstream's encoding of what the lab spelled
    # as a separate ``inout_positions``: the written positions that are also
    # read are exactly ``out_positions & read_positions``). Position 2 is that
    # position here.
    inout = rwset.scope_for(
        record,
        "interpolate",
        externals={
            "qsat_water": {
                "kind": "subroutine",
                "out_positions": [2, 3],
                "read_positions": [2],
            }
        },
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, inout)}
    assert "gamma" in blocks["B002"]["writes"] and "gamma" in blocks["B002"]["reads"]


def test_companion_externals_carry_the_siblings_inout_and_buffer_positions(
    tmp_path: Path,
) -> None:
    """An INOUT dummy and a caller-buffer OUT (``dy(*)``) are positions the
    caller reads as well as writes; a plain OUT is written alone."""
    sibling = """\
module blas_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
contains
  subroutine dcopy(n, dx, incx, dy, incy)
    integer, intent(in) :: n, incx, incy
    real(r8), intent(in) :: dx(*)
    real(r8), intent(out) :: dy(*)
    dy(1) = dx(1)
  end subroutine dcopy
  subroutine dscal(n, da, dx, incx, flag)
    integer, intent(in) :: n, incx
    real(r8), intent(in) :: da
    real(r8), intent(inout) :: dx(*)
    integer, intent(out) :: flag
    dx(1) = da * dx(1)
    flag = 0
  end subroutine dscal
end module blas_mod
"""
    record = interface.extract(_write(tmp_path, "blas.f90", sibling), kind_assumptions=KINDS)
    table = interface.companion_externals(record)
    # Upstream names every read position in ``read_positions`` and flags a
    # caller-buffer OUT in ``buffer_positions``; what the lab spelled as a
    # separate ``inout_positions`` is the written positions that are also read
    # -- ``out_positions & read_positions``. A buffer OUT (``dy(*)``) and an
    # INOUT dummy (``dx``) are read as well as written; a plain OUT is not.
    assert table["dcopy"]["out_positions"] == [3]
    assert table["dcopy"]["buffer_positions"] == [3]
    assert 3 in table["dcopy"]["read_positions"]  # the buffer OUT is read too
    assert table["dscal"]["out_positions"] == [2, 4]
    assert 2 in table["dscal"]["read_positions"]  # the INOUT dummy is read too
    assert 4 not in table["dscal"]["read_positions"]  # a plain OUT is written alone


def test_companion_externals_derive_from_the_siblings_record(tmp_path: Path) -> None:
    sibling = """\
module sib_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
contains
  subroutine qsat_water(t, p, es, qs)
    real(r8), intent(in) :: t, p
    real(r8), intent(out) :: es, qs
    es = t
    qs = p
  end subroutine qsat_water
end module sib_mod
"""
    record = interface.extract(_write(tmp_path, "sib.f90", sibling), kind_assumptions=KINDS)
    table = interface.companion_externals(record)
    assert table["qsat_water"]["kind"] == "subroutine"
    assert table["qsat_water"]["out_positions"] == [2, 3]


def _sub_node(tmp_path: Path, name: str):
    tree = parse(tmp_path / "shadow.f90")
    return next(
        sub
        for sub in walk(tree, (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == name
    )


def test_selected_int_kind_is_a_value_not_a_skip() -> None:
    """The source can compare against a kind value, so it is evaluated the
    way gfortran does: the smallest kind holding 10**N."""
    from recast.fortran.constants import classify_init

    assert classify_init("selected_int_kind(4)", set()) == ("int", 2)
    assert classify_init("selected_int_kind(6)", set()) == ("int", 4)
    assert classify_init("selected_int_kind(18)", set()) == ("int", 8)
    assert classify_init("kind(1.0d0)", set())[0] == "skip"
    assert classify_init("'GREGORIAN'", set()) == ("str", "GREGORIAN")
    assert classify_init("'isn''t'", set()) == ("str", "isn't")
    assert classify_init('"a b"', set()) == ("str", "a b")


INTERNALS = """\
module host_mod
  implicit none
  real :: shared(3)
contains
  subroutine outer(n, x)
    integer, intent(in) :: n
    real, intent(inout) :: x
    real :: scale
    integer :: k
    scale = 2.0
    call bump()
    x = f(x)
  contains
    subroutine bump()
      x = x * scale + n
    end subroutine bump
    function f(v) result(r)
      real, intent(in) :: v
      real :: r
      r = v + scale
    end function f
  end subroutine outer

  subroutine other(y)
    real, intent(inout) :: y
    y = f(y)
  contains
    function f(v) result(r)
      real, intent(in) :: v
      real :: r
      r = -v
    end function f
  end subroutine other

end module host_mod
"""


def _internals(tmp_path: Path) -> dict:
    from recast.fortran import interface

    src = tmp_path / "host_mod.f90"
    src.write_text(INTERNALS)
    return interface.extract(src, kind_assumptions=KINDS)


def test_an_internal_procedure_records_its_host_and_the_host_variables_it_touches(
    tmp_path: Path,
) -> None:
    from recast.fortran.interface import subprogram_key

    record = _internals(tmp_path)
    by_key = {subprogram_key(s): s for s in record["subprograms"]}
    bump = by_key["outer/bump"]
    assert bump["host"] == "outer"
    assert bump["host_vars"] == ["n", "scale", "x"]  # the host's dummies and locals it uses
    assert "host" not in by_key["outer"]


def test_two_internal_procedures_of_one_name_get_distinct_emitted_names(tmp_path: Path) -> None:
    from recast.fortran.interface import emit_name, subprogram_key

    record = _internals(tmp_path)
    by_key = {subprogram_key(s): s for s in record["subprograms"]}
    assert emit_name(by_key["outer/f"]) == "outer__f"
    assert emit_name(by_key["other/f"]) == "other__f"
    assert emit_name(by_key["outer/bump"]) == "bump"  # unique, so the pipeline's flat name


# --- constant initializers the pipeline learned to read after P2 --------------

CONSTANT_FORMS = """\
module const_forms
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  real(r8), parameter :: pi = 3.14159_r8
  real(r8), parameter :: unset = huge(1.0_r8)
  real(r8), parameter :: fuzz = epsilon(1.0_r8)
  real(r8), parameter :: least = tiny(1.0_r8)
  real(r8), parameter :: diag = sqrt(2.0_r8) * pi
  real(r8), parameter :: promoted = real(2, r8)
  integer, parameter :: mask = z'ff'
  real(r8), parameter :: super(3) = (/0.02_r8, 0.05_r8, 0.1_r8/)
  character(len=6), parameter :: names(2) = (/'SSLT01', 'SSLT02'/)
  real(r8), parameter :: modern(3) = [1.0_r8, 2.0_r8, 3.0_r8]
  real(r8), parameter :: derived(2) = (/pi, pi/)
contains
  subroutine work(x)
    real(r8), intent(inout) :: x
    x = x + (-2.5_r8)
  end subroutine work
end module const_forms
"""


def _forms(tmp_path: Path) -> dict:
    from recast.fortran import constants

    return constants.extract(_write(tmp_path, "const_forms.f90", CONSTANT_FORMS))


def _param(record: dict, name: str) -> dict:
    return next(p for p in record["module_parameters"] if p["name"] == name)


def test_an_intrinsic_call_in_a_constant_expression_is_carried_not_folded(
    tmp_path: Path,
) -> None:
    """Folding here would fold at a different precision than the compiler
    did. The record says which intrinsic it is; the target evaluates it."""
    record = _forms(tmp_path)
    kind, payload = _param(record, "diag")["kind"], _param(record, "diag")["payload"]
    assert kind == "expr"
    assert payload[0] == {
        "t": "call",
        "v": "sqrt",
        "args": [[{"t": "real", "v": "2.0", "dtype": "float64"}]],
        "dtype": "float64",
    }
    assert payload[-1] == {"t": "ref", "v": "pi", "dtype": "float64"}


def test_a_type_inquiry_keeps_its_name(tmp_path: Path) -> None:
    record = _forms(tmp_path)
    for name, intrinsic in (("unset", "huge"), ("fuzz", "epsilon"), ("least", "tiny")):
        payload = _param(record, name)["payload"]
        # The argument was ``1.0_r8``: its kind is what the inquiry is of,
        # and the kind is all that is kept of it.
        assert payload == [{"t": "call", "v": intrinsic, "args": [], "dtype": "float64"}]


def test_a_trailing_kind_argument_is_not_a_value(tmp_path: Path) -> None:
    """``real(2, r8)`` says what precision to evaluate in, which the target's
    float64 already is; passing it on would be an argument too many."""
    payload = _param(_forms(tmp_path), "promoted")["payload"]
    assert payload == [
        {
            "t": "call",
            "v": "real",
            "args": [[{"t": "int", "v": "2", "dtype": "int"}]],
            "dtype": "float64",
        }
    ]


def test_a_bare_boz_literal_has_a_value(tmp_path: Path) -> None:
    assert _param(_forms(tmp_path), "mask")["payload"] == 255


def test_an_array_constructor_in_either_spelling_is_read(tmp_path: Path) -> None:
    """Both spellings carry their values through, by two different routes,
    and which route a parameter takes is the pipeline's rule rather than a
    choice: the declaration path takes ``[...]`` and spells the elements as
    kind-stripped source text, and ``(/.../)`` goes to the classifier, which
    spells each element ``np.float64('...')``. Emitting one where the other
    is expected is a difference a byte-for-byte differential reports."""
    record = _forms(tmp_path)

    modern = _param(record, "modern")
    assert modern["kind"] == "array", "[...] takes the declaration route"
    assert "1.0" in modern["payload"]

    older = _param(record, "super")
    assert older["kind"] == "expr", "(/.../) takes the classifier route"
    assert older["payload"] == [
        {
            "t": "spelled",
            "v": "np.array([np.float64('0.02'), np.float64('0.05'), np.float64('0.1')])",
        }
    ]

    names = _param(record, "names")
    assert names["kind"] == "expr"
    assert "SSLT01" in names["payload"][0]["v"]
    assert "dtype=object" in names["payload"][0]["v"], "character elements"


def test_a_constructor_over_names_carries_its_elements(tmp_path: Path) -> None:
    """Its elements are not literals, so the kind-suffix strip that makes the
    literal case exact does not apply -- but each element is a constant
    expression in its own right, and classifying them one at a time keeps the
    value without this stage folding anything."""
    derived = _param(_forms(tmp_path), "derived")
    assert derived["kind"] == "expr"
    pi = {"t": "ref", "v": "pi", "dtype": "float64"}
    assert derived["payload"] == [{"t": "array", "elements": [[pi], [pi]]}]


def test_a_constructor_over_an_unknown_name_is_still_skipped() -> None:
    """The reason a constructor is refused is an element nothing defines, not
    the constructor itself."""
    kind, payload = constants.classify_init("(/pi, nowhere/)", {"pi"})
    assert kind == "skip"
    assert "nowhere" in payload


def test_an_inquiry_constructor_and_a_subscript_of_it_are_read() -> None:
    """``dpmpar = [epsilon(..), tiny(..), huge(..)]`` then ``epsmch =
    dpmpar(1)``: the constructor holds calls rather than literals, and the
    parameter after it subscripts the array -- spelled exactly like a call,
    and told apart only by knowing the name holds an array."""
    kinds = constants.Kinds({"wp": "float64"})
    kind, payload = constants.classify_init("[epsilon(1.0_wp), tiny(1.0_wp)]", set(), kinds=kinds)
    assert kind == "expr"
    assert payload == [
        {
            "t": "array",
            "elements": [
                [{"t": "call", "v": "epsilon", "args": [], "dtype": "float64"}],
                [{"t": "call", "v": "tiny", "args": [], "dtype": "float64"}],
            ],
        }
    ]
    # The inquiry is of ``wp``'s kind; a ``wp`` nothing defines has no answer.
    kind, why = constants.classify_init("[epsilon(1.0_wp), tiny(1.0_wp)]", set())
    assert kind == "skip" and "kind" in why

    kind, payload = constants.classify_init("dpmpar(1)", {"dpmpar"}, array_names={"dpmpar"})
    assert kind == "expr"
    assert payload == [
        {
            "t": "index",
            "v": "dpmpar",
            "args": [[{"t": "int", "v": "1", "dtype": "int"}]],
            "dtype": None,
        }
    ]


def test_a_signed_literal_node_is_collected(tmp_path: Path) -> None:
    """fparser reads a sign as part of the literal in some positions -- a DATA
    value, a complex component -- and as a unary minus in others. A walk that
    knew only the unsigned node left the first kind with no name to emit."""
    from recast.fortran._parse import f03, parser
    from recast.fortran.constants import literals_with_lines

    parser()
    found = literals_with_lines(f03.Signed_Real_Literal_Constant("-2.5_r8"))
    assert [(text, is_real) for text, is_real, _ in found] == [("-2.5_r8", True)]


def test_an_internal_procedure_keeps_its_hoisted_literals(tmp_path: Path) -> None:
    """The unit's Facts name subprograms host-qualified; the constants record
    keys on the plain name, because a hoisted constant is named from its
    digits and two procedures writing 0.25 share it. Narrowing one against
    the other left every literal inside an internal procedure with no name to
    emit -- 79 refusals across the public corpus."""
    from recast.fortran.frontend import FortranFrontend
    from recast.model import Unit

    source = """\
module inner_lit
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
contains
  subroutine outer(x)
    real(r8), intent(inout) :: x
    call inner()
  contains
    subroutine inner()
      x = x * 0.25_r8
    end subroutine inner
  end subroutine outer
end module inner_lit
"""
    root = tmp_path / "tree"
    root.mkdir()
    (root / "inner_lit.f90").write_text(source)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:inner_lit")
    facts = frontend.analyze(unit, root)
    assert facts.constants["literal_map"]["inner"]["0.25_r8"] == "F_0P25"
    assert isinstance(unit, Unit)


def test_a_write_only_f77_dummy_is_given_the_intent_its_use_shows(tmp_path: Path) -> None:
    """A dummy declared without INTENT gets the intent its use shows.

    Assigned and never read is intent(out); assigned and also read is
    intent(inout), because Fortran passes by reference and the update is the
    caller's to see. Without either attribute the return convention drops the
    dummy from the signature and from the return, and the value is lost.

    An array the body writes is intent(inout) -- the caller's buffer, handed
    back -- and one only handed to a callee's ``intent(in)`` dummy is read
    there, so it is intent(in) here. Left UNKNOWN, the differential gate
    refused the whole subprogram: SLATEC's ``dqtcrt(a, zr, zi)`` declares no
    intents, reads ``a`` through ``dcbcrt(a(2), ...)`` and writes the other
    two, and lost its reference over that.
    """
    from recast.fortran import interface

    source = """\
module f77ish
  implicit none
contains
  subroutine rates(x, made, used, buf, n, onward, given, filled, away)
    real :: x, made, used, buf(4), onward, given(3), filled(3), away(2)
    integer :: n
    made = x * 2.0
    used = x + used
    buf(1) = x
    n = 3
    call elsewhere(onward)
    call reads(given(2), filled)
    call elsewhere_too(away)
  end subroutine rates
  subroutine reads(v, w)
    real, intent(in) :: v(*)
    real, intent(out) :: w(3)
    w = v(1)
  end subroutine reads
end module f77ish
"""
    record = interface.extract(_write(tmp_path, "f77ish.f90", source), kind_assumptions=KINDS)
    intents = {a["name"]: a["intent"] for a in record["subprograms"][0]["args"]}
    assert intents["made"] == "OUT"  # assigned, never read
    assert intents["n"] == "OUT"
    assert intents["used"] == "INOUT"  # read on its own right-hand side
    assert intents["x"] == "IN"  # only read
    assert intents["buf"] == "INOUT"  # one element written: the rest is the caller's (#23)
    assert intents["onward"] == "UNKNOWN"  # a scalar only passed on; its fate is the callee's
    assert intents["given"] == "IN"  # handed to a dummy the callee declares intent(in)
    # Handed whole to a dummy the callee fully writes: OUT, not INOUT -- the
    # array write-only rule (#23) is more precise than the read-only pass's
    # conservative INOUT for a settled array, and it settles this one first.
    assert intents["filled"] == "OUT"
    # An array only *passed on* to a procedure this file does not describe
    # stays UNKNOWN, the same as the scalar ``onward`` and as
    # ``elsewhere_bound`` in ``test_an_array_dummy_without_intent...``: its
    # fate is the callee's. Upstream's array-aware write-only pass settles the
    # arrays this file *does* write (``filled`` above), which is what the
    # lab's blanket "escaping array is INOUT" read-only rule stood in for
    # before; with that precision in place, guessing INOUT for one handed off
    # to an unseen callee would be a read/write the gate cannot stand behind.
    assert intents["away"] == "UNKNOWN"  # an array handed to a procedure with no body here


def test_an_array_dummy_without_intent_is_given_the_intent_its_use_shows(tmp_path: Path) -> None:
    """CLUBB declares array dummies without an intent that its bodies write
    in place (``wp4``, ``lhs``), read only (``current_altitudes``), or hand
    to a subroutine of the same module. The gate refuses an UNKNOWN intent,
    so the extension carried a table of ten of them (#23). Written and
    never read is OUT; written and read is INOUT; only read is IN; handed
    to a dummy of this file that is ``intent(in)`` is a read, handed to one
    the callee writes is a write; handed to a procedure this file does not
    describe stays UNKNOWN."""
    from recast.fortran import interface

    source = """\
module arrays_mod
  implicit none
contains
  subroutine fill(n, x, y)
    integer, intent(in) :: n
    real, intent(in) :: x(n)
    real, intent(out) :: y(n)
    y = 2.0 * x
  end subroutine fill
  subroutine peek(n, x, s)
    integer, intent(in) :: n
    real, intent(in) :: x(n)
    real, intent(out) :: s
    s = sum(x)
  end subroutine peek
  subroutine work(n, made, updated, seen, viafill, viapeek, elsewhere_bound, edges, whole)
    integer, intent(in) :: n
    real :: made(n), updated(n), seen(n), viafill(n), viapeek(n), elsewhere_bound(n)
    real :: edges(n), whole(n)
    real :: total
    integer :: k
    do k = 1, n
      made(k) = seen(k) * 2.0
      updated(k) = updated(k) + seen(k)
    end do
    do k = 2, n - 1
      edges(k) = 0.0
    end do
    whole(:) = 1.0
    call fill(n, seen, viafill)
    call peek(n, viapeek, total)
    call elsewhere(elsewhere_bound)
  end subroutine work
end module arrays_mod
"""
    record = interface.extract(_write(tmp_path, "arrays.f90", source), kind_assumptions=KINDS)
    work = next(s for s in record["subprograms"] if s["name"] == "work")
    intents = {a["name"]: a["intent"] for a in work["args"]}
    assert intents["made"] == "OUT", "every element, by a loop over the declared bounds"
    assert intents["edges"] == "INOUT", "a loop over part of the range leaves the rest the caller's"
    assert intents["whole"] == "OUT", "a full section"
    assert intents["updated"] == "INOUT"
    assert intents["seen"] == "IN"
    assert intents["viafill"] == "OUT", "written by fill, whose dummy is intent(out)"
    assert intents["viapeek"] == "IN", "handed to peek's intent(in) dummy: a read"
    assert intents["elsewhere_bound"] == "UNKNOWN", "a procedure this file does not describe"
    inferred = {a["name"]: a.get("intent_inferred") for a in work["args"]}
    assert inferred["made"] is True and inferred["seen"] == "read-only"


def test_a_dummy_handed_to_what_might_write_it_is_not_read_only(tmp_path: Path) -> None:
    """Read-only is proved, not assumed. A dummy passed whole to a function
    this file does not define (a use-associated one parses exactly like a
    subscript), written as an internal unit, or aliased by an ASSOCIATE stays
    UNKNOWN; a subscript of a declared array and an expression actual, which
    is a temporary, are reads."""
    source = """
module escapes
  use elsewhere, only: g
  implicit none
  real, dimension(8) :: tbl
contains
  subroutine rates(a, b, c, buf, d, e, out)
    real :: a, b, c, d, e
    integer :: buf
    real :: out
    real :: local(4)
    local = 0.0
    out = g(a) + tbl(int(b)) + local(int(c)) + g(e + 1.0)
    write(buf, '(i5)') 3
    associate (alias => d)
      alias = 1.0
    end associate
  end subroutine rates
end module escapes
"""
    record = interface.extract(_write(tmp_path, "escapes.f90", source), kind_assumptions=KINDS)
    intents = {arg["name"]: arg["intent"] for arg in record["subprograms"][0]["args"]}
    assert intents["a"] == "UNKNOWN"  # g is not this file's; it may write a
    assert intents["b"] == "IN"  # a subscript of a module array
    assert intents["c"] == "IN"  # a subscript of a local array
    assert intents["buf"] == "UNKNOWN"  # the internal unit of a WRITE
    # Assigned through its ASSOCIATE alias: a store to ``d``, handed back.
    assert intents["d"] == "INOUT"
    assert intents["e"] == "IN"  # ``e + 1.0`` is a temporary; g cannot write e
    assert intents["out"] == "OUT"


def test_a_module_allocatable_records_the_lower_bound_its_allocate_gave_it(
    tmp_path: Path,
) -> None:
    """``allocate(x(0:n))`` sets a bound the declaration does not carry, and
    the allocate is in the init routine while the references are everywhere
    else. Without the module-wide record each of those gets the blanket
    one-based shift and lands a slot off."""
    from recast.fortran import interface
    from recast.fortran.interface import CONFLICTING_BOUNDS

    source = """\
module allocs
  implicit none
  integer, parameter :: nmax = 8
  real, allocatable :: grid(:), agree(:), clash(:), local_bound(:)
contains
  subroutine init(n)
    integer, intent(in) :: n
    integer :: helper
    helper = n
    allocate(grid(0:nmax))
    allocate(agree(0:nmax))
    allocate(clash(0:nmax))
    allocate(local_bound(helper:nmax))
  end subroutine init

  subroutine again()
    allocate(agree(0:nmax))
    allocate(clash(2:nmax))
  end subroutine again
end module allocs
"""
    bounds = interface.extract(_write(tmp_path, "allocs.f90", source))["module_allocate_bounds"]
    assert [d["lb"] for d in bounds["grid"]] == ["0"]
    assert [d["lb"] for d in bounds["agree"]] == ["0"], "two allocates that agree are one answer"
    assert bounds["clash"] == CONFLICTING_BOUNDS, "0 and 2 cannot both be the shift"
    assert bounds["local_bound"] == CONFLICTING_BOUNDS, "a local of the allocating routine"


DATA_CONSTS = """\
module datac_mod
  implicit none
contains
  subroutine seeded(out)
    real, intent(out) :: out(3)
    real :: table(3)
    integer :: flag
    data table /1.5, 2.5, 3.5/
    data flag /7/
    out = table * flag
  end subroutine seeded
end module datac_mod
"""


def test_a_data_statement_s_values_are_hoisted_like_any_other_literal(tmp_path: Path) -> None:
    """DATA lives in the specification part, so the sweep over the execution
    part never sees its values. Without a name here the translation of the
    DATA statement has nothing to emit and refuses -- on statements the
    pipeline translates."""
    src = _write(tmp_path, "datac.f90", DATA_CONSTS)
    record = constants.extract(src)
    where = {
        name: entry["locations"]
        for name, entry in record["hoisted_literals"].items()
        if any(loc.endswith(":data") for loc in entry["locations"])
    }
    assert where, "no literal was attributed to a DATA statement"
    assert record["literal_map"]["seeded"]["1.5"] in where
    assert record["literal_map"]["seeded"]["7"] in where


def test_a_data_statement_writes_its_objects_and_reads_its_values(tmp_path: Path) -> None:
    """The general statement rule sees names in expression positions, so it
    reported a DATA object as a read and nothing as written -- the exact
    inverse of what the emitted assignments do, and the read/write gate
    compares against exactly this."""
    from recast.fortran._parse import parse
    from recast.fortran.rwset import block_rwsets, scope_for

    src = _write(tmp_path, "datac.f90", DATA_CONSTS)
    record = interface.extract(src)
    subprogram = next(
        s
        for s in walk(parse(src), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "seeded"
    )
    blocks = {b["id"]: b for b in block_rwsets(subprogram, scope_for(record, "seeded"))}
    assert blocks["D001"] == {"id": "D001", "reads": [], "writes": ["table"]}
    assert blocks["D002"] == {"id": "D002", "reads": [], "writes": ["flag"]}


ARRAY_PARAMS = """\
module arrp_mod
  implicit none
contains
  subroutine sides(n)
    integer, intent(in) :: n
    integer, dimension(4), parameter :: imin = (/1, 0, 1, 1/)
    integer, dimension(4), parameter :: shift = (/-1, -1, 0, 1/)
    integer, dimension(4), parameter :: imax = (/nc, nc, nc, nc + 1/)
    real, dimension(2), parameter :: gains = (/1.5_r8, 2.5_r8/)
  end subroutine sides
end module arrp_mod
"""


def test_an_array_parameter_shaped_on_the_attribute_still_gets_a_value(tmp_path: Path) -> None:
    """``integer, dimension(4), parameter :: imin = (/1,0,1,1/)`` carries its
    shape on the attribute, so the declaration path -- which looks for a shape
    on the entity -- passed it by, and it was then skipped as an "array
    constructor over more than literals" when every element is one."""
    record = constants.extract(_write(tmp_path, "arrp.f90", ARRAY_PARAMS))
    by_name = {p["name"]: p for p in record["local_parameters"]}
    assert by_name["imin"]["kind"] == "expr"
    assert by_name["imin"]["payload"] == [{"t": "spelled", "v": "np.array([1, 0, 1, 1])"}]


def test_a_negative_element_survives_fparser_s_spacing(tmp_path: Path) -> None:
    """fparser writes ``-1`` as ``- 1``. The spacing is the parser's, not the
    source's, and an element is a single literal or it is not one at all."""
    record = constants.extract(_write(tmp_path, "arrp.f90", ARRAY_PARAMS))
    by_name = {p["name"]: p for p in record["local_parameters"]}
    assert by_name["shift"]["payload"] == [{"t": "spelled", "v": "np.array([-1, -1, 0, 1])"}]


def test_a_constructor_over_names_says_which_name(tmp_path: Path) -> None:
    """``(/nc, nc, nc, nc + 1/)`` cannot be evaluated here, and the reason has
    to name ``nc`` the way every other unevaluable expression does -- "more
    than literals" said only that something was wrong."""
    record = constants.extract(_write(tmp_path, "arrp.f90", ARRAY_PARAMS))
    by_name = {p["name"]: p for p in record["local_parameters"]}
    assert by_name["imax"]["kind"] == "skip"
    assert "unknown name 'nc'" in by_name["imax"]["payload"]


def test_a_call_to_a_host_associated_procedure_is_a_call_not_a_read(tmp_path: Path) -> None:
    """An internal procedure is filed under ``host/name``; a call site spells
    the bare name.

    ``scope_for`` keyed its subprogram table by ``subprogram_key``, which is
    right for choosing which subprogram to analyse and wrong for the only
    question the table is asked afterwards -- "is this name a call, or an
    array being indexed". ``norm(n, a)`` therefore looked like an array
    element read, and the translation counts it as a call, so the two sides
    disagreed on every block that calls a host-associated procedure. Keyed by
    the bare name, as the pipeline this was migrated from does.
    """
    source = """\
module hosted
implicit none
contains
subroutine outer(n, a, out)
  integer, intent(in) :: n
  real, intent(in) :: a(n)
  real, intent(out) :: out
  out = norm(n, a)
contains
  function norm(m, v) result(r)
    integer, intent(in) :: m
    real, intent(in) :: v(m)
    real :: r
    r = sum(v(1:m))
  end function norm
end subroutine outer
end module hosted
"""
    from recast.fortran import rwset

    src = _write(tmp_path, "hosted.f90", source)
    record = interface.extract(src)
    scope = rwset.scope_for(record, "outer")
    assert "norm" in scope.subprograms, "the bare name is the spelling a call site uses"
    node = next(
        s
        for s in walk(parse(src), (f03.Subroutine_Subprogram,))
        if str(walk(s, (f03.Subroutine_Stmt,))[0].children[1]).lower() == "outer"
    )
    reads = set().union(*(set(b["reads"]) for b in rwset.block_rwsets(node, scope)))
    assert "norm" not in reads, "a call is not a read of its own name"
    assert {"n", "a"} <= reads


ASSOCIATE = """\
module assoc_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
  type inst_t
    real(r8), pointer :: dpai(:,:)
    real(r8), pointer :: cp(:,:)
  end type inst_t
contains
  subroutine heat(n, filter, inst)
    integer, intent(in) :: n
    integer, intent(in) :: filter(:)
    type(inst_t), intent(inout) :: inst
    integer :: fp, p
    real(r8) :: w
    associate ( &
    dpai => inst%dpai , &
    cp   => inst%cp     &
    )
    do fp = 1, n
       p = filter(fp)
       if (dpai(p,1) > 0._r8) then
          w = dpai(p,1) * 2._r8
          cp(p,1) = w
       end if
    end do
    end associate
  end subroutine heat
end module assoc_mod
"""


def test_an_associate_binds_its_aliases_and_analyses_its_body(tmp_path: Path) -> None:
    """``associate (a => x%c)`` fell through to the conservative fallback,
    which reported every name in the whole construct as a read and none as a
    write -- so every block of a model whose physics is written this way
    (CLM-ml: all of it) failed the static gate. The emitter spells the
    construct as alias assignments followed by the body, and the sets here
    now say the same."""
    from recast.fortran import rwset

    src = _write(tmp_path, "assoc.f90", ASSOCIATE)
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(
        s
        for s in walk(parse(src), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(s, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == "heat"
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "heat"))}
    (block,) = blocks.values()
    assert {"dpai", "cp", "fp", "p", "w"} <= set(block["writes"])
    assert {"inst", "n", "filter", "dpai", "w"} <= set(block["reads"])
    assert "cp" not in block["reads"]


def test_an_associate_that_only_reads_its_selector_reads_it(tmp_path: Path) -> None:
    """numfor's ``csplint`` has an internal function whose whole use of the
    host's ``csp`` is ``associate (A => csp%S(4, :))`` and a read of ``A``;
    the selector counted as a write of ``csp``, and a function reference
    cannot carry a host write back, so the block was refused (#49). The
    alias is the selector: a body that only reads the alias reads the
    variable, and the read-only pass can prove ``intent(in)``; one that
    assigns the alias, or hands it to a dummy the callee writes, changes it,
    through as many associations as the alias is passed through."""
    from recast.fortran import interface

    source = """\
module assoc_intent
  implicit none
  type :: table
    real :: s(4, 8)
  end type table
contains
  subroutine bump(v)
    real, intent(inout) :: v(:)
    v = v + 1.0
  end subroutine bump
  function total(csp, i, seen, edited, handed, twice) result(y)
    type(table), intent(in) :: csp
    integer, intent(in) :: i
    real :: seen(8), edited(8), handed(8), twice(8)
    real :: y
    associate (a => csp%s(4, :), b => seen, c => edited, d => handed, e => twice)
      y = a(i) + b(i)
      c(i) = y
      call bump(d)
      associate (f => e(1:2))
        f(1) = y
      end associate
    end associate
  end function total
end module assoc_intent
"""
    record = interface.extract(_write(tmp_path, "assoc_intent.f90", source), kind_assumptions=KINDS)
    intents = {a["name"]: a["intent"] for a in record["subprograms"][1]["args"]}
    assert intents["seen"] == "IN"  # only read, through its alias
    assert intents["edited"] != "IN"  # assigned through its alias
    assert intents["handed"] != "IN"  # handed through its alias to an intent(inout) dummy
    assert intents["twice"] != "IN"  # assigned through an alias of its alias


REBASED_COMPONENT = """\
module con_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
  integer, parameter :: mxpft = 3
  type con_t
    real(r8), allocatable :: slatop(:)
    real(r8), allocatable :: plain(:)
    real(r8), pointer :: tbi(:,:)
  end type con_t
  type(con_t), public :: con
contains
  subroutine init(this, begp, endp)
    class(con_t) :: this
    integer, intent(in) :: begp, endp
    allocate (this%slatop(0:mxpft))
    allocate (this%plain(mxpft))
    allocate (this%tbi(begp:endp, 0:mxpft))
  end subroutine init
end module con_mod
"""


def test_a_component_allocated_from_zero_carries_its_lower_bound(tmp_path: Path) -> None:
    """``allocate (this%slatop(0:mxpft))`` in a type's init routine sets a
    lower bound the ``(:)`` declaration does not carry; without it every
    ``pftcon%slatop(itype)`` in the model was shifted by one and read the
    wrong plant functional type (caught bit-exact on CLM-ml's
    LeafHeatCapacity)."""
    src = _write(tmp_path, "con.f90", REBASED_COMPONENT)
    record = interface.extract(src, kind_assumptions=KINDS)
    comps = record["types"]["con_t"]
    assert comps["slatop"]["allocated_dims"] == [{"lb": "0", "ub": "mxpft"}]
    assert "allocated_dims" not in comps["plain"]
    # Per axis: ``begp`` is a local nobody else can see, so that axis keeps
    # the unit origin; the ``0:`` beside it is still recorded (CLM-ml's
    # ``tbi_profile(begp:endp, 0:nlevmlcan)`` was read one layer off).
    assert comps["tbi"]["allocated_dims"] == [{"lb": "1", "ub": "endp"}, {"lb": "0", "ub": "mxpft"}]


def test_a_subscript_reads_the_names_in_its_declared_lower_bound(tmp_path: Path) -> None:
    """``rho(bounds%begp:bounds%endp)`` then ``rho(p)``: the address is
    ``p - bounds%begp``, which the translation spells out and the source
    computes silently; both sides read ``bounds`` (CLM-ml's SolarRadiation)."""
    from recast.fortran import rwset

    source = REBASED_COMPONENT.replace(
        "  subroutine init(this, begp, endp)\n",
        "  subroutine use_it(b, p, v)\n    type(con_t), intent(in) :: b\n"
        "    integer, intent(in) :: p\n    real(r8), intent(out) :: v\n"
        "    real(r8) :: rho(b%mxpft:2*b%mxpft)\n    rho(p) = 1._r8\n    v = rho(p)\n"
        "  end subroutine use_it\n\n  subroutine init(this, begp, endp)\n",
    ).replace(
        "    real(r8), allocatable :: slatop(:)\n",
        "    real(r8), allocatable :: slatop(:)\n    integer :: mxpft\n",
    )
    src = _write(tmp_path, "lb.f90", source)
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(
        s
        for s in walk(parse(src), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(s, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == "use_it"
    )
    blocks = rwset.block_rwsets(node, rwset.scope_for(record, "use_it"))
    assert all("b" in b["reads"] for b in blocks), blocks


def _use_it_blocks(tmp_path: Path, body: str, extra_decl: str = "") -> list[dict[str, Any]]:
    """``use_it(b, p, v)`` over ``rho(b%mxpft:2*b%mxpft)`` with ``body`` as its statements."""
    from recast.fortran import rwset

    source = REBASED_COMPONENT.replace(
        "  subroutine init(this, begp, endp)\n",
        "  subroutine use_it(b, p, v)\n    type(con_t), intent(in) :: b\n"
        "    integer, intent(in) :: p\n    real(r8), intent(out) :: v\n"
        f"    real(r8) :: rho(b%mxpft:2*b%mxpft)\n{extra_decl}{body}"
        "  end subroutine use_it\n\n  subroutine init(this, begp, endp)\n",
    ).replace(
        "    real(r8), allocatable :: slatop(:)\n",
        "    real(r8), allocatable :: slatop(:)\n    integer :: mxpft\n",
    )
    src = _write(tmp_path, "lb.f90", source)
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(
        s
        for s in walk(parse(src), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(s, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == "use_it"
    )
    return rwset.block_rwsets(node, rwset.scope_for(record, "use_it"))


def test_a_bare_section_reads_no_lower_bound(tmp_path: Path) -> None:
    """``rho(:) = 1`` over an axis declared ``b%mxpft:`` is emitted as
    ``rho[:] = 1``: no shift, so no read of ``b``. The element ``rho(p)`` on
    the next line still shifts and still reads it (#107: ELM's
    ``bmatrix(begc:endc, :, :) = 0`` was scored a read of ``nlevsno`` the
    translation does not make)."""
    blocks = _use_it_blocks(tmp_path, "    rho(:) = 1._r8\n    v = rho(p)\n")
    whole, element = blocks[0], blocks[1]
    assert "b" not in whole["reads"], whole
    assert "b" in element["reads"], element


def test_a_direct_component_subscript_reads_its_allocated_lower_bound(tmp_path: Path) -> None:
    """``con%tbi(p, 1)`` over a component allocated ``(begp:endp, -mxpft+1:mxpft)``
    is ``tbi[p - 1, (1) - (-mxpft + 1)]`` on the target side: a read of
    ``mxpft`` through the second axis's origin, which the source made only
    through the declaration. Counted for an associate alias since the
    rebased-component rule, and for the direct reference now; a bare ``:``
    on that axis reads nothing (#107: ELM's ``col_pp%z(c, 1)``)."""
    from recast.fortran import rwset

    source = REBASED_COMPONENT.replace(
        "    allocate (this%tbi(begp:endp, 0:mxpft))\n",
        "    allocate (this%tbi(begp:endp, -mxpft+1:mxpft))\n",
    ).replace(
        "  subroutine init(this, begp, endp)\n",
        "  subroutine use_con(p, v, w)\n    integer, intent(in) :: p\n"
        "    real(r8), intent(out) :: v, w\n"
        "    v = con%tbi(p, 1)\n    w = sum(con%tbi(p, :))\n    con%tbi(p, 1) = v\n"
        "  end subroutine use_con\n\n  subroutine init(this, begp, endp)\n",
    )
    src = _write(tmp_path, "con.f90", source)
    record = interface.extract(src, kind_assumptions=KINDS)
    assert record["types"]["con_t"]["tbi"]["allocated_dims"][1]["lb"].replace(" ", "") == "-mxpft+1"
    node = next(
        s
        for s in walk(parse(src), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(s, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower()
        == "use_con"
    )
    element, section, written = rwset.block_rwsets(node, rwset.scope_for(record, "use_con"))
    assert {"con", "p", "mxpft"} <= set(element["reads"]), element
    assert "mxpft" not in section["reads"] and "con" in section["reads"], section
    assert "mxpft" in written["reads"] and "con" in written["writes"], written


def test_an_interface_bodys_dummies_are_not_module_state(tmp_path):
    """``interface / subroutine func(x, val)`` declares the interface's
    dummies, not module variables; a subprogram with its own dummy ``x``
    reads no module state through it."""
    from recast.fortran import interface

    src = tmp_path / "solver_mod.f90"
    src.write_text(
        "module solver_mod\n"
        "  implicit none\n"
        "  real(8) :: shared = 1.0d0\n"
        "  interface\n"
        "    subroutine func(x, val)\n"
        "      real(8), intent(in) :: x\n"
        "      real(8), intent(out) :: val\n"
        "    end subroutine func\n"
        "  end interface\n"
        "contains\n"
        "  function twice(x) result(y)\n"
        "    real(8), intent(in) :: x\n"
        "    real(8) :: y\n"
        "    y = 2.0d0 * x * shared\n"
        "  end function twice\n"
        "end module solver_mod\n"
    )
    record = interface.extract(src)
    assert [m["name"] for m in record["module_state"]] == ["shared"]
    (twice,) = record["subprograms"]
    assert twice["module_state_read"] == ["shared"]


def test_a_malformed_end_statement_does_not_exit_the_process(tmp_path: Path) -> None:
    """fparser's reader logs ``expected <subroutine-name> is X but got Y``
    and then calls ``sys.exit(1)``, which ended the discovery of a whole
    tree on one stub file (E3SM's external_models/emi/.../clm_varctl.F90).
    The reader is told not to exit: the line is ignored, as its own message
    says, and the parse answers for itself."""
    source = tmp_path / "bad_end.f90"
    source.write_text(
        "module bad_end\n"
        "  implicit none\n"
        "  logical :: flag = .false.\n"
        "contains\n"
        "  subroutine set_flag(flag_in)\n"
        "    logical, intent(in) :: flag_in\n"
        "    flag = flag_in\n"
        "  end subroutine set_other_flag\n"
        "end module bad_end\n"
    )
    try:
        parse(source)
    except SystemExit:  # pragma: no cover - the defect
        pytest.fail("parse called sys.exit on a malformed end statement")
    except Exception:  # a syntax error is an acceptable answer
        pass


def test_a_format_statement_does_not_stop_the_read_write_analysis(tmp_path: Path) -> None:
    """``FORMAT(I4.4, '-', I2.2)``: fparser hangs the *class*
    ``Int_Literal_Constant`` under the ``Data_Edit_Desc``, and walking it as
    a node raised ``TypeError: 'property' object is not iterable`` out of
    ``expr_reads`` -- the whole module's analysis (ELM's histFileMod) with it."""
    from recast.fortran.rwset import block_rwsets, scope_for

    source = tmp_path / "fmt.f90"
    source.write_text(
        "module fmt_mod\n"
        "  implicit none\n"
        "contains\n"
        "  subroutine stamp(yr, mon, day, text)\n"
        "    integer, intent(in) :: yr, mon, day\n"
        "    character(len=10), intent(out) :: text\n"
        "    write(text, 10) yr, mon, day\n"
        "10  format(I4.4, '-', I2.2, '-', I2.2)\n"
        "  end subroutine stamp\n"
        "end module fmt_mod\n"
    )
    record = interface.extract(source)
    node = next(iter(walk(parse(source), f03.Subroutine_Subprogram)))
    blocks = block_rwsets(node, scope_for(record, "stamp"))
    assert any("text" in b["writes"] for b in blocks)


def test_an_internal_functions_result_is_not_host_associated(tmp_path: Path) -> None:
    """``get_tolerance(b) result(tol)`` inside a host that declares its own
    ``tol``: the result variable shadows the host's, so it is not
    host-associated -- reported as such, it was passed as a trailing actual
    the Fortran does not have (translator #43). A host variable the function
    really reads stays reported."""
    source = tmp_path / "shadow.f90"
    source.write_text(
        "module shadow\n"
        "  implicit none\n"
        "contains\n"
        "  subroutine bracket(b, outv)\n"
        "    real(8), intent(in) :: b\n"
        "    real(8), intent(out) :: outv\n"
        "    real(8) :: tol, scale\n"
        "    scale = 2.0d0\n"
        "    tol = get_tolerance(b)\n"
        "    outv = tol\n"
        "  contains\n"
        "    pure function get_tolerance(b) result(tol)\n"
        "      real(8), intent(in) :: b\n"
        "      real(8) :: tol\n"
        "      tol = scale * abs(b)\n"
        "    end function get_tolerance\n"
        "  end subroutine bracket\n"
        "end module shadow\n"
    )
    record = interface.extract(source)
    inner = next(s for s in record["subprograms"] if s["name"] == "get_tolerance")
    assert inner["host"] == "bracket"
    assert inner.get("host_vars") == ["scale"]


def test_character_parameters_fold_and_fit_or_stay_a_skip() -> None:
    """#47 both ways: a bare literal and a foldable expression are values,
    fitted to the declared length as a Fortran assignment would; what cannot
    be folded -- a name the scope does not know -- is a skip with the reason,
    never a rendered ``A / / B`` (numfor's ``strings.f90``, twenty units)."""
    from recast.fortran.constants import char_length, classify_init

    known = {"ascii_lowercase", "accented_lowercase"}
    assert classify_init("'abc'", known) == ("str", "abc")
    assert classify_init("'it''s'", known) == ("str", "it's")
    assert classify_init("'ab'", known, {}, 6) == ("str", "ab    ")
    assert classify_init("'abcdef'", known, {}, 2) == ("str", "ab")
    values = {"ascii_lowercase": "abc", "accented_lowercase": "\u00e1\u00e9"}
    assert classify_init("ascii_lowercase // accented_lowercase", known, values) == (
        "str",
        "abc\u00e1\u00e9",
    )
    assert classify_init("' ' // achar(9)", known) == ("str", " \t")
    assert classify_init("repeat('ab', 2) // trim('x  ') // new_line('a')", known) == (
        "str",
        "ababx\n",
    )
    assert classify_init("adjustl('  cd')", known) == ("str", "cd  ")
    kind, why = classify_init("ascii_lowercase // accented_lowercase", known)
    assert kind == "skip" and "character expression" in why
    assert classify_init("'a' // nothere", known, values)[0] == "skip"
    assert (char_length("CHARACTER(LEN = 4)"), char_length("CHARACTER(LEN = *)")) == (4, "*")
    assert (char_length("CHARACTER"), char_length("CHARACTER(LEN = n)")) == (1, None)
    assert char_length("CHARACTER", "c*6") == 6


def test_a_kind_inquiry_on_the_constant_itself_is_kept(tmp_path: Path) -> None:
    """``tol = max( 1.e-10_core_rknd, epsilon(tol) )`` (CLUBB's
    penta_bicgstab_solver): the only legal self-reference, asking the
    constant's own kind. It cannot be a ``ref`` to a name not yet defined, and
    the target renders the kind's epsilon with no argument."""
    src = """\
module self_mod
  implicit none
  integer, parameter :: core_rknd = 8
  real( kind = core_rknd ), parameter :: tol = max( 1.e-10_core_rknd, epsilon(tol) )
end module self_mod
"""
    _write(tmp_path, "self.f90", src)
    payload = _param(constants.extract(tmp_path / "self.f90"), "tol")["payload"]
    assert payload == [
        {
            "t": "call",
            "v": "max",
            "args": [
                [{"t": "real", "v": "1.e-10", "dtype": "float64"}],
                [{"t": "call", "v": "epsilon", "args": [], "dtype": "float64"}],
            ],
            "dtype": "float64",
        }
    ]


KINDED = """\
module kinded_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  integer, parameter :: sp = 4
  real(4) :: x4
  real(r8), parameter :: pi = 3.141592653589793_r8
  real(r8), parameter :: e_default = epsilon(1.0)
  real(r8), parameter :: e_double = epsilon(pi)
  real(r8), parameter :: e_x4 = epsilon(x4)
  real(r8), parameter :: h_single = huge(1.0_sp)
  real(r8), parameter :: r_default = real(0.1d0)
  real(r8), parameter :: r_single = real(0.1d0, sp)
  real(r8), parameter :: r_double = real(0.1, r8)
  real(r8), parameter :: fine = 0.5 * pi
  real(r8), parameter :: coarse = 0.1 * 3
  real(4), parameter :: tenth = 0.1d0
  real(4), parameter :: twice = 2.0 * tenth
  real, parameter :: g = 9.81
  real(wp), parameter :: unplaced = 1.0_wp
end module kinded_mod
"""


def _kinded(tmp_path: Path, **kinds: str) -> tuple[dict, dict]:
    """The record and the generated constants module, executed."""
    from recast.transform.numpy.constants import constants_module

    record = constants.extract(_write(tmp_path, "kinded.f90", KINDED), kind_assumptions=kinds)
    scope: dict = {}
    exec(constants_module(record), scope)  # generated text under test
    return record, scope


def test_kind_inquiries_are_of_the_argument_kind(tmp_path: Path) -> None:
    """``epsilon(1.0)`` is the default real's, ``epsilon(pi)`` the double's,
    and ``epsilon(x4)`` of a real(4) variable the single's -- 2**-23, not
    2**-52 -- whatever kind the constant is declared with. The 64-bit
    spelling stood for all three, and was off by sixteen orders of
    magnitude on two."""
    import numpy as np

    record, scope = _kinded(tmp_path)
    assert scope["E_DEFAULT"] == np.finfo(np.float32).eps
    assert scope["E_X4"] == np.finfo(np.float32).eps
    assert scope["E_DOUBLE"] == np.finfo(np.float64).eps
    assert scope["H_SINGLE"] == np.finfo(np.float32).max
    assert _param(record, "e_x4")["payload"] == [
        {"t": "call", "v": "epsilon", "args": [], "dtype": "float32"}
    ]


def test_a_conversion_is_folded_at_its_result_kind(tmp_path: Path) -> None:
    """``real(0.1d0)`` is single precision (the default real), ``real(x,
    sp)`` too, ``real(0.1, r8)`` double of a single value: each is spelled at
    its own kind. All three were ``np.float64(...)``."""
    import numpy as np

    _record, scope = _kinded(tmp_path)
    single_tenth = np.float64(np.float32(0.1))
    assert scope["R_DEFAULT"] == single_tenth != np.float64(0.1)
    assert scope["R_SINGLE"] == single_tenth
    assert scope["R_DOUBLE"] == single_tenth, "the literal was single before it was widened"


def test_a_fold_the_compiler_does_in_single_is_folded_in_single(tmp_path: Path) -> None:
    """``0.1 * 3`` in a double constant is multiplied in single by the
    compiler (the integer is promoted to the *single* real); ``2.0 *
    tenth`` in a single constant likewise. The fold evaluates both in NumPy
    float32 (``fold32``), never in double. A lone default-real literal
    beside a double stays: one single operand is widened at its first
    operation, exactly."""
    import numpy as np

    record, scope = _kinded(tmp_path)
    assert scope["FINE"] == np.float32(0.5) * np.float64(np.pi), "0.5 exact; the product double"
    assert _param(record, "coarse")["storage"] == "fold32"
    assert scope["COARSE"] == np.float64(np.float32(np.float32(0.1) * np.float32(3)))
    assert _param(record, "twice")["storage"] == "fold32"
    assert scope["TWICE"] == np.float64(np.float32(np.float32(2.0) * np.float32(scope["TENTH"])))
    # A single constant initialized from a double literal is rounded to
    # single, and a default-real one is single: what the compiler stores.
    assert scope["TENTH"] == np.float64(np.float32(0.1))
    assert scope["G"] == np.float64(np.float32(9.81))
    assert _param(record, "tenth")["dtype"] == "float32"


def test_a_kind_nothing_defines_is_skipped_until_assumed(tmp_path: Path) -> None:
    """``real(wp)`` where no parameter of the file and no assumption says what
    ``wp`` is: the constant is skipped with the reason, not folded at a
    guessed width. ``kind_assumptions`` supplies it and it folds -- at that
    width. Nothing in the engine knows a domain's kind names any more."""
    import numpy as np

    record, scope = _kinded(tmp_path)
    unplaced = _param(record, "unplaced")
    assert unplaced["kind"] == "skip" and "wp" in unplaced["payload"]
    assert unplaced["dtype"] is None and "UNPLACED" not in scope
    record, scope = _kinded(tmp_path, wp="float32")
    assert _param(record, "unplaced")["dtype"] == "float32"
    assert scope["UNPLACED"] == np.float64(np.float32(1.0))


# --- what a dummy's bound may name ------------------------------------------

LOCAL_PARAMETER_BOUNDS = """\
module weights_mod
  implicit none
  private
  public :: lhs_weights
contains
  subroutine lhs_weights( ngrdcol, nzm, weights, lhs )
    integer, parameter :: t_above = 1, t_below = 2
    integer, parameter :: nd = 3
    integer, intent(in) :: ngrdcol, nzm
    real, intent(in), dimension(ngrdcol, nzm, t_above:t_below) :: weights
    real, intent(out), dimension(-nd:nd, ngrdcol) :: lhs
    lhs = 0.0
    lhs(0, :) = weights(:, 1, t_above) + weights(:, 1, t_below)
  end subroutine lhs_weights
end module weights_mod
"""


def test_a_bound_naming_a_local_parameter_is_folded_to_its_value(tmp_path: Path) -> None:
    """CLUBB's ``w_term_ma_zt_lhs`` sizes a dummy with the subroutine's own
    ``integer, parameter :: t_above = 1, t_below = 2``. No consumer of the
    record can see that name -- the wrapper does not compile, the sampler
    has no table for it -- and every one can use the value."""
    record = interface.extract(_write(tmp_path, "weights.f90", LOCAL_PARAMETER_BOUNDS))
    (sub,) = record["subprograms"]
    weights = next(a for a in sub["args"] if a["name"] == "weights")
    assert weights["dims"][2] == {"lb": "1", "ub": "2"}
    assert sub["folded_bounds"] == {
        "weights[2].lb": "t_above -> 1",
        "weights[2].ub": "t_below -> 2",
        "lhs[0].lb": "- nd -> -3",
        "lhs[0].ub": "nd -> 3",
    }
    # ``-nd`` is the parameter inside a sign: folded on this end too, so the
    # record the sampler reads is not half-folded (ledger #32 row 6).
    lhs = next(a for a in sub["args"] if a["name"] == "lhs")
    assert lhs["dims"][0] == {"lb": "-3", "ub": "3"}


PUBLIC_GENERIC = """\
module solve_mod
  implicit none
  private
  public :: solve
  interface solve
    module procedure solve_one, solve_many
  end interface
contains
  subroutine solve_one( n, x )
    integer, intent(in) :: n
    real, intent(inout) :: x(n)
    x = 2.0 * x
  end subroutine solve_one
  subroutine solve_many( n, m, x )
    integer, intent(in) :: n, m
    real, intent(inout) :: x(n, m)
    x = 2.0 * x
  end subroutine solve_many
  subroutine helper( n, x )
    integer, intent(in) :: n
    real, intent(inout) :: x(n)
    x = x
  end subroutine helper
end module solve_mod
"""


def test_the_specifics_of_a_public_generic_are_public_through_it(tmp_path: Path) -> None:
    """CLUBB's banded solvers export one generic over private specifics.
    Each specific is reachable, so it is gate-visible, and ``public_via``
    says what the wrapper has to call it through."""
    record = interface.extract(_write(tmp_path, "solve.f90", PUBLIC_GENERIC))
    by_name = {s["name"]: s for s in record["subprograms"]}
    assert by_name["solve_one"]["public"] and by_name["solve_one"]["public_via"] == "solve"
    assert by_name["solve_many"]["public"] and by_name["solve_many"]["public_via"] == "solve"
    assert not by_name["helper"]["public"] and "public_via" not in by_name["helper"]
    assert record["generics"] == {"solve": ["solve_one", "solve_many"]}


def test_a_siblings_generic_is_a_procedure_to_the_read_write_scope(tmp_path: Path) -> None:
    """A call into a companion spells the generic (CLUBB's ``zt2zm_api``);
    without an entry for it the scope counted the name as a read of data."""
    record = interface.extract(_write(tmp_path, "solve.f90", PUBLIC_GENERIC))
    table = interface.companion_externals(record)
    assert table["solve"]["kind"] == "subroutine"
    assert table["solve"]["out_positions"] == [1, 2]  # the union, for a call of no known arity
    # ... and each specific with its arity, for the scope to pick by the actuals.
    assert [(x["name"], x["args"], x["out_positions"]) for x in table["solve"]["specifics"]] == [
        ("solve_one", 2, [1]),
        ("solve_many", 3, [2]),
    ]
    assert table["solve_one"]["out_positions"] == [1]


def test_a_quotient_of_real_parameters_is_a_real_quotient(tmp_path: Path) -> None:
    """CLUBB's ``ep = Rd / Rv``: no literal in sight, two real parameters.
    The old rule -- no real literal means integer arithmetic throughout --
    folded it to zero. The declared types decide."""
    import numpy as np

    from recast.transform.numpy.constants import use_constants_module

    src = """\
module gas_mod
  implicit none
  integer, parameter :: core_rknd = 8
  real( kind = core_rknd ), parameter :: rd = 287.04_core_rknd, rv = 461.5_core_rknd
  real( kind = core_rknd ), parameter :: ep = rd / rv
  real( kind = core_rknd ), parameter :: ep2 = 1.0_core_rknd / ep
  integer, parameter :: runge_kutta_type = 45
  integer, parameter :: nrk = runge_kutta_type / 10
end module gas_mod
"""
    _write(tmp_path, "gas.f90", src)
    resolved = use.resolve(["ep2", "nrk"], [tmp_path / "gas.f90"])
    assert {r["name"]: r["dtype"] for r in resolved}["ep"] == "real"
    scope: dict[str, object] = {}
    exec(use_constants_module(resolved, "gas_mod"), scope)  # generated text under test
    assert scope["EP"] == np.float64(287.04) / np.float64(461.5)
    assert scope["EP2"] == np.float64(1.0) / scope["EP"]
    assert scope["NRK"] == 4


STUBBED_CALLER = """\
module budget_mod
  use stats_mod, only: stats_type, stats_update
  implicit none
  private
  public :: tend
contains
  subroutine tend( n, x, stats )
    integer, intent(in) :: n
    real, dimension(n), intent(inout) :: x
    type(stats_type), intent(inout) :: stats
    real, dimension(n) :: stats_tmp
    x = 2.0 * x
    if ( stats%l_sample ) then
      stats_tmp = x / 2.0
      call stats_update( "x_budget", stats_tmp, stats )
    end if
  end subroutine tend
end module budget_mod
"""


def test_a_call_into_a_stubbed_module_reads_and_writes_nothing(tmp_path: Path) -> None:
    """CLUBB brackets its budgets with calls into stats_netcdf, a stub: the
    translation emits ``pass`` for them, so the source side must not count
    their actuals either -- ``stats_tmp`` was a read only the source saw."""
    from recast.fortran.frontend import FortranFrontend

    _write(tmp_path, "budget.f90", STUBBED_CALLER)
    frontend = FortranFrontend(stub_modules=["stats_mod"])
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == "fortran:budget_mod")
    facts = frontend.analyze(unit, tmp_path)
    assert facts.interface  # analysed without the stub module in the tree
    blocks = facts.effects["fortran:budget_mod/tend"]["blocks"]
    reads = {name for block in blocks for name in block.get("reads", [])}
    assert "stats_tmp" not in reads and "x_budget" not in reads


KEYWORD_CALLER = """\
module caller_mod
  use solve_mod, only: solve
  implicit none
  private
  public :: run
contains
  subroutine run( n, m, x, rc )
    integer, intent(in) :: n, m
    real, intent(inout) :: x(n, m)
    real, intent(out) :: rc
    call solve( n, m, x, rcond = rc )
  end subroutine run
end module caller_mod
"""

SOLVER_WITH_OPTIONAL = """\
module solve_mod
  implicit none
  private
  public :: solve
  interface solve
    module procedure solve_one, solve_many
  end interface
contains
  subroutine solve_one( n, x, rcond )
    integer, intent(in) :: n
    real, intent(inout) :: x(n)
    real, intent(out), optional :: rcond
    x = 2.0 * x
    if ( present( rcond ) ) rcond = 1.0
  end subroutine solve_one
  subroutine solve_many( n, m, x, rcond )
    integer, intent(in) :: n, m
    real, intent(inout) :: x(n, m)
    real, intent(out), optional :: rcond
    x = 2.0 * x
    if ( present( rcond ) ) rcond = 1.0
  end subroutine solve_many
end module solve_mod
"""


def test_a_keyword_actual_into_a_siblings_generic_lands_on_its_own_position(tmp_path: Path) -> None:
    """``call band_solve( ..., solut, rcond = rcond )`` (CLUBB): the keyword
    names an optional OUT dummy at the end. Bound by position it fell on the
    dummy before it and was read; bound by name it is written, not read --
    and the specific is picked with the optional counted."""
    from recast.fortran.frontend import FortranFrontend

    _write(tmp_path, "solve.f90", SOLVER_WITH_OPTIONAL)
    _write(tmp_path, "caller.f90", KEYWORD_CALLER)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == "fortran:caller_mod")
    facts = frontend.analyze(unit, tmp_path)
    (block,) = facts.effects["fortran:caller_mod/run"]["blocks"]
    assert "rc" in block["writes"] and "rc" not in block["reads"]
    assert "x" in block["writes"] and "x" in block["reads"]  # INOUT: both


RANK_OVERLOADED_SOLVER = """
module solve_mod
  implicit none
  private
  public :: solve
  interface solve
    module procedure solve_one, solve_many
  end interface solve
contains
  subroutine solve_one( n, flag, a, x, rc )
    integer, intent(in) :: n
    logical, intent(in) :: flag
    real, intent(inout) :: a(n)
    real, intent(out) :: x(n)
    real, intent(out), optional :: rc
    x = a
    if ( present(rc) ) rc = 1.0
  end subroutine solve_one
  subroutine solve_many( n, m, flag, a, x )
    integer, intent(in) :: n, m
    logical, intent(in) :: flag
    real, intent(inout) :: a(n, m)
    real, intent(out) :: x(n, m)
    x = a
  end subroutine solve_many
end module solve_mod
"""

RANK_CALLER = """
module caller_mod
  use solve_mod, only: solve
  implicit none
contains
  subroutine run( n, m, flag, a, x )
    integer, intent(in) :: n, m
    logical, intent(in) :: flag
    real, intent(inout) :: a(n, m)
    real, intent(out) :: x(n, m)
    call solve( n, m, flag, a, x )
  end subroutine run
end module caller_mod
"""


def test_specifics_of_one_arity_are_told_apart_by_rank(tmp_path: Path) -> None:
    """CLUBB's ``tridiag_solve``: the single-rhs specific with its optional
    ``rcond`` takes as many actuals as the multiple-rhs one without. Picked
    by count alone the first won, and ``l_implemented`` -- an IN logical on
    the position where the other specific's ``rhs`` sits -- was scored
    written. The ranks of the actuals pick the specific whose dummies match."""
    from recast.fortran.frontend import FortranFrontend

    _write(tmp_path, "solve.f90", RANK_OVERLOADED_SOLVER)
    _write(tmp_path, "caller.f90", RANK_CALLER)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == "fortran:caller_mod")
    facts = frontend.analyze(unit, tmp_path)
    (block,) = facts.effects["fortran:caller_mod/run"]["blocks"]
    assert "flag" not in block["writes"] and "flag" in block["reads"]
    assert "x" in block["writes"] and "x" not in block["reads"]
    assert "a" in block["writes"] and "a" in block["reads"]


COMPONENT_OUT_CALLER = """
module pdf_mod
  implicit none
  type pdf_type
    real, allocatable :: chi(:), eta(:)
  end type pdf_type
contains
  subroutine fill( n, chi, eta )
    integer, intent(in) :: n
    real, intent(in) :: chi(n)
    real, intent(out) :: eta(n)
    eta = chi
  end subroutine fill
  subroutine run( n, p )
    integer, intent(in) :: n
    type(pdf_type), intent(inout) :: p
    call fill( n, p%chi, p%eta )
  end subroutine run
end module pdf_mod
"""


def test_a_component_out_actual_reads_no_variable_of_the_components_name(tmp_path: Path) -> None:
    """``call fill( n, p%chi, p%eta )`` (CLUBB's pdf_closure passes
    ``pdf_params%chi_1`` and friends as OUT actuals): the object is written.
    The component's bare name was counted as a read of a variable ``eta``
    that the scope does not have; the translation, spelling the attribute,
    read no such thing, and the block disagreed."""
    from recast.fortran.frontend import FortranFrontend

    _write(tmp_path, "pdf.f90", COMPONENT_OUT_CALLER)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == "fortran:pdf_mod")
    facts = frontend.analyze(unit, tmp_path)
    (block,) = facts.effects["fortran:pdf_mod/run"]["blocks"]
    assert "p" in block["writes"] and "p" in block["reads"]
    assert "eta" not in block["reads"] and "chi" not in block["reads"]


HANDS_ON_SOLVER = """
module solve_mod
  implicit none
contains
  subroutine solve( n, a, x, rc )
    integer, intent(in) :: n
    real, intent(in) :: a(n)
    real, intent(out) :: x(n)
    real, intent(out), optional :: rc
    x = a
    if ( present(rc) ) rc = 1.0
  end subroutine solve
end module solve_mod
"""

HANDS_ON_CALLER = """
module relay_mod
  use solve_mod, only: solve
  implicit none
contains
  subroutine outer( n, a, x, rc )
    integer, intent(in) :: n
    real, intent(in) :: a(n)
    real, intent(out) :: x(n)
    real, intent(out), optional :: rc
    call solve( n, a, x, rc = rc )
  end subroutine outer
  subroutine own( n, a, x, rc )
    integer, intent(in) :: n
    real, intent(in) :: a(n)
    real, intent(out) :: x(n)
    real, intent(out), optional :: rc
    call inner( n, a, x, rc )
  end subroutine own
  subroutine inner( n, a, x, rc )
    integer, intent(in) :: n
    real, intent(in) :: a(n)
    real, intent(out) :: x(n)
    real, intent(out), optional :: rc
    x = a
    if ( present(rc) ) rc = 2.0
  end subroutine inner
end module relay_mod
"""


def test_an_optional_handed_on_to_an_optional_out_is_read_for_its_presence(tmp_path: Path) -> None:
    """``call solve( ..., rc = rc )`` with the caller's own optional ``rc``:
    the callee asks ``present(rc)``, which the translation spells as the
    caller's ``want_rc`` sentinel -- a read of ``rc`` on the target side.
    The source side scored only the write, and CLUBB's xm_wpxp_solve
    disagreed on the one block that hands ``rcond`` to band_solve. Both a
    sibling's procedure and one of this module count it."""
    from recast.fortran.frontend import FortranFrontend

    _write(tmp_path, "solve.f90", HANDS_ON_SOLVER)
    _write(tmp_path, "relay.f90", HANDS_ON_CALLER)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == "fortran:relay_mod")
    facts = frontend.analyze(unit, tmp_path)
    (block,) = facts.effects["fortran:relay_mod/outer"]["blocks"]
    assert "rc" in block["reads"] and "rc" in block["writes"]
    (block,) = facts.effects["fortran:relay_mod/own"]["blocks"]
    assert "rc" in block["reads"] and "rc" in block["writes"]


CALLBACK = """\
module callback_mod
  implicit none
  abstract interface
    subroutine func(n, x, fvec, iflag)
      implicit none
      integer, intent(in) :: n
      real, intent(in) :: x(n)
      real, intent(out) :: fvec(n)
      integer, intent(inout) :: iflag
    end subroutine func
  end interface
contains
  subroutine sweep(fcn, n, x, work, iflag)
    procedure(func) :: fcn
    integer, intent(in) :: n
    real, intent(inout) :: x(n)
    real, intent(inout) :: work(n)
    integer, intent(inout) :: iflag
    call fcn(n, x, work, iflag)
  end subroutine sweep

  subroutine drive(fcn, n, x, work, iflag)
    procedure(func) :: fcn
    integer, intent(in) :: n
    real, intent(inout) :: x(n)
    real, intent(inout) :: work(n)
    integer, intent(inout) :: iflag
    call sweep(fcn, n, x, work, iflag)
  end subroutine drive
end module callback_mod
"""


def test_a_dummy_procedure_carries_the_interface_it_was_declared_with(tmp_path: Path) -> None:
    """``procedure(func) :: fcn`` is declared by no type declaration, so
    before this the argument had no type, no intent and no hint that it was
    callable at all -- and a call through it could only be refused."""
    src = _write(tmp_path, "callback.f90", CALLBACK)
    record = interface.extract(src)
    sweep = next(s for s in record["subprograms"] if s["name"] == "sweep")
    fcn = sweep["args"][0]
    assert fcn["procedure"] is True
    assert fcn["interface"] == "func"
    assert [a["name"] for a in sweep["args"][1:]] == ["n", "x", "work", "iflag"]
    assert not any(a.get("procedure") for a in sweep["args"][1:])


def test_an_abstract_interface_is_extracted_like_a_subprogram(tmp_path: Path) -> None:
    """The interface body is what says ``fvec`` is written, so it is read
    with the same extractor a real subprogram is."""
    src = _write(tmp_path, "callback.f90", CALLBACK)
    record = interface.extract(src)
    func = record["interfaces"]["func"]
    assert func["kind"] == "subroutine"
    assert [(a["name"], a["intent"]) for a in func["args"]] == [
        ("n", "IN"),
        ("x", "IN"),
        ("fvec", "OUT"),
        ("iflag", "INOUT"),
    ]
    assert "func" not in {s["name"] for s in record["subprograms"]}, "an interface is not a body"


def test_a_call_through_a_dummy_procedure_splits_by_the_interface(tmp_path: Path) -> None:
    """Without the interface the call reads the unresolved-external way --
    every actual read, none written -- which loses ``work``."""
    from recast.fortran import rwset

    src = _write(tmp_path, "callback.f90", CALLBACK)
    record = interface.extract(src)
    node = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "sweep"
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "sweep"))}
    assert blocks["B001"] == {
        "id": "B001",
        "reads": ["fcn", "iflag", "n", "x"],
        "writes": ["iflag", "work"],
    }, "which code runs is decided by fcn, so calling through it reads it"


def test_a_dummy_procedure_passed_on_is_a_read_not_a_call(tmp_path: Path) -> None:
    src = _write(tmp_path, "callback.f90", CALLBACK)
    record = interface.extract(src)
    from recast.fortran import rwset

    node = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "drive"
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "drive"))}
    assert "fcn" in blocks["B001"]["reads"]
    assert blocks["B001"]["writes"] == ["iflag", "work", "x"]


def test_a_character_parameter_is_a_resolvable_use_constant(tmp_path: Path) -> None:
    """``namep = 'pft'`` names a level to an abort message; a tree that
    use-imports it was refused with ``unsupported initializer node
    Char_Literal_Constant``. A character parameter is a value: built as a
    ``str`` node carrying the unquoted value, rendered by ``repr`` for
    Python, and never put through the integer-division fold."""
    from recast.fortran.expr import Expr, render
    from recast.fortran.use import resolve
    from recast.transform.numpy.constants import _python

    (tmp_path / "varcon.f90").write_text(
        "module varcon\n"
        "  implicit none\n"
        "  character(len=16), parameter :: namep = 'pft'\n"
        "  character(len=8), parameter :: path = 'a/b''c'\n"
        "  integer, parameter :: half = 3 / 2\n"
        "end module varcon\n"
    )
    records = {
        r["name"]: r["expr"] for r in resolve(["namep", "path", "half"], [tmp_path / "varcon.f90"])
    }
    assert records["namep"] == Expr("str", "pft")
    assert records["path"] == Expr("str", "a/b'c")
    assert render(records["namep"], real=str, integer=str, name=str) == "'pft'"
    assert _python(records["path"]) == repr("a/b'c")
    assert _python(records["half"]) == "_f_int_div(3, 2)"


def test_a_transformational_intrinsic_is_not_a_read(tmp_path: Path) -> None:
    """``x(:) = reshape(y, (/n/))`` reads ``y`` and ``n``; ``reshape`` was
    counted as a read of a variable named reshape (ELM's readParams), and
    the target side, which spells it ``np.reshape``, never agreed."""
    from recast.fortran import rwset

    src = _write(
        tmp_path,
        "rs.f90",
        "module rs_mod\n  implicit none\ncontains\n"
        "  subroutine flat(x, y, n)\n    real, intent(out) :: x(:)\n"
        "    real, intent(in) :: y(:,:)\n    integer, intent(in) :: n\n"
        "    x(:) = reshape(y, (/n/))\n    x(1) = x(1) + sum(spread(x(2), 1, n))\n"
        "  end subroutine flat\nend module rs_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    node = next(s for s in walk(parse(src), f03.Subroutine_Subprogram))
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "flat"))}
    reads = {name for b in blocks.values() for name in b["reads"]}
    assert "reshape" not in reads and "spread" not in reads and "sum" not in reads
    assert {"y", "n", "x"} <= reads


ATTRIBUTE_PUBLIC = """\
module flags_mod
  implicit none
  private
  save
  logical, public :: carbon_only
  integer, private :: hidden = 0
  real(8), public, dimension(3) :: table
  type, public :: knob_type
    integer :: a
  end type knob_type
  public :: set_flags
contains
  subroutine set_flags( on )
    logical, intent(in) :: on
    carbon_only = on
  end subroutine set_flags
end module flags_mod
"""


def test_an_access_attribute_on_a_declaration_counts(tmp_path: Path) -> None:
    """ELM's elm_varctl: a bare ``private`` up top and every namelist flag
    exported on its own declaration (``logical, public :: carbon_only``).
    Only ``public ::`` lines were read, so the flags counted private, the
    plan left them to the module, and the kernel read None for a flag the
    run had set."""
    record = interface.extract(_write(tmp_path, "flags.f90", ATTRIBUTE_PUBLIC))
    assert "carbon_only" in record["public"] and "table" in record["public"]
    assert "knob_type" in record["public"] and "set_flags" in record["public"]
    assert "hidden" not in record["public"]


SELECTS_ON_A_DUMMY = """\
module modes_mod
  implicit none
contains
  subroutine step( mode, k, x )
    integer, intent(in) :: mode, k
    real(8), intent(inout) :: x
    select case ( mode )
    case ( 2 )
      x = x * 2.0d0
    case ( 1 )
      x = x + 1.0d0
    case default
      error stop 'invalid mode in step'
    end select
    select case ( k )
    case ( 1:3, 7 )
      x = -x
    case default
      error stop 'invalid k'
    end select
  end subroutine step
end module modes_mod
"""


def test_a_select_case_with_a_stopping_default_is_the_dummys_domain(tmp_path: Path) -> None:
    """MINPACK's chkder takes ``mode`` 1 or 2 and error-stops on anything
    else; drawn from the default integer range, six draws in eight were
    declined. The source says the domain, so the record carries it -- for a
    contiguous span only; ``k``'s holes are left to the operator."""
    record = interface.extract(_write(tmp_path, "modes.f90", SELECTS_ON_A_DUMMY))
    (step,) = record["subprograms"]
    by_name = {a["name"]: a for a in step["args"]}
    assert by_name["mode"]["domain"] == [1, 2]
    assert "domain" not in by_name["k"]
    assert "domain" not in by_name["x"]


def test_an_io_statement_reports_where_it_puts_what_it_read(tmp_path: Path) -> None:
    """A READ writes its item list, INQUIRE writes its output specifiers, and
    OPEN's NEWUNIT= writes the unit it allocated. The conservative fallback
    called all three reads and no writes, which is the one direction this
    analysis is not allowed to be wrong in -- and it disagreed with a
    translation that makes the writes.

    An array item is a read of itself as well: its extent is what decides how
    many values the statement consumes, and the translation spells that.
    """
    from recast.fortran import rwset

    src = _write(
        tmp_path,
        "io.f90",
        "module io_mod\ncontains\n"
        "  subroutine go(fname, row, n, ok)\n"
        "    character(len=*), intent(in) :: fname\n"
        "    real, intent(out) :: row(:)\n"
        "    integer, intent(out) :: n\n"
        "    logical, intent(out) :: ok\n"
        "    integer :: u, ios\n"
        "    open(newunit=u, file=fname, status='old')\n"
        "    inquire(unit=u, opened=ok)\n"
        "    read(u, *, iostat=ios) n\n"
        "    read(u, *) row\n"
        "    rewind(u)\n"
        "    close(u)\n"
        "  end subroutine go\n"
        "end module io_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    node = walk(parse(src), f03.Subroutine_Subprogram)[0]
    blocks = rwset.block_rwsets(node, rwset.scope_for(record, "go"))
    assert blocks[0] == {"id": "B001", "reads": ["fname"], "writes": ["u"]}
    assert blocks[1] == {"id": "B002", "reads": ["u"], "writes": ["ok"]}
    assert blocks[2] == {"id": "B003", "reads": ["u"], "writes": ["ios", "n"]}
    assert blocks[3] == {"id": "B004", "reads": ["row", "u"], "writes": ["row"]}
    assert blocks[4] == {"id": "B005", "reads": ["u"], "writes": []}
    assert blocks[5] == {"id": "B006", "reads": ["u"], "writes": []}


def test_a_branch_specifier_is_control_flow_and_not_a_write(tmp_path: Path) -> None:
    """``err=100`` names a statement label. Treating an output specifier as a
    variable without asking what it is crashed the analysis on the first I/O
    statement that took a branch."""
    from recast.fortran import rwset

    src = _write(
        tmp_path,
        "branch.f90",
        "module b_mod\ncontains\n"
        "  subroutine go(u, x)\n"
        "    integer, intent(in) :: u\n"
        "    real, intent(out) :: x\n"
        "    read(u, *, err=100) x\n"
        "100 continue\n"
        "  end subroutine go\n"
        "end module b_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    node = walk(parse(src), f03.Subroutine_Subprogram)[0]
    blocks = rwset.block_rwsets(node, rwset.scope_for(record, "go"))
    assert blocks[0] == {"id": "B001", "reads": ["u"], "writes": ["x"]}


def test_an_internal_write_reads_its_format_and_not_the_function_it_calls(
    tmp_path: Path,
) -> None:
    """``write(s, "(f0." // str_int(n) // ")") r`` reads ``n`` and ``r``.

    ``str_int`` is a call, which is control flow -- the same distinction
    ``expr_reads`` draws everywhere else -- and the emitted line makes the
    call without reading a variable of that name. Taking every remaining name
    in the control list instead reported the callee as a read the translation
    does not make, and failed the block on a format nobody could spell
    differently.
    """
    from recast.fortran import rwset

    src = _write(
        tmp_path,
        "fmt.f90",
        "module fmt_mod\ncontains\n"
        "  pure function str_int(i) result(t)\n"
        "    integer, intent(in) :: i\n"
        "    character(len=8) :: t\n"
        "    write(t, '(i0)') i\n"
        "  end function str_int\n"
        "  pure function show(r, n, fmt) result(s)\n"
        "    real, intent(in) :: r\n"
        "    integer, intent(in) :: n\n"
        "    character(len=*), intent(in) :: fmt\n"
        "    character(len=32) :: s\n"
        '    write(s, "(f0." // str_int(n) // ")") r\n'
        "    write(s, fmt) r\n"
        "  end function show\n"
        "end module fmt_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    node = walk(parse(src), f03.Function_Subprogram)[1]
    blocks = rwset.block_rwsets(node, rwset.scope_for(record, "show"))
    assert blocks[0] == {"id": "B001", "reads": ["n", "r"], "writes": ["s"]}
    assert blocks[1] == {"id": "B002", "reads": ["fmt", "r"], "writes": ["s"]}


def test_an_allocatable_dummy_says_so(tmp_path: Path) -> None:
    """An ALLOCATABLE dummy and an assumed-shape one are both spelled with
    deferred upper bounds, and only the first is sized by the callee. Whoever
    has to pass one -- the f2py wrapper -- cannot tell them apart without
    this."""
    src = _write(
        tmp_path,
        "alloc.f90",
        "module a_mod\ncontains\n"
        "  subroutine go(fresh, given)\n"
        "    real, allocatable, intent(out) :: fresh(:, :)\n"
        "    real, intent(in) :: given(:)\n"
        "    allocate(fresh(size(given), 1))\n"
        "    fresh = 0.0\n"
        "  end subroutine go\n"
        "end module a_mod\n",
    )
    record = interface.extract(src, kind_assumptions=KINDS)
    args = {a["name"]: a for a in record["subprograms"][0]["args"]}
    assert args["fresh"].get("allocatable") is True
    assert "allocatable" not in args["given"]


# --- files a subprogram opens ------------------------------------------------

FILES = """\
module files_mod
  implicit none
contains
  subroutine save_it(filename, d)
    character(len=*), intent(in) :: filename
    real(8), intent(in) :: d(:)
    integer :: u
    open(newunit=u, file=filename, status="replace")
    write(u,*) d
    write(*,*) size(d)
    close(u)
  end subroutine save_it

  subroutine load_it(filename, n)
    character(len=*), intent(in) :: filename
    integer, intent(out) :: n
    integer :: u
    open(newunit=u, file=filename, access="stream", status="old")
    read(u,*) n
    close(u)
  end subroutine load_it

  subroutine complain(msg)
    character(len=*), intent(in) :: msg
    print *, msg
  end subroutine complain
end module files_mod
"""


def test_a_character_dummy_an_open_names_is_marked_a_path(tmp_path: Path) -> None:
    """``character(len=*) :: filename`` and ``character(len=*) :: msg`` are
    declared identically; only the body tells a path from a message. What the
    OPEN asks of the file is the other half: a path the subprogram *creates*
    is a scratch name any caller may choose, and one it opens ``STATUS='OLD'``
    has to already hold something no caller wrote."""
    record = interface.extract(_write(tmp_path, "files.f90", FILES), kind_assumptions=KINDS)
    subs = {s["name"]: s for s in record["subprograms"]}
    assert subs["save_it"]["args"][0]["path"] == "created"
    assert subs["load_it"]["args"][0]["path"] == "existing"
    assert "path" not in subs["complain"]["args"][0]
    assert "path" not in subs["save_it"]["args"][1], "only a character dummy names a file"


def test_the_unit_an_open_connects_is_recorded_for_the_writes_to_it(tmp_path: Path) -> None:
    """A WRITE to a unit this body connected to a file puts records in that
    file; a WRITE anywhere else is a log. Both sides of the read/write gate
    have to draw that line in the same place, so the line is a fact the
    interface record carries rather than one each side re-derives."""
    record = interface.extract(_write(tmp_path, "files.f90", FILES), kind_assumptions=KINDS)
    subs = {s["name"]: s for s in record["subprograms"]}
    assert subs["save_it"]["file_units"] == ["u"]
    assert subs["complain"]["file_units"] == []


def test_a_write_to_a_file_unit_reads_its_item_list(tmp_path: Path) -> None:
    """The stub a log write becomes reads nothing, and the source side has to
    say so too or every such block disagrees. A write that is translated does
    read its items -- the record is built out of them."""
    from recast.fortran import rwset as rw

    record = interface.extract(_write(tmp_path, "files.f90", FILES), kind_assumptions=KINDS)
    scope = rw.scope_for(record, "save_it")
    node = _write(tmp_path, "files.f90", FILES)
    unit = parse(node)
    writes = walk(unit, f03.Write_Stmt)
    to_file = rw.rwset(writes[0], scope)
    assert to_file[0] == {"d", "u"} and to_file[1] == set()
    assert rw.rwset(writes[1], scope) == (set(), set()), "write(*,...) is a log"


GUARDED = """\
module guarded_mod
  implicit none
contains
  subroutine evaluate(xi, c, val)
    real, intent(in) :: xi(:)
    real, intent(in) :: c(0:,:)
    real, intent(out) :: val
    if (size(c,1) /= 5) call stop_error("size(c,1) /= 5")
    if (size(c,2) /= size(xi)-1) call stop_error("size(c,2) /= size(xi)-1")
    if (size(xi) < 2) call stop_error("too short")
    if (size(c,1) /= 9) call stop_error("a second word on the same extent")
    val = c(1,1) + xi(1)
  end subroutine evaluate
end module guarded_mod
"""


def test_an_entry_check_on_a_shape_is_read_as_the_shape_it_requires(tmp_path: Path) -> None:
    """``c(0:,:)`` is assumed-shape, so the interface says nothing about
    either extent, and the two lines under it say the first is five and the
    second one less than the length of ``xi``. A harness that has to *supply*
    a shape has no other source for that, and every shape it invents is one
    the subprogram stops on before computing anything.

    ``<`` bounds a range with no single answer in it and is not a guard; a
    second guard on an extent already spoken for is not one either -- the
    first is the one the body reaches."""
    record = interface.extract(_write(tmp_path, "guarded.f90", GUARDED))
    guards = record["subprograms"][0]["shape_guards"]
    assert guards == [
        {"arg": "c", "axis": 0, "extent": "5"},
        {"arg": "c", "axis": 1, "extent": "size(xi,0) - 1"},
    ]


LIBRARY_MODULE = """\
module libwrap_mod
  implicit none
  interface
    function block_size(n)
      integer :: block_size, n
    end function block_size
    subroutine solve_it(n, a)
      integer :: n
      real :: a(n)
    end subroutine solve_it
  end interface
contains
  subroutine local_one(x)
    real, intent(out) :: x
    x = 1.0
  end subroutine local_one
end module libwrap_mod
"""


def test_a_procedure_a_sibling_only_declares_is_still_a_procedure(tmp_path: Path) -> None:
    """The externals table is what tells a reader that ``nb = block_size(n)``
    is a call and not an array being subscripted. An interface module over a
    compiled library declares its procedures and defines none, so a table
    built from the definitions alone left every one of them looking like
    data. No position is known to be written: an interface block carries no
    INTENT, which is exactly what the translation can say about the call."""
    record = interface.extract(_write(tmp_path, "libwrap.f90", LIBRARY_MODULE))
    table = interface.companion_externals(record)
    # An interface block carries no INTENT, so no position is known to be
    # written: ``out_positions`` is empty (and with it the written-and-read
    # subset the lab spelled as ``inout_positions``). What matters is that the
    # declared-only names are in the table as procedures at all.
    assert table["block_size"]["kind"] == "function"
    assert table["block_size"]["out_positions"] == []
    assert table["solve_it"]["kind"] == "subroutine"
    assert table["solve_it"]["out_positions"] == []
    assert table["local_one"]["out_positions"] == [0]


GENERIC_OVER_A_DECLARED_ONLY = """\
module fft_wrap_mod
  implicit none
  interface
    subroutine dcosti(n, wsave)
      integer :: n
      real :: wsave(*)
    end subroutine dcosti
  end interface
  interface dct_t1i
    procedure :: dcosti
  end interface dct_t1i
contains
  subroutine local_one(x)
    real, intent(out) :: x
    x = 1.0
  end subroutine local_one
end module fft_wrap_mod
"""


def test_a_generic_over_a_declared_only_specific_has_an_entry(tmp_path: Path) -> None:
    """fftpack's wrapper module names bare subprograms through generics
    (``dct_t1i`` over ``dcosti``), and defines none of them: each specific is
    in the table by its interface declaration alone. The generic's entry is
    built from that declaration, where a lookup among the definitions found
    nothing and ended the whole run."""
    record = interface.extract(_write(tmp_path, "fft_wrap.f90", GENERIC_OVER_A_DECLARED_ONLY))
    table = interface.companion_externals(record)
    assert table["dcosti"]["kind"] == "subroutine"
    assert table["dct_t1i"]["kind"] == "subroutine"
    assert table["dct_t1i"]["out_positions"] == []


VALUE_GUARDED = """\
module bounded_mod
  implicit none
contains
  subroutine solve(mode, weight, order, n)
    integer, intent(in) :: mode(2)
    real, intent(in) :: weight
    integer, intent(in) :: order
    integer, intent(inout) :: n
    if (mode(1) < 1 .or. mode(1) > 2) call stop_error("mode /= 1 or 2")
    if (weight < 0 .or. weight > 1) call stop_error("a real is not a mode")
    if (order <= 0 .or. order >= 5) call stop_error("order outside 1..4")
    if (n < 4) call stop_error("one-sided, so no range")
    if (n < 1 .or. n > 3) n = 1
  end subroutine solve
end module bounded_mod
"""


def test_an_entry_check_on_a_value_is_read_as_the_range_it_requires(tmp_path: Path) -> None:
    """``mode`` is a plain ``integer`` dummy, and nothing in the interface
    says it selects between two modes -- the body's own first line does. A
    harness drawing integers from a default range takes one draw in sixteen
    for a pair of them, which is how a subprogram runs out of attempts having
    compared nothing.

    ``<=``/``>=`` move the bound by one, a real is left alone (its range is
    not a mode and the operator's table is where it belongs), and a one-sided
    check says nothing about the other end, so it is not a range. Nor is a
    check the body *answers*: ``if (n < 1 .or. n > 3) n = 1`` says the
    subprogram takes any ``n``, and reading it as a range would narrow every
    draw to the branch that does nothing."""
    record = interface.extract(_write(tmp_path, "bounded.f90", VALUE_GUARDED))
    assert record["subprograms"][0]["value_guards"] == [
        {"arg": "mode", "low": 1, "high": 2},
        {"arg": "order", "low": 1, "high": 4},
    ]


# --- what the polyroots corpus module taught the read/write analysis ----------


def _rw(tmp_path: Path, name: str, src: str, sub_name: str) -> dict[str, dict[str, Any]]:
    from recast.fortran import rwset

    path = _write(tmp_path, name, src)
    record = interface.extract(path)
    node = next(
        s
        for s in walk(parse(path), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(s, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == sub_name
    )
    return {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, sub_name))}


SHADOWED_PARAMETER = """\
module shadow_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
  real(wp), parameter :: pi = acos(-1.0_wp)
contains
  subroutine cshape(opi, n, out)
    integer, intent(in) :: n
    real(wp), intent(in) :: opi(n)
    real(wp), intent(out) :: out(n)
    real(wp), dimension(n) :: pi
    integer :: i
    do i = 1, n
      pi(i) = opi(i)
    end do
    out = pi
  end subroutine cshape
end module shadow_mod
"""


def test_a_local_array_shadowing_a_module_parameter_is_still_written(tmp_path: Path) -> None:
    """cpoly declares an array ``pi`` beside the module's constant ``pi``.
    The module's rank-0 entry used to overwrite the local's, so ``pi(i) =
    opi(i)`` matched the statement-function heuristic and the whole
    assignment -- its write and its read -- was dropped from the block."""
    loop = _rw(tmp_path, "shadow.f90", SHADOWED_PARAMETER, "cshape")["B001"]
    assert "pi" in loop["writes"]
    assert "opi" in loop["reads"]


IMPLIED_DO = """\
module fill_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
contains
  subroutine fill(deg, conv, alpha)
    integer, intent(in) :: deg
    integer, intent(out) :: conv(deg)
    real(wp), intent(inout) :: alpha(deg+1)
    integer :: i
    conv = [(0, i=1,deg)]
    alpha = [(alpha(i)*(3.8_wp*(i-1)+1),i=1,deg+1)]
  end subroutine fill
end module fill_mod
"""


def test_an_implied_do_constructor_writes_its_counter_and_reads_its_bounds(
    tmp_path: Path,
) -> None:
    """``[(0, i=1,deg)]`` becomes ``[0 for i in range(1, deg + 1)]``: ``i`` is
    bound by the constructor and ``deg`` is read. The generic descent read
    ``i`` and nothing else, and every such block disagreed."""
    blocks = _rw(tmp_path, "fill.f90", IMPLIED_DO, "fill")
    first, second = blocks["B001"], blocks["B002"]
    assert first["writes"] == ["conv", "i"] and first["reads"] == ["deg"]
    assert "i" in second["writes"] and "deg" in second["reads"]
    assert "i" in second["reads"], "the value expression reads the counter"


HOST_VARS = """\
module host_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
contains
  subroutine rot(x, y, z)
    real(wp), intent(in) :: x
    real(wp), intent(out) :: y, z
    real(wp) :: a, b
    a = x
    b = 2.0_wp * x
    call helper(y)
    z = func(y)
  contains
    subroutine helper(r)
      real(wp), intent(out) :: r
      r = a + b
    end subroutine helper
    function func(q) result(res)
      real(wp), intent(in) :: q
      real(wp) :: res
      res = q * a
    end function func
  end subroutine rot
end module host_mod
"""


def test_a_call_to_an_internal_procedure_reads_the_host_variables_it_uses(
    tmp_path: Path,
) -> None:
    """The translation passes ``helper``'s host variables as trailing actuals
    (``host_vars``), so on that side the call reads ``a`` and ``b``; without
    the same reads here every block of rpoly that called one of its helpers
    disagreed. A function reference counts them the same way."""
    blocks = _rw(tmp_path, "host.f90", HOST_VARS, "rot")
    call = blocks["B003"]
    assert call["writes"] == ["y"] and call["reads"] == ["a", "b"]
    reference = blocks["B004"]
    assert reference["writes"] == ["z"] and reference["reads"] == ["a", "y"]


DECLARED_IN_A_SUBPROGRAM = """\
module eig_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
contains
  subroutine eig(n, a, wr, wi, info)
    integer, intent(in) :: n
    real(wp), intent(in) :: a(n, n)
    real(wp), intent(out) :: wr(n), wi(n)
    integer, intent(out) :: info
    real(wp), dimension(1) :: vl, vr
    real(wp) :: work(3*n)
    interface
      subroutine xgeev(jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, work, lwork, info)
        implicit none
        character :: jobvl, jobvr
        integer :: info, lda, ldvl, ldvr, lwork, n
        double precision :: a(lda, *), vl(ldvl, *), vr(ldvr, *), wi(*), work(*), wr(*)
      end subroutine xgeev
    end interface
    call xgeev('N', 'N', n, a, n, wr, wi, vl, 1, vr, 1, work, 3*n, info)
  end subroutine eig
end module eig_mod
"""


def test_an_interface_declared_inside_a_subprogram_is_extracted(tmp_path: Path) -> None:
    """polyroots declares LAPACK's ``dgeev`` in the subroutine that calls it.
    Collected only from the module's specification part, the declaration was
    invisible: the call was refused as an unknown external, and the reference
    build had nothing to stub the undefined symbol with."""
    record = interface.extract(_write(tmp_path, "eig.f90", DECLARED_IN_A_SUBPROGRAM))
    declared = record["interfaces"]["xgeev"]
    assert declared["kind"] == "subroutine"
    assert [a["name"] for a in declared["args"]][:3] == ["jobvl", "jobvr", "n"]
    assert declared["args"][7]["dims"][-1].get("assumed_size"), "vl(ldvl, *)"
    assert "xgeev" not in {s["name"] for s in record["subprograms"]}, "declared, not defined"
    eig = next(s for s in record["subprograms"] if s["name"] == "eig")
    assert "xgeev" in eig["external_calls"], "still an external for the reference build"


# --- constant state -----------------------------------------------------------

METHODS = """\
module methods_mod
  implicit none
  private
  public :: init_methods, set_level, apply, method_default, alt_method
  integer, parameter :: method_default = 0
  integer, parameter :: alt_method = 1
  integer :: method
  integer :: level = 0
  integer :: guarded
  integer :: twice
  logical :: verbose = .false.
  integer, public :: shared = 0
contains
  subroutine init_methods()
    method = method_default
    verbose = .true.
    if (level > 0) guarded = alt_method
    twice = alt_method
    shared = alt_method
  end subroutine init_methods
  subroutine set_level(n)
    integer, intent(in) :: n
    level = n
    twice = n
  end subroutine set_level
  subroutine apply(x)
    real(8), intent(inout) :: x
    if (method == alt_method .and. verbose) x = 2.0d0 * x
    if (guarded > 0 .or. twice > 0 .or. level > 0 .or. shared > 0) x = x + 1.0d0
  end subroutine apply
end module methods_mod
"""


def test_private_state_one_setter_fixes_to_a_constant_is_constant_state(tmp_path: Path) -> None:
    """``method`` and ``verbose`` are private, written by ``init_methods``
    alone, each as one top-level ``state = constant`` -- a module parameter,
    a literal. The run cannot have left them anywhere else, so they are the
    module's ``constant_state`` and their reads leave ``module_state_read``
    for ``constant_state_read``. What does not qualify, each for its own
    reason: ``guarded`` (written under an IF), ``twice`` (two writers),
    ``level`` (the setter takes the value as an argument), ``shared``
    (public: an adapter can set it, so a recording carries it)."""
    record = interface.extract(_write(tmp_path, "methods.f90", METHODS), kind_assumptions=KINDS)
    assert record["constant_state"] == {
        "method": {"setter": "init_methods", "value": "method_default"},
        "verbose": {"setter": "init_methods", "value": ".true."},
    }
    subs = {s["name"]: s for s in record["subprograms"]}
    assert subs["init_methods"]["module_state_constant_writes"] == {
        "method": "method_default",
        "shared": "alt_method",
        "twice": "alt_method",
        "verbose": ".true.",
    }
    assert subs["set_level"]["module_state_constant_writes"] == {}
    # The setter still *writes* them: the translation's ``global`` list needs that.
    assert "method" in subs["init_methods"]["module_state_written"]
    assert subs["apply"]["constant_state_read"] == ["method", "verbose"]
    assert subs["apply"]["module_state_read"] == ["guarded", "level", "shared", "twice"]


RUN_SETTABLE = """\
module switches_mod
  implicit none
  private
  public :: init_switches, read_switches, apply
  integer, parameter :: method_default = 0
  integer, parameter :: scale_default = 1
  integer :: method
  integer :: scale
  integer :: guarded
  namelist /switches/ scale
contains
  subroutine init_switches()
    if (guarded < 0) return
    method = method_default
    scale = scale_default
  end subroutine init_switches
  subroutine read_switches(unit)
    integer, intent(in) :: unit
    read(unit, nml=switches)
    read(unit, *) guarded
  end subroutine read_switches
  subroutine apply(x)
    real(8), intent(inout) :: x
    if (method > 0 .or. scale > 0 .or. guarded > 0) x = 2.0d0 * x
  end subroutine apply
end module switches_mod
"""


def test_state_a_run_can_set_or_a_setter_can_skip_is_not_constant(tmp_path: Path) -> None:
    """Three shapes the single-writer test did not see, each of which would
    have frozen the variable at the setter's constant while the run held
    something else. ``scale`` is in a NAMELIST group a READ names, and
    ``guarded`` is a READ's item: a run sets either to whatever its input
    file says, and neither READ is a writer in ``module_state_written``.
    ``method``'s assignment is top-level and its only one, but a RETURN
    ahead of it can leave the setter before it runs, and then the run holds
    the declaration's default. #32 row 8 refuses the guess for all three."""
    record = interface.extract(
        _write(tmp_path, "switches.f90", RUN_SETTABLE), kind_assumptions=KINDS
    )
    assert record["constant_state"] == {}
    subs = {s["name"]: s for s in record["subprograms"]}
    # Still the raw material: the write is one top-level constant assignment.
    assert subs["init_switches"]["module_state_constant_writes"] == {
        "method": "method_default",
        "scale": "scale_default",
    }
    assert subs["apply"]["constant_state_read"] == []
    assert subs["apply"]["module_state_read"] == ["guarded", "method", "scale"]


def test_a_setter_that_also_writes_under_an_if_still_fixes_its_constants(tmp_path: Path) -> None:
    """The transfer test is for what can *skip* the assignment. An IF whose
    action writes another variable (``if (level > 0) guarded = alt_method``
    in ``init_methods``) cannot, so ``method`` and ``verbose`` stay
    constant state -- the shape the earlier test pins, kept here beside the
    refusals so the boundary is in one place."""
    record = interface.extract(_write(tmp_path, "methods.f90", METHODS), kind_assumptions=KINDS)
    assert sorted(record["constant_state"]) == ["method", "verbose"]


RUNTIME_BOUNDS = """\
module gridm
  implicit none
  integer :: m, buff_size
  real, allocatable :: x_cb(:), x_cc(:), rho_sf(:, :), scratch(:)
contains
  subroutine init(mm, b)
    integer, intent(in) :: mm, b
    m = mm
    buff_size = b
    allocate(x_cb(-1 - buff_size:m + buff_size))
    allocate(x_cc(-buff_size:m + buff_size))
  end subroutine init

  subroutine regrid()
    if (allocated(x_cc)) deallocate(x_cc)
    allocate(x_cc(-buff_size:m + buff_size))
  end subroutine regrid

  subroutine two_sites(flag)
    logical, intent(in) :: flag
    if (flag) then
      allocate(rho_sf(-buff_size:m + buff_size, -buff_size:m + buff_size))
    else
      allocate(rho_sf(-buff_size:m + buff_size, 0:0))
    end if
  end subroutine two_sites

  subroutine private_bound(lo)
    integer, intent(in) :: lo
    allocate(scratch(lo - buff_size:m))
  end subroutine private_bound
end module gridm
"""


def test_an_allocate_lower_bound_may_be_an_expression_over_module_state(tmp_path: Path) -> None:
    """MFC allocates its grid as ``x_cb(-1 - buff_size:m + buff_size)`` with
    ``buff_size`` and ``m`` module state: every reader can spell that shift,
    so the record keeps it. Two sites whose lower bounds disagree
    (``rho_sf``), or a bound reading a dummy of the allocating routine
    (``scratch``), stay conflicting -- and the record says which sites."""
    from recast.fortran import interface
    from recast.fortran.interface import CONFLICTING_BOUNDS

    record = interface.extract(_write(tmp_path, "gridm.f90", RUNTIME_BOUNDS))
    bounds = record["module_allocate_bounds"]
    assert [d["lb"].replace(" ", "") for d in bounds["x_cb"]] == ["-1-buff_size"]
    assert [d["lb"].replace(" ", "") for d in bounds["x_cc"]] == ["-buff_size"], (
        "the same expression at two sites is one answer"
    )
    assert bounds["rho_sf"] == CONFLICTING_BOUNDS
    assert bounds["scratch"] == CONFLICTING_BOUNDS
    conflicts = record["module_allocate_conflicts"]
    assert "line 22" in conflicts["rho_sf"] and "line 24" in conflicts["rho_sf"], conflicts
    assert "only the allocating subprogram" in conflicts["scratch"], conflicts
    assert "x_cb" not in conflicts and "x_cc" not in conflicts


def test_a_subscript_of_a_module_allocatable_reads_its_allocate_lower_bound_names(
    tmp_path: Path,
) -> None:
    """``x_cc(i)`` with ``allocate(x_cc(-buff_size:m + buff_size))`` in the
    init routine: the translation spells ``x_cc[(i) - (- buff_size)]`` and
    reads ``buff_size``; the declaration's ``(:)`` says nothing, so the
    source side has to read the module-wide ALLOCATE record the same way,
    or every such block disagrees at the gate (MFC, nine units)."""
    from recast.fortran import interface, rwset

    src = _write(tmp_path, "gridm.f90", RUNTIME_BOUNDS)
    record = interface.extract(src)
    source = RUNTIME_BOUNDS.replace(
        "  subroutine regrid()\n",
        "  subroutine probe(i, v)\n    integer, intent(in) :: i\n    real, intent(out) :: v\n"
        "    v = x_cc(i) + rho_sf(1, 1)\n  end subroutine probe\n\n  subroutine regrid()\n",
    )
    src = _write(tmp_path, "gridm.f90", source)
    record = interface.extract(src)
    node = next(
        s
        for s in walk(parse(src), f03.Subroutine_Subprogram)
        if str(walk(s, f03.Subroutine_Stmt)[0].children[1]).lower() == "probe"
    )
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, rwset.scope_for(record, "probe"))}
    assert blocks["B001"]["reads"] == ["buff_size", "i", "rho_sf", "x_cc"], blocks


def test_a_companion_s_allocatable_reads_its_allocate_lower_bound_names_too(
    tmp_path: Path,
) -> None:
    """``y_cc(k)`` in m_riemann_state over m_global_parameters' ``allocate
    (y_cc(-buff_size:n + buff_size))``: the rank table lists only this
    module's names, so a companion's array fell past the array branch and
    never asked for its bound reads (seven MFC units at the gate)."""
    from recast.fortran import interface, rwset

    grid = interface.extract(_write(tmp_path, "gridm.f90", RUNTIME_BOUNDS))
    reader = """\
module readm
  use gridm, only: x_cc
  implicit none
contains
  subroutine probe(i, v)
    integer, intent(in) :: i
    real, intent(out) :: v
    v = x_cc(i)
  end subroutine probe
end module readm
"""
    src = _write(tmp_path, "readm.f90", reader)
    record = interface.extract(src)
    node = walk(parse(src), f03.Subroutine_Subprogram)[0]
    scope = rwset.scope_for(record, "probe", companions=(grid,))
    blocks = {b["id"]: b for b in rwset.block_rwsets(node, scope)}
    assert blocks["B001"]["reads"] == ["buff_size", "i", "x_cc"], blocks
