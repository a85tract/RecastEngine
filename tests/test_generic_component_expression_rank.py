"""A generic call resolves on the rank of a component inside an expression.

CVMix's ``cvmix_init_bkgnd_bryanlewis_wrap`` calls ``cvmix_init_bkgnd(
CVmix_params_in%max_nlev, -CVMix_vars%zw_iface, bl1, ..., old_vals,
CVmix_bkgnd_params_user)``. Dispatch read a bare component's rank from its
type, but ``-CVMix_vars%zw_iface`` went through ``rank``, which assumes a
component scalar: the rank-1 ``zw`` of ``cvmix_init_bkgnd_bryanlewis_low``
matched nothing and the translation raised "generic 'cvmix_init_bkgnd': no
match" (in situ, Bryan-Lewis exit 97 once the call crossed). Where a scalar
specific of the same arity exists, the same misreading picks it silently.
The declared rank now reaches through a sign, parentheses and an
operator's operands.
"""

from __future__ import annotations

from pathlib import Path

from recast.fortran import interface, semantics
from recast.fortran._parse import f03

SOURCE = """\
module bkgnd
  implicit none
  type :: col_t
    integer :: n = 0
    real(8), dimension(:), pointer :: zw => null()
    real(8) :: z = 0
  end type col_t
  interface init_bkgnd
    module procedure init_vec
    module procedure init_sca
  end interface init_bkgnd
contains
  subroutine init_vec(n, zw, a)
    integer, intent(in) :: n
    real(8), dimension(n + 1), intent(in) :: zw
    real(8), intent(in) :: a
  end subroutine init_vec
  subroutine init_sca(n, z, a)
    integer, intent(in) :: n
    real(8), intent(in) :: z
    real(8), intent(in) :: a
  end subroutine init_sca
  subroutine drive(v, a)
    type(col_t), intent(in) :: v
    real(8), intent(in) :: a
    call init_bkgnd(v%n, -v%zw, a)
  end subroutine drive
end module bkgnd
"""


def _dispatch(sem: semantics.Semantics, actuals: str) -> str:
    return sem.dispatch("init_bkgnd", list(f03.Actual_Arg_Spec_List(actuals).children))


def test_a_negated_component_takes_its_declared_rank(tmp_path: Path) -> None:
    src = tmp_path / "bkgnd.f90"
    src.write_text(SOURCE)
    sem = semantics.for_subprogram(interface.extract(src), "drive")
    assert _dispatch(sem, "v%n, v%zw, a") == "init_vec"
    assert _dispatch(sem, "v%n, -v%zw, a") == "init_vec"
    assert _dispatch(sem, "v%n, (v%zw), a") == "init_vec"
    assert _dispatch(sem, "v%n, 2.0d0 * v%zw - a, a") == "init_vec"
    assert _dispatch(sem, "v%n, -v%z, a") == "init_sca"
    assert _dispatch(sem, "v%n, -v%zw(1), a") == "init_sca"


PUT = """\
module put
  implicit none
  integer, parameter :: r8 = selected_real_kind(15)
  interface put_bkgnd
    module procedure put_int
    module procedure put_real
  end interface put_bkgnd
contains
  subroutine put_int(name, val)
    character(len=*), intent(in) :: name
    integer, intent(in) :: val
    call put_bkgnd(name, real(val, r8))
  end subroutine put_int
  subroutine put_real(name, val)
    character(len=*), intent(in) :: name
    real(r8), intent(in) :: val
  end subroutine put_real
end module put
"""


def test_a_real_conversion_picks_the_real_specific(tmp_path: Path) -> None:
    """``cvmix_put_bkgnd_int`` hands its value on as ``real(val, cvmix_r8)``:
    a REAL whatever the kind, which dispatch called "ambiguous between
    cvmix_put_bkgnd_int and cvmix_put_bkgnd_real" (Bryan-Lewis, in situ)."""
    src = tmp_path / "put.f90"
    src.write_text(PUT)
    sem = semantics.for_subprogram(interface.extract(src), "put_int")
    actuals = list(f03.Actual_Arg_Spec_List("name, real(val, r8)").children)
    assert sem.dispatch("put_bkgnd", actuals) == "put_real"
    actuals = list(f03.Actual_Arg_Spec_List("name, val").children)
    assert sem.dispatch("put_bkgnd", actuals) == "put_int"
