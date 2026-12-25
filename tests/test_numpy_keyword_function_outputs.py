"""A function reference with keyword actuals hands its OUT dummies back too.

CVMix's ``cvmix_coeffs_kpp_low`` references
``cvmix_kpp_compute_nu_at_OBL_depth_LMD94`` twelve times as ``Mdiff_OBL =
cvmix_kpp_compute_nu_at_OBL_depth_LMD94(col_centers, col_widths, Mdiff_vals,
OBL_depth, dnu_dz=dMdiff_OBL)``; ``dnu_dz`` is an optional intent(out), so
the function returns ``(result, dnu_dz)``. fparser cannot tell
``f(a, k=b)`` from a structure constructor and parses it as one (a
``Structure_Constructor`` whose keyword actual is a ``Component_Spec``); the
statement layer unpacked only a ``Part_Ref``/``Function_Reference``, so the
reference reached the expression layer and the whole block was replaced by
``function ... has OUT/INOUT dummy argument(s) dnu_dz, which only a
whole-statement reference x = f(...) can carry back`` (exit 97 in situ).

A reference is what its name resolves to, not what the parser guessed: a
procedure (directly, through a generic, through a sibling) with output
dummies is unpacked whatever the spelling of its actuals -- a keyword
actual for the output, for an input, an absent optional output (the result
alone), a character actual, as an operand or as an IF's test, and through a
binding.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran.frontend import FortranFrontend  # noqa: E402
from recast.transform.numpy.translate import NumpyTranslation  # noqa: E402

SOURCE = """\
module kpp_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  interface nu_at
    module procedure nu_at_obl
  end interface nu_at
  type :: col_t
    real(r8) :: scale = 2.0_r8
  contains
    procedure :: nu => col_nu
  end type col_t
contains
  function nu_at_obl(depths_cntr, layer_widths, diffs_iface, obl_depth, diff_2above, dnu_dz)
    real(r8), dimension(2), intent(in) :: depths_cntr, diffs_iface, layer_widths
    real(r8), intent(in) :: obl_depth
    real(r8), optional, intent(in) :: diff_2above
    real(r8), optional, intent(out) :: dnu_dz
    real(r8) :: nu_at_obl
    real(r8) :: above, below, slope, wgt, iface_depth
    if (present(diff_2above)) then
      above = (diff_2above - diffs_iface(1))/layer_widths(1)
    else
      above = -diffs_iface(1)/layer_widths(1)
    end if
    below = (diffs_iface(1) - diffs_iface(2))/layer_widths(2)
    if (above < 0.0_r8) above = 0.0_r8
    if (below < 0.0_r8) below = 0.0_r8
    iface_depth = depths_cntr(1) - 0.5_r8*layer_widths(1)
    wgt = (-iface_depth - obl_depth)/layer_widths(1)
    slope = wgt*above + (1.0_r8 - wgt)*below
    if (present(dnu_dz)) then
      dnu_dz = slope
    end if
    nu_at_obl = diffs_iface(1) - slope*iface_depth + slope*(-obl_depth)
  end function nu_at_obl

  function col_nu(this, x, dnu, tag)
    class(col_t), intent(in) :: this
    real(r8), intent(in) :: x
    real(r8), optional, intent(out) :: dnu
    character(len=*), optional, intent(in) :: tag
    real(r8) :: col_nu
    col_nu = this%scale*x
    if (present(dnu)) dnu = this%scale
    if (present(tag)) col_nu = col_nu + real(len_trim(tag), r8)
  end function col_nu

  function labelled(tag, x, d)
    character(len=*), intent(in) :: tag
    real(r8), intent(in) :: x
    real(r8), optional, intent(out) :: d
    real(r8) :: labelled
    labelled = x + real(len_trim(tag), r8)
    if (present(d)) d = -x
  end function labelled

  subroutine coeffs_low(c, w, v, h, col, nu, dnu)
    real(r8), intent(in) :: c(2), w(2), v(2), h
    type(col_t), intent(in) :: col
    real(r8), intent(out) :: nu(10), dnu(10)
    dnu = -1.0_r8
    nu(1) = 0.0_r8
    nu(1) = nu_at_obl(c, w, v, h, dnu_dz=dnu(1))
    nu(2) = nu_at_obl(c, w, v, h, v(1)*0.5_r8, dnu_dz=dnu(2))
    nu(3) = nu_at_obl(c, w, v, h, diff_2above=v(1)*0.25_r8)
    nu(4) = nu_at_obl(dnu_dz=dnu(4), obl_depth=h, depths_cntr=c, layer_widths=w, diffs_iface=v)
    nu(5) = nu_at(c, w, v, h, dnu_dz=dnu(5))
    nu(6) = 2.0_r8*nu_at_obl(c, w, v, h, dnu_dz=dnu(6)) + 1.0_r8
    if (nu_at_obl(c, w, v, h, diff_2above=v(2), dnu_dz=dnu(7)) > 0.0_r8) nu(7) = 1.0_r8
    nu(8) = col%nu(h, dnu=dnu(8))
    nu(9) = col%nu(h, tag='ab', dnu=dnu(9))
    nu(10) = labelled('abc', h, dnu(10))
  end subroutine coeffs_low
end module kpp_mod
"""

DRIVER = """\
program drive
  use kpp_mod
  implicit none
  real(r8) :: c(2), w(2), v(2), h, nu(10), dnu(10)
  type(col_t) :: col
  integer :: i
  c = (/ -2.5_r8, -7.5_r8 /)
  w = (/ 5.0_r8, 5.0_r8 /)
  v = (/ 3.0e-3_r8, 1.0e-3_r8 /)
  h = 3.25_r8
  call coeffs_low(c, w, v, h, col, nu, dnu)
  do i = 1, 10
    print '(i0,1x,z16.16,1x,z16.16)', i, nu(i), dnu(i)
  end do
end program drive
"""


def translated(tmp_path: Path) -> tuple[Any, Any]:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "kpp_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:kpp_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        sys.modules.pop("kpp_mod_numpy", None)
        return importlib.import_module("kpp_mod_numpy"), candidate
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("kpp_mod_numpy", None)


def _hex(x: float) -> str:
    return np.float64(x).tobytes()[::-1].hex().upper()


def test_every_spelling_translates(tmp_path: Path) -> None:
    _, candidate = translated(tmp_path)
    deferred = [str(site) for site in candidate.deferred]
    assert not deferred, deferred
    emitted = b"".join(candidate.files.values()).decode()
    assert "only a whole-statement reference" not in emitted, emitted


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_references_are_the_fortran_ones(tmp_path: Path) -> None:
    build = tmp_path / "gf"
    build.mkdir()
    (build / "kpp_mod.f90").write_text(SOURCE)
    (build / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O0", "-ffp-contract=off", "-o", "drive", "kpp_mod.f90", "drive.f90"],
        check=True,
        cwd=build,
        capture_output=True,
    )
    lines = subprocess.run(
        [str(build / "drive")], check=True, cwd=build, capture_output=True, text=True
    ).stdout.splitlines()
    module, _ = translated(tmp_path)
    c = np.array([-2.5, -7.5])
    w = np.array([5.0, 5.0])
    v = np.array([3.0e-3, 1.0e-3])
    col = types.SimpleNamespace(scale=2.0)
    nu, dnu = module.coeffs_low(c, w, v, 3.25, col)
    got = [f"{i + 1} {_hex(nu[i])} {_hex(dnu[i])}" for i in range(10)]
    assert got == [line.strip() for line in lines]
