"""A local array declared with an initializer is that array, not zeros.

NJOY's reconr ``gnrl`` integrates with a quadrature table declared in the
routine, ``real(kr),dimension(10,4)::qw=reshape((/.../),(/10,4/))``, and
unresr ``ajku`` with ``real(kr),dimension(8)::xg=(/.../)``. The emitter
kept a declared initializer only when it was spelled ``[ ... ]``; the
``(/ ... /)`` spelling and a ``reshape`` around one fell through to the
UB-guard ``np.zeros``, so gnrl summed zeros and returned 0.0 on every one of
the 50 recorded calls whose dump carried all it reads (the Fortran answered
17.3066978312068862). mathm's erfc (SLATEC's ``erfcs=(/.../)``) is the same
rule. The initializer is the array's value on entry, at the declared dtype,
with each literal at the precision the compiler read it in; a scalar
initializer fills the array. SLATEC writes its Chebyshev tables with an
explicit sign on every coefficient (``+.10035582187599795575754676712933e-1_kr``),
and a unary plus on a literal is the literal.
"""

from __future__ import annotations

import importlib
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran.frontend import FortranFrontend  # noqa: E402
from recast.transform.numpy.translate import NumpyTranslation  # noqa: E402

SOURCE = """\
module quad_mod
  implicit none
  integer, parameter :: kr = selected_real_kind(12)
contains
  subroutine gauss(x, j, s)
    real(kr), intent(in) :: x
    integer, intent(in) :: j
    real(kr), intent(out) :: s
    integer :: i
    real(kr), dimension(3,2) :: qw = reshape((/ 1.1120413e-1_kr, 2.3546798e-1_kr, &
      2.8440987e-1_kr, 3.3773418e-2_kr, 7.9932171e-2_kr, 1.2835937e-1_kr /), (/3,2/))
    real(kr), dimension(4) :: xg = (/ .095012510e0_kr, .28160355e0_kr, &
      .45801678e0_kr, .61787624e0_kr /)
    real(kr) :: single(2) = (/ 0.1, 0.3 /)
    real(kr) :: fill(3) = 0.25_kr
    integer :: nq(2) = (/ 7, 8 /)
    real(kr), dimension(3) :: cs = (/ -.49046121234691808039984544033376e-1_kr, &
      +.10035582187599795575754676712933e-1_kr, +.27419931252196061034422160791471e-4_kr /)
    logical :: on(2) = .true.
    s = 0
    do i = 1, 3
      s = s + qw(i, j) * x
    end do
    do i = 1, 4
      s = s + xg(i) * x * x
    end do
    s = s + single(1) + single(2) + fill(2) * nq(j)
    s = s + cs(1) * x + cs(2) * x * x + cs(3)
    if (on(j)) s = s * 2
  end subroutine gauss
end module quad_mod
"""

DRIVER = """\
program drive
  use quad_mod
  implicit none
  integer :: k, j
  real(kr) :: s
  do j = 1, 2
    do k = 1, 5
      call gauss(0.37_kr * k, j, s)
      write(*, '(z16.16)') s
    end do
  end do
end program drive
"""


def translated(tmp_path: Path) -> tuple[Any, str]:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "quad_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:quad_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    assert not candidate.deferred, candidate.deferred
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    text = (out / "quad_mod_numpy.py").read_text()
    sys.path.insert(0, str(out))
    try:
        for name in [m for m in sys.modules if m.startswith("quad_mod")]:
            sys.modules.pop(name)
        return importlib.import_module("quad_mod_numpy"), text
    finally:
        sys.path.remove(str(out))
        for name in [m for m in sys.modules if m.startswith("quad_mod")]:
            sys.modules.pop(name)


def test_the_initialised_locals_are_not_zeros(tmp_path: Path) -> None:
    _, text = translated(tmp_path)
    for name in ("qw", "xg", "single", "fill", "nq", "on", "cs"):
        # an initialised local is SAVEd: module state ``<sub>__<name>`` (or, where
        # its value needs the call, the per-call local it was)
        line = next(line for line in text.splitlines() if re.match(rf"\s*(\w+__)?{name} =", line))
        assert "np.zeros" not in line and "declared initializer" in line, line


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_tables_answer_as_the_fortran_does(tmp_path: Path) -> None:
    build_dir = tmp_path / "gf"
    build_dir.mkdir()
    (build_dir / "quad_mod.f90").write_text(SOURCE)
    (build_dir / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O1", "-ffp-contract=off", "-o", "drive", "quad_mod.f90", "drive.f90"],
        check=True,
        cwd=build_dir,
        capture_output=True,
    )
    reference = subprocess.run(
        [str(build_dir / "drive")], check=True, cwd=build_dir, capture_output=True, text=True
    ).stdout.split()

    module, _ = translated(tmp_path)
    got = [module.gauss(np.float64(0.37) * k, j) for j in (1, 2) for k in range(1, 6)]
    assert [np.float64(v).view(np.uint64) for v in got] == [int(w, 16) for w in reference]


EXPRESSION = """\
module pair_mod
  implicit none
  integer, parameter :: kr = selected_real_kind(12)
contains
  subroutine pairs(j, s)
    integer, intent(in) :: j
    real(kr), intent(out) :: s
    integer :: pair(2) = (/ 1, 2 /) + (/ 3, 4 /)
    s = pair(j) * 0.5_kr
  end subroutine pairs
end module pair_mod
"""


def test_an_initializer_over_two_constructors_is_their_expression(tmp_path: Path) -> None:
    # ``(/1,2/) + (/3,4/)`` also spans ``(/`` to ``/)``; read as one
    # constructor its body was ``1,2/) + (/3,4``, which does not parse, and
    # the local was left the UB-guard zeros.
    root = tmp_path / "tree"
    root.mkdir()
    (root / "pair_mod.f90").write_text(EXPRESSION)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:pair_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    text = (out / "pair_mod_numpy.py").read_text()
    line = next(line for line in text.splitlines() if re.match(r"\s*(\w+__)?pair =", line))
    assert "np.zeros" not in line, line
    sys.path.insert(0, str(out))
    try:
        module = importlib.import_module("pair_mod_numpy")
        assert [module.pairs(1), module.pairs(2)] == [2.0, 3.0]
    finally:
        sys.path.remove(str(out))
        for name in [m for m in sys.modules if m.startswith("pair_mod")]:
            sys.modules.pop(name)
