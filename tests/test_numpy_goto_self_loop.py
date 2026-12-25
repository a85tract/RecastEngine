"""A label on a construct whose own body jumps back to it is a loop.

Numerical Recipes' bisection, as Duo's ``splint`` (its most-called kernel,
3507 calls in the PS benchmark) and ``polint``/``quinat`` in the same file
spell it::

    1 if (khi-klo.gt.1) then
        k=(khi+klo)/2
        ...
        goto 1
      endif

The region planner looked for a ``goto`` to a label only in the statements
*after* the labelled one, so the jump from inside the IF the label sits on
was not a backward jump and refused as ``goto 1 is not a loop-exit pattern``.
The labelled statement itself is the loop's span.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran import constants, interface  # noqa: E402
from recast.fortran._parse import f03, parse, walk  # noqa: E402
from recast.fortran.frontend import FortranFrontend  # noqa: E402
from recast.transform.numpy.subprograms import Subprograms  # noqa: E402
from recast.transform.numpy.translate import NumpyTranslation  # noqa: E402
from recast.transform.profiles import PROFILES  # noqa: E402

SOURCE = """\
module bisect_mod
  implicit none
  integer, parameter :: rk = selected_real_kind(12)
contains
  subroutine splint(xa, ya, y2a, n, x, y)
    integer :: n, klo, khi, k
    real(kind=rk) :: x, y, xa(n), y2a(n), ya(n)
    real(kind=rk) :: a, b, h
    klo = 1
    khi = n
  1 if (khi-klo.gt.1) then
      k = (khi+klo)/2
      if (xa(k).gt.x) then
        khi = k
      else
        klo = k
      endif
      goto 1
    endif
    h = xa(khi)-xa(klo)
    if (h.eq.0._rk) then
      y = 0
      return
    endif
    a = (xa(khi)-x)/h
    b = (x-xa(klo))/h
    y = a*ya(klo)+b*ya(khi)+((a**3-a)*y2a(klo)+(b**3-b)*y2a(khi))*(h**2)/6._rk
    return
  end subroutine splint
end module bisect_mod
"""

DRIVER = """\
program drive
  use bisect_mod
  implicit none
  integer, parameter :: n = 9
  real(rk) :: xa(n), ya(n), y2a(n), y
  integer :: i
  do i = 1, n
    xa(i) = 0.5_rk * i
    ya(i) = 0.25_rk * xa(i) * xa(i)
    y2a(i) = 0.5_rk
  end do
  do i = 0, 20
    call splint(xa, ya, y2a, n, 0.31_rk + 0.2_rk * i, y)
    write(*,'(z16.16)') y
  end do
end program drive
"""


def node_of(path: Path, name: str) -> Any:
    return next(
        sub
        for sub in walk(parse(path), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == name
    )


def rendered(tmp_path: Path) -> list[str]:
    path = tmp_path / "bisect_mod.f90"
    path.write_text(SOURCE)
    return Subprograms(
        record=interface.extract(path, kind_assumptions={}),
        constants=constants.extract(path),
        profile=PROFILES["gfortran"],
        patches={},
        intrinsics={},
        poison_undefined=False,
        poison_integers=False,
    ).render(node_of(path, "splint"), "splint")[0]


def test_the_labelled_if_is_its_own_backward_region(tmp_path: Path) -> None:
    lines = [line.strip() for line in rendered(tmp_path)]
    assert "while True:  # backward-goto region (label 1)" in lines
    assert "raise _FGoto('1')  # goto 1" in lines
    assert not any("NotImplementedError" in line or "not a loop-exit" in line for line in lines)


def translated(tmp_path: Path) -> Any:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "bisect_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:bisect_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    assert not candidate.deferred, candidate.deferred
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        sys.modules.pop("bisect_mod_numpy", None)
        return importlib.import_module("bisect_mod_numpy")
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("bisect_mod_numpy", None)


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_bisection_runs_as_the_fortran_does(tmp_path: Path) -> None:
    build_dir = tmp_path / "gf"
    build_dir.mkdir()
    (build_dir / "bisect_mod.f90").write_text(SOURCE)
    (build_dir / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O1", "-o", "drive", "bisect_mod.f90", "drive.f90"],
        check=True,
        cwd=build_dir,
        capture_output=True,
    )
    reference = subprocess.run(
        [str(build_dir / "drive")], check=True, cwd=build_dir, capture_output=True, text=True
    ).stdout.split()

    module = translated(tmp_path)
    xa = 0.5 * np.arange(1, 10, dtype=np.float64)
    ya, y2a = 0.25 * xa * xa, np.full(9, 0.5)
    got = [module.splint(xa, ya, y2a, 9, 0.31 + 0.2 * i, 0.0) for i in range(21)]
    assert [np.float64(v).view(np.uint64) for v in got] == [int(w, 16) for w in reference]
