"""Several functions that write a dummy, referenced in one expression, are each evaluated first.

CARMA's ``fractal_meanfield`` sums ``ajt = d1(ir)*fpi(ir,wom,fx_vars) +
d2(ir)*tau(ir,wom,fx_vars)``: ``fpi`` and ``tau`` declare their record dummy
``fx_vars`` intent(inout), so each translation hands it back beside its
result. One such reference was hoisted (``_fo<n>``); two refused as ``function
fpi has OUT/INOUT dummy argument(s) fx_vars, which only a whole-statement
reference `x = f(...)` can carry back`` (B053), and a delegated
``fractal_meanfield`` stopped there on every call. Fortran forbids a function
reference to affect or be affected by any other entity of its statement
(F2018 10.1.4), so in a conforming program their order is immaterial: each is
evaluated in source order into its own temporary, its dummies carried back,
and the expression reads the temporaries. Under ``.and.``/``.or.`` it stays
refused.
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

from recast.fortran.frontend import FortranFrontend  # noqa: E402
from recast.transform.numpy.translate import NumpyTranslation  # noqa: E402

SOURCE = """\
module pair_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  type vars_type
    real(r8) :: a
    real(r8) :: b
  end type vars_type
contains
  real(r8) function step(seed)
    integer :: seed
    seed = mod(1366*seed + 150889, 714025)
    step = real(seed, r8) / 714025.0_r8
  end function step

  real(r8) function fpi(l, x, v)
    integer, intent(in) :: l
    real(r8), intent(in) :: x
    type(vars_type), intent(inout) :: v
    fpi = v%a * l + x
  end function fpi

  real(r8) function tau(l, x, v)
    integer, intent(in) :: l
    real(r8), intent(in) :: x
    type(vars_type), intent(inout) :: v
    tau = v%b * l - x * fpi(l, x, v)
  end function tau

  subroutine both(n, s1, s2, total, ajt)
    integer, intent(in) :: n
    integer, intent(inout) :: s1, s2
    real(r8), intent(out) :: total, ajt
    type(vars_type) :: v
    integer :: i
    v%a = 0.25_r8
    v%b = 1.5_r8
    total = 0
    ajt = 0
    do i = 1, n
      total = total + 2*step(s1) + 3*step(s2)
      ajt = ajt + 0.5_r8*fpi(i, 0.125_r8*i, v) + 0.75_r8*tau(i, 0.375_r8, v)
    end do
  end subroutine both

  subroutine lucky(flag, s1, s2, hit)
    logical, intent(in) :: flag
    integer, intent(inout) :: s1, s2
    logical, intent(out) :: hit
    hit = flag .and. step(s1) + step(s2) > 0.5_r8
  end subroutine lucky
end module pair_mod
"""

DRIVER = """\
program drive
  use pair_mod
  implicit none
  integer :: s1, s2
  real(r8) :: total, ajt
  s1 = 17
  s2 = 4242
  call both(6, s1, s2, total, ajt)
  print '(a,1x,i0,1x,i0,2(1x,es25.17))', 'both', s1, s2, total, ajt
end program drive
"""


def translated(tmp_path: Path) -> tuple[Any, Any]:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "pair_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:pair_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        sys.modules.pop("pair_mod_numpy", None)
        return importlib.import_module("pair_mod_numpy"), candidate
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("pair_mod_numpy", None)


def test_each_operand_is_evaluated_first_in_source_order(tmp_path: Path) -> None:
    _, candidate = translated(tmp_path)
    deferred = [str(site) for site in candidate.deferred]
    assert not [site for site in deferred if "both" in site], deferred
    assert [site for site in deferred if "lucky" in site], deferred
    emitted = b"".join(candidate.files.values()).decode()
    assert "_fo0, s1 = step(s1)" in emitted, emitted
    assert "_fo1, s2 = step(s2)" in emitted, emitted


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_sums_are_the_fortran_sums(tmp_path: Path) -> None:
    build = tmp_path / "gf"
    build.mkdir()
    (build / "pair_mod.f90").write_text(SOURCE)
    (build / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O0", "-ffp-contract=off", "-o", "drive", "pair_mod.f90", "drive.f90"],
        check=True,
        cwd=build,
        capture_output=True,
    )
    words = subprocess.run(
        [str(build / "drive")], check=True, cwd=build, capture_output=True, text=True
    ).stdout.split()
    module, _ = translated(tmp_path)
    s1, s2, total, ajt = module.both(6, 17, 4242)
    assert [int(s1), int(s2)] == [int(words[1]), int(words[2])]
    assert float(total) == float(words[3])
    assert float(ajt) == float(words[4])
