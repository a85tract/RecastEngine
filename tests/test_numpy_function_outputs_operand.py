"""A function that writes a dummy, referenced inside an expression, is evaluated first.

purr's ``ladr2`` draws ``n = int(1 + start*rann(kk))``: ``rann`` advances
its seed ``idum`` (an intent-less dummy it assigns), so the translation
hands ``idum`` back beside the result. Only a whole-statement reference
``x = f(...)`` could unpack that tuple, and every other spelling refused as
``function rann has OUT/INOUT dummy argument(s) idum, which only a
whole-statement reference `x = f(...)` can carry back`` -- the whole
ladder with it. Fortran forbids a function reference to affect or be
affected by any other entity of its statement (F2018 10.1.4), so the
reference is evaluated first into ``_fo<n>``, its dummies carried back, and
the expression reads the temporary. Under ``.and.``/``.or.`` the processor
may not evaluate it at all, and that stays refused.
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
module draws_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  integer :: kk
contains
  real(r8) function step(seed)
    integer :: seed
    seed = mod(1366*seed + 150889, 714025)
    step = real(seed, r8) / 714025.0_r8
  end function step

  subroutine pick(n, seed, picks, total)
    integer, intent(in) :: n
    integer, intent(inout) :: seed
    integer, intent(out) :: picks(n)
    real(r8), intent(out) :: total
    integer :: i
    real(r8) :: start
    start = 7
    total = 0
    do i = 1, n
      picks(i) = int(1 + start*step(seed))
      total = total + 0.5_r8*step(seed)
    end do
  end subroutine pick

  subroutine reseed(s)
    integer, intent(in) :: s
    kk = s
  end subroutine reseed

  subroutine ladder(n, picks, rr)
    integer, intent(in) :: n
    integer, intent(out) :: picks(n)
    real(r8), intent(out) :: rr
    integer :: i
    rr = step(kk)
    do i = 1, n
      picks(i) = int(1 + 5*step(kk))
    end do
  end subroutine ladder

  subroutine lucky(flag, seed, hit)
    logical, intent(in) :: flag
    integer, intent(inout) :: seed
    logical, intent(out) :: hit
    hit = flag .and. step(seed) > 0.5_r8
  end subroutine lucky
end module draws_mod
"""

DRIVER = """\
program drive
  use draws_mod
  implicit none
  integer :: seed, picks(5)
  real(r8) :: total
  seed = 17
  call pick(5, seed, picks, total)
  print '(a,1x,i0,5(1x,i0),1x,es25.17)', 'pick', seed, picks, total
  call reseed(29)
  call ladder(5, picks, total)
  print '(a,1x,i0,5(1x,i0),1x,es25.17)', 'ladder', kk, picks, total
end program drive
"""


def translated(tmp_path: Path) -> tuple[Any, Any]:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "draws_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:draws_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        sys.modules.pop("draws_mod_numpy", None)
        return importlib.import_module("draws_mod_numpy"), candidate
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("draws_mod_numpy", None)


def test_the_operand_is_evaluated_first_and_a_logical_one_refuses(tmp_path: Path) -> None:
    _, candidate = translated(tmp_path)
    deferred = [str(site) for site in candidate.deferred]
    assert not [site for site in deferred if "pick" in site], deferred
    assert [site for site in deferred if "lucky" in site], deferred
    emitted = b"".join(candidate.files.values()).decode()
    assert "_fo0, seed = step(seed)" in emitted, emitted


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_draws_are_the_fortran_draws(tmp_path: Path) -> None:
    build = tmp_path / "gf"
    build.mkdir()
    (build / "draws_mod.f90").write_text(SOURCE)
    (build / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O0", "-o", "drive", "draws_mod.f90", "drive.f90"],
        check=True,
        cwd=build,
        capture_output=True,
    )
    words = subprocess.run(
        [str(build / "drive")], check=True, cwd=build, capture_output=True, text=True
    ).stdout.split()
    module, _ = translated(tmp_path)
    seed, picks, total = module.pick(5, 17)
    assert [int(seed), *(int(p) for p in picks)] == [int(w) for w in words[1:7]]
    assert float(total) == float(words[7])
    # ``kk`` is the module's: the draws advance it there, not in a local
    # of ``ladder`` that its first read would find unbound.
    module.reseed(29)
    picks, rr = module.ladder(5)
    assert [int(module.kk), *(int(p) for p in picks)] == [int(w) for w in words[9:15]]
    assert float(rr) == float(words[15])


def test_the_temporary_is_not_a_source_variable(tmp_path: Path) -> None:
    """``_fo0`` is written and read by the emitted block alone: static.rwset
    sees the source's reads and writes of ``seed`` and nothing else."""
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.registry import REGISTRY
    from recast.verify.rwset import factory

    root = tmp_path / "staged"
    root.mkdir()
    (root / "draws_mod.f90").write_text(SOURCE)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("draws_mod"))
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, frontend.analyze(unit, root), {"root": str(root)}
    )
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
