"""Gotos whose labels interleave are one flat dispatch, not a refusal.

The regions (``plan_regions``) nest: a forward ``try`` or a backward
``while`` per label. Three NJOY shapes do not nest, and each refused as
``goto N is not a loop-exit pattern``:

* ``cross`` (unresr's ``unresl``): a forward jump over a label that a later
  goto loops back to -- the two labels' spans cross;
* ``tail`` (unresr's ``uw``, purr's ``uw2``): a computed goto as a return
  address, ``go to (35,50,95),kw`` at the end of a shared tail that two
  convergence loops jump into;
* ``ladder`` (reconr's ``csunr1``): forward and backward jumps interleaved,
  one of them leaving a DO for a label of the enclosing sequence.

A sequence the regions do not cover is emitted as one resume-index
dispatch: each labelled stretch under ``if _pcN <= i``, one ``while``/
``try`` around them whose handler sets ``_pcN`` to the label raised. A
``break``/``continue`` meant for a loop outside the dispatch would leave the
dispatch's own ``while``, so an EXIT there refuses rather than binding to
the wrong loop. The last test holds the translations to gfortran's run of
the same source, bit for bit.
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
module dispatch_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
contains

  subroutine cross(n, s)
    integer, intent(in) :: n
    integer, intent(out) :: s
    integer :: turns
    s = 0
    turns = 0
    go to 200
110 continue
    s = s + 100
200 continue
    turns = turns + 1
    s = s + turns
    if (turns .lt. n) go to 110
  end subroutine cross

  subroutine tail(x, mode, y, k)
    real(r8), intent(in) :: x
    integer, intent(in) :: mode
    real(r8), intent(out) :: y
    integer, intent(out) :: k
    integer :: kw
    real(r8) :: t, prev
    y = 0
    k = 0
    if (x .ne. 0) go to 20
    y = 1
    return
 20 continue
    kw = 1
    if (mode .eq. 2) go to 40
 30 continue
    prev = y
    t = x / (k + 1)
    go to 80
 35 continue
    k = k + 1
    if (abs(y - prev) .ge. 1.0e-3_r8 .and. k .lt. 50) go to 30
    return
 40 continue
    kw = 2
    t = x * 0.5_r8
 45 continue
    prev = y
    go to 80
 50 continue
    k = k + 1
    t = t * 0.5_r8
    if (abs(y - prev) .ge. 1.0e-3_r8 .and. k .lt. 50) go to 45
    return
 80 continue
    y = y + t * t
    if (y .lt. 1.0e3_r8) go to 90
    y = y * 1.0e-3_r8
 90 continue
    go to (35, 50, 95), kw
 95 return
  end subroutine tail

  subroutine ladder(n, a, lo, hi, s)
    integer, intent(in) :: n
    real(r8), intent(in) :: a(n)
    real(r8), intent(in) :: lo, hi
    real(r8), intent(out) :: s
    integer :: i, turns
    s = 0
    turns = 0
    go to 30
 10 continue
    do i = 1, n
      if (a(i) .gt. hi) go to 40
      s = s + a(i)
    end do
    go to 50
 30 continue
    turns = turns + 1
    if (turns .le. 2) go to 10
    go to 50
 40 continue
    s = s - hi
    if (s .gt. lo) go to 30
 50 continue
    s = s + turns
  end subroutine ladder

  subroutine inner(n, s)
    integer, intent(in) :: n
    integer, intent(out) :: s
    integer :: i, k
    s = 0
    do i = 1, n
      k = i
      go to 20
 10   k = k + 10
 20   k = k + 1
      if (k .lt. 5) go to 10
      s = s + k
    end do
  end subroutine inner

  subroutine leaves(n, s)
    integer, intent(in) :: n
    integer, intent(out) :: s
    integer :: i, k
    s = 0
    do i = 1, n
      k = i
      go to 20
 10   k = k + 10
 20   k = k + 1
      if (k .gt. 30) exit
      if (k .lt. 5) go to 10
      s = s + k
    end do
  end subroutine leaves

  subroutine stale(n, s)
    integer, intent(in) :: n
    integer, intent(out) :: s
    integer :: i, k
    s = 0
    go to 200
110 continue
    s = s + 100
    do i = 1, n
      k = i
      go to 20
 10   k = k + 10
 20   k = k + 1
      if (k .gt. 30) exit
      if (k .lt. 5) go to 10
      s = s + k
    end do
200 continue
    s = s + 1
    if (s .lt. n) go to 110
  end subroutine stale
end module dispatch_mod
"""

DRIVER = """\
program drive
  use dispatch_mod
  implicit none
  integer :: s, k
  real(r8) :: y, t
  real(r8) :: a(4) = (/ 1.5_r8, 2.5_r8, 9.0_r8, 0.5_r8 /)
  call cross(1, s); print '(a,1x,i0)', 'cross1', s
  call cross(3, s); print '(a,1x,i0)', 'cross3', s
  call tail(0.0_r8, 1, y, k); print '(a,1x,es25.17,1x,i0)', 'tail0', y, k
  call tail(3.0_r8, 1, y, k); print '(a,1x,es25.17,1x,i0)', 'tail1', y, k
  call tail(70.0_r8, 2, y, k); print '(a,1x,es25.17,1x,i0)', 'tail2', y, k
  call ladder(4, a, 1.0_r8, 5.0_r8, t); print '(a,1x,es25.17)', 'ladder', t
  call ladder(4, a, 100.0_r8, 5.0_r8, t); print '(a,1x,es25.17)', 'ladder_lo', t
  call ladder(4, a, 1.0_r8, 50.0_r8, t); print '(a,1x,es25.17)', 'ladder_hi', t
  call inner(6, s); print '(a,1x,i0)', 'inner', s
end program drive
"""


def build(path: Path) -> Subprograms:
    return Subprograms(
        record=interface.extract(path, kind_assumptions={}),
        constants=constants.extract(path),
        profile=PROFILES["ifx"],
        patches={},
        intrinsics={},
        poison_undefined=False,
        poison_integers=False,
    )


def rendered(tmp_path: Path, name: str) -> tuple[list[str], list[dict[str, Any]]]:
    path = tmp_path / "dispatch_mod.f90"
    path.write_text(SOURCE)
    node = next(
        sub
        for sub in walk(parse(path), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == name
    )
    return build(path).render(node, name)


@pytest.mark.parametrize("name", ["cross", "tail", "ladder", "inner"])
def test_interleaved_labels_are_one_flat_dispatch(tmp_path: Path, name: str) -> None:
    lines, report = rendered(tmp_path, name)
    assert not [entry for entry in report if entry["status"] == "agent_queue"], report
    assert any("# goto dispatch (labels" in line for line in lines), "\n".join(lines)
    # However many labels, the dispatch opens three blocks.
    assert sum("while True:" in line for line in lines) == 1


def test_an_exit_inside_a_dispatch_in_a_loop_body_refuses(tmp_path: Path) -> None:
    """``break`` there would leave the dispatch's ``while``, not the DO."""
    _, report = rendered(tmp_path, "leaves")
    refused = [entry for entry in report if entry["status"] == "agent_queue"]
    assert refused and "EXIT inside a goto dispatch" in refused[0]["reason"], report


def test_a_refused_block_leaves_no_region_open_for_the_next(tmp_path: Path) -> None:
    """NJOY's groupr: the top-level sequence is a dispatch, and a block inside
    it holds a nested dispatch that refuses (an EXIT). The nested one's
    labels stayed on the stack, and the next stop of the outer dispatch
    looked itself up in the inner one: ``KeyError: '200'``, and the whole
    unit -- with errorm, which bundles it -- did not translate."""
    lines, report = rendered(tmp_path, "stale")
    refused = [entry for entry in report if entry["status"] == "agent_queue"]
    assert len(refused) == 1 and "EXIT inside a goto dispatch" in refused[0]["reason"]
    assert any(line.strip().startswith("if _pc0 <= ") and "# 200" in line for line in lines)
    compile("\n".join(lines), "<stale>", "exec")


def translated(tmp_path: Path) -> Any:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "dispatch_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:dispatch_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    refused = [str(site) for site in candidate.deferred]
    assert [site for site in refused if "leaves" not in site and "stale" not in site] == []
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        sys.modules.pop("dispatch_mod_numpy", None)
        return importlib.import_module("dispatch_mod_numpy")
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("dispatch_mod_numpy", None)


def fortran_run(tmp_path: Path) -> dict[str, list[str]]:
    build_dir = tmp_path / "gf"
    build_dir.mkdir()
    (build_dir / "dispatch_mod.f90").write_text(SOURCE)
    (build_dir / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O0", "-o", "drive", "dispatch_mod.f90", "drive.f90"],
        check=True,
        cwd=build_dir,
        capture_output=True,
    )
    output = subprocess.run(
        [str(build_dir / "drive")], check=True, cwd=build_dir, capture_output=True, text=True
    ).stdout
    return {line.split()[0]: line.split()[1:] for line in output.splitlines() if line.strip()}


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_dispatch_runs_as_the_fortran_does(tmp_path: Path) -> None:
    truth = fortran_run(tmp_path)
    module = translated(tmp_path)
    for key, n in (("cross1", 1), ("cross3", 3)):
        assert int(module.cross(n)) == int(truth[key][0]), key
    for key, x, mode in (("tail0", 0.0, 1), ("tail1", 3.0, 1), ("tail2", 70.0, 2)):
        y, k = module.tail(np.float64(x), mode)
        assert [float(y), int(k)] == [float(truth[key][0]), int(truth[key][1])], key
    a = np.array([1.5, 2.5, 9.0, 0.5])
    for key, lo, hi in (("ladder", 1.0, 5.0), ("ladder_lo", 100.0, 5.0), ("ladder_hi", 1.0, 50.0)):
        assert float(module.ladder(4, a, lo, hi)) == float(truth[key][0]), key
    assert int(module.inner(6)) == int(truth["inner"][0])


def test_the_resume_index_is_not_a_source_read(tmp_path: Path) -> None:
    """``_pc0`` is scaffolding: every dispatched block passes static.rwset.

    Without it the gate read ``_pc0`` as a name the source block never reads
    (``reads_target_only: _pc0``) and stopped the unit before the replay.
    """
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.registry import REGISTRY
    from recast.verify.rwset import factory

    root = tmp_path / "staged"
    root.mkdir()
    (root / "dispatch_mod.f90").write_text(SOURCE.replace("exit", "k = k + 1"))
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("dispatch_mod"))
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, frontend.analyze(unit, root), {"root": str(root)}
    )
    assert "_pc0 = 0" in b"".join(candidate.files.values()).decode()
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
