"""Goto shapes the emitter structures, checked against the source's own run.

The fixtures are the shapes of QUADPACK (``dqpsrt``, ``dqage``, ``dqagie``,
``dqelg``), SPARSKIT's ``coicsr`` and a Bessel routine, each cut down to a
few statements: labels on *action* statements rather than on CONTINUE, jumps
that leave a loop for a label further on, a label that is both jumped
forward into and looped back to, a jump to a labelled-DO terminator from a
loop nested in its body, a computed goto and an arithmetic IF. Every one
used to refuse as ``goto N is not a loop-exit pattern``.

The structural tests pin the emitted shape; the last test compiles the
fixture with gfortran, runs it, and holds the translation to the same
numbers.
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
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran import constants, interface
from recast.fortran._parse import f03, parse, walk
from recast.fortran.frontend import FortranFrontend
from recast.transform.numpy.subprograms import Subprograms
from recast.transform.numpy.translate import NumpyTranslation
from recast.transform.profiles import PROFILES

SOURCE = """\
module goto_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
contains

  ! dqpsrt: every label on an action statement, all jumped to from before
  ! it; two loops left for a label that is not the next statement; the
  ! index of the loop left read after it.
  subroutine sift(limit, last, maxerr, ermax, elist, iord, nrmax)
    integer, intent(in) :: limit, last
    integer, intent(inout) :: maxerr, nrmax
    real(r8), intent(out) :: ermax
    real(r8), intent(in) :: elist(limit)
    integer, intent(inout) :: iord(limit)
    integer :: i, ibeg, ido, isucc, j, jbnd, jupbn, k
    real(r8) :: errmax, errmin
    errmax = 0.0_r8
    if (last .gt. 2) go to 10
    iord(1) = 1
    iord(2) = 2
    go to 90
 10 errmax = elist(maxerr)
    if (nrmax .eq. 1) go to 30
    ido = nrmax - 1
    do i = 1, ido
      isucc = iord(nrmax - 1)
      if (errmax .le. elist(isucc)) go to 30
      iord(nrmax) = isucc
      nrmax = nrmax - 1
    end do
 30 jupbn = last
    if (last .gt. (limit/2 + 2)) jupbn = limit + 3 - last
    errmin = elist(last)
    jbnd = jupbn - 1
    ibeg = nrmax + 1
    if (ibeg .gt. jbnd) go to 50
    do i = ibeg, jbnd
      isucc = iord(i)
      if (errmax .ge. elist(isucc)) go to 60
      iord(i - 1) = isucc
    end do
 50 iord(jbnd) = maxerr
    iord(jupbn) = last
    go to 90
 60 iord(i - 1) = maxerr
    k = jbnd
    do j = i, jbnd
      isucc = iord(k)
      if (errmin .lt. elist(isucc)) go to 80
      iord(k + 1) = isucc
      k = k - 1
    end do
    iord(i) = last
    go to 90
 80 iord(k + 1) = last
 90 maxerr = iord(nrmax)
    ermax = elist(maxerr)
  end subroutine sift

  ! dqage: a guard jumping to a labelled RETURN, a loop left for the
  ! labelled assignment right after it, a labelled IF jumped to from
  ! before the loop, a forward label inside the loop body.
  subroutine tally(n, x, tol, total, ier)
    integer, intent(in) :: n
    real(r8), intent(in) :: x(n), tol
    real(r8), intent(out) :: total
    integer, intent(out) :: ier
    integer :: k
    real(r8) :: err
    ier = 0
    total = 0.0_r8
    err = 0.0_r8
    if (n .lt. 1) ier = 6
    if (ier .eq. 6) go to 999
    if (n .eq. 1) go to 60
    do k = 1, n
      if (x(k) .lt. 0.0_r8) go to 20
      total = total + x(k)
      err = err + x(k) * tol
 20   err = err + tol
      if (err .gt. 1.0_r8) go to 40
    end do
 40 total = total - err
    if (err .gt. 1.0_r8) ier = 2
 60 if (ier .ne. 0) total = -total
    if (ier .eq. 0) total = total * 2.0_r8
999 return
  end subroutine tally

  ! coicsr: two loops of labelled action statements, the second entered
  ! from inside the first as well as restarted from below, and a labelled
  ! DO after both.
  subroutine chase(n, ia, iwk)
    integer, intent(in) :: n
    integer, intent(inout) :: ia(n)
    integer, intent(out) :: iwk(n)
    integer :: init, k, i, inext
    init = 1
    k = 0
    iwk = 0
  5 i = ia(init)
    ia(init) = -1
  6 k = k + 1
    iwk(k) = i
    inext = ia(i)
    ia(i) = -1
    if (inext .lt. 0) goto 65
    i = inext
    if (k .lt. n) goto 6
    goto 70
 65 init = init + 1
    if (init .gt. n) goto 70
    if (ia(init) .lt. 0) goto 65
    goto 5
 70 do i = 1, n
      ia(i) = iwk(i)
    end do
  end subroutine chase

  ! BESSELJY: a goto out of an IF body to a labelled statement after a
  ! RETURN, a labelled DO whose terminator is the IF that leaves it, and a
  ! goto to a labelled-DO terminator from its own body.
  subroutine wander(x, lmax, y, ifail)
    real(r8), intent(in) :: x
    integer, intent(in) :: lmax
    real(r8), intent(out) :: y(lmax)
    integer, intent(out) :: ifail
    integer :: l
    real(r8) :: c, del
    ifail = 0
    y = 0.0_r8
    if (x .lt. 0.0_r8) then
      ifail = -1
      goto 5
    end if
    c = x
    do 1 l = 1, lmax
      c = c * 0.5_r8
      del = abs(c - 1.0_r8)
 1  if (del .lt. 0.1_r8) goto 2
    ifail = 1
    goto 5
 2  y(lmax) = c
    do 3 l = lmax - 1, 1, -1
 3  y(l) = y(l + 1) + x
    do 4 l = 1, lmax
      if (l .eq. 1) goto 4
      y(l) = y(l) / real(l, r8)
 4  continue
    return
 5  y(1) = -1.0_r8
    ifail = ifail + 10
  end subroutine wander

  ! a computed goto over three labels, and an arithmetic IF that loops
  ! back on one branch and leaves forward on the other two.
  subroutine dispatch(mode, nstop, y, n)
    integer, intent(in) :: mode, nstop
    real(r8), intent(out) :: y
    integer, intent(out) :: n
    y = 0.0_r8
    goto (10, 20, 30), mode
    y = -1.0_r8
 10 y = y + 1.0_r8
 20 y = y + 2.0_r8
 30 n = 1
200 y = y * 2.0_r8
    n = n + 1
    if (n - 1 - nstop) 200, 300, 300
300 continue
  end subroutine dispatch

  ! dqagie: a goto to the labelled-DO terminator from a loop nested in
  ! its body, beside one from the body itself.
  subroutine skim(n, m, a, s)
    integer, intent(in) :: n, m
    real(r8), intent(in) :: a(n, m)
    real(r8), intent(out) :: s
    integer :: i, k
    s = 0.0_r8
    do 90 i = 1, n
      if (a(i, 1) .lt. 0.0_r8) goto 90
      do k = 1, m
        if (a(i, k) .gt. 10.0_r8) goto 90
        s = s + a(i, k)
      end do
      s = s + 1.0_r8
 90 continue
  end subroutine skim
end module goto_mod
"""

ILLEGAL = """\
module leap_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
contains
  ! a jump into the body of an IF construct: no sequence holds both ends.
  subroutine leap(x, y)
    real(r8), intent(in) :: x
    real(r8), intent(out) :: y
    y = x
    if (x .gt. 0.0_r8) goto 7
    if (x .lt. -1.0_r8) then
      y = -y
 7    y = y + 1.0_r8
    end if
  end subroutine leap
end module leap_mod
"""

DRIVER = """\
program drive
  use goto_mod
  implicit none
  integer :: maxerr, nrmax, iord(8), ier, ia(6), iwk(6), ifail, n, i
  real(r8) :: ermax, elist(8), total, y(4), yy, s, a(3, 3)
  elist = (/ 0.5_r8, 0.9_r8, 0.1_r8, 0.7_r8, 0.3_r8, 0.0_r8, 0.0_r8, 0.0_r8 /)
  iord = (/ 2, 1, 4, 3, 5, 0, 0, 0 /)
  maxerr = 2
  nrmax = 1
  call sift(8, 5, maxerr, ermax, elist, iord, nrmax)
  print '(a,8(1x,i0))', 'sift', maxerr, nrmax, (iord(i), i = 1, 5)
  print '(a,1x,es25.17)', 'sift_ermax', ermax
  iord = (/ 1, 2, 0, 0, 0, 0, 0, 0 /)
  maxerr = 1
  nrmax = 1
  call sift(8, 2, maxerr, ermax, elist, iord, nrmax)
  print '(a,8(1x,i0))', 'sift2', maxerr, nrmax, (iord(i), i = 1, 2)
  call tally(4, (/ 1.0_r8, -2.0_r8, 3.0_r8, 4.0_r8 /), 0.05_r8, total, ier)
  print '(a,1x,es25.17,1x,i0)', 'tally', total, ier
  call tally(4, (/ 5.0_r8, 6.0_r8, 7.0_r8, 8.0_r8 /), 0.1_r8, total, ier)
  print '(a,1x,es25.17,1x,i0)', 'tally_err', total, ier
  call tally(1, (/ 2.5_r8 /), 0.1_r8, total, ier)
  print '(a,1x,es25.17,1x,i0)', 'tally_one', total, ier
  call tally(0, (/ 2.5_r8 /), 0.1_r8, total, ier)
  print '(a,1x,es25.17,1x,i0)', 'tally_none', total, ier
  ia = (/ 3, 1, 2, 6, 4, 5 /)
  call chase(6, ia, iwk)
  print '(a,12(1x,i0))', 'chase', ia, iwk
  ia = (/ 2, 1, 3, 5, 4, 6 /)
  call chase(6, ia, iwk)
  print '(a,12(1x,i0))', 'chase2', ia, iwk
  call wander(4.2_r8, 4, y, ifail)
  print '(a,1x,i0,4(1x,es25.17))', 'wander', ifail, y
  call wander(3.0_r8, 4, y, ifail)
  print '(a,1x,i0,4(1x,es25.17))', 'wander_fail', ifail, y
  call wander(-1.0_r8, 4, y, ifail)
  print '(a,1x,i0,4(1x,es25.17))', 'wander_neg', ifail, y
  call dispatch(1, 3, yy, n)
  print '(a,1x,es25.17,1x,i0)', 'dispatch1', yy, n
  call dispatch(2, 1, yy, n)
  print '(a,1x,es25.17,1x,i0)', 'dispatch2', yy, n
  call dispatch(3, 2, yy, n)
  print '(a,1x,es25.17,1x,i0)', 'dispatch3', yy, n
  call dispatch(4, 2, yy, n)
  print '(a,1x,es25.17,1x,i0)', 'dispatch4', yy, n
  a = reshape((/ 1.0_r8, -1.0_r8, 2.0_r8, 3.0_r8, 5.0_r8, 11.0_r8, 4.0_r8, 6.0_r8, 7.0_r8 /), &
              (/ 3, 3 /))
  call skim(3, 3, a, s)
  print '(a,1x,es25.17)', 'skim', s
end program drive
"""


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("goto") / "goto_mod.f90"
    path.write_text(SOURCE)
    return path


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


def node_of(path: Path, name: str) -> Any:
    return next(
        sub
        for sub in walk(parse(path), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == name
    )


def rendered(path: Path, name: str) -> tuple[list[str], list[dict[str, Any]]]:
    return build(path).render(node_of(path, name), name)


def stripped(lines: list[str]) -> list[str]:
    return [line.strip() for line in lines]


# --- the shapes ---------------------------------------------------------------


def test_a_label_on_an_action_statement_closes_the_region_before_it(source: Path) -> None:
    """``90 maxerr = iord(nrmax)``: the region for 90 wraps everything before
    the statement and the statement itself runs after the handler -- it is
    ``90 continue`` and the assignment, not a marker."""
    lines, report = rendered(source, "sift")
    assert all(entry["status"] == "mechanical" for entry in report), report
    assert "    try:  # forward-goto region (label 90)" in lines
    body = stripped(lines)
    at = body.index("pass  # 90 (region exit)")
    assert body[at + 1].startswith("# B")
    assert body[at + 2] == "maxerr = iord[nrmax - 1]"
    # The jumps out of the two loops reach labels further on, not the next
    # statement, so they are the region's exception rather than a break.
    assert "raise _FGoto('60')  # goto 60" in body
    assert "raise _FGoto('80')  # goto 80" in body
    assert "raise _FGoto('30')  # goto 30" in body


def test_regions_nest_one_per_label_from_the_last_label_out(source: Path) -> None:
    opened = [line for line in stripped(rendered(source, "sift")[0]) if line.startswith("try:")]
    assert opened == [
        "try:  # forward-goto region (label 90)",
        "try:  # forward-goto region (label 80)",
        "try:  # forward-goto region (label 60)",
        "try:  # forward-goto region (label 50)",
        "try:  # forward-goto region (label 30)",
        "try:  # forward-goto region (label 10)",
    ]


def test_the_exit_label_after_end_do_may_be_an_action_statement(source: Path) -> None:
    """``if (...) go to 40`` in the body, ``40 total = total - err`` right
    after ``end do``: a break, then the assignment as itself."""
    lines, report = rendered(source, "tally")
    assert all(entry["status"] == "mechanical" for entry in report), report
    body = stripped(lines)
    assert "break  # goto 40 == exit (label follows end do)" in body
    assert "total = (total - err)" in body
    # ``999 return`` is a labelled RETURN: the guard's jump reaches it as a
    # region, and the return stays a return.
    assert "raise _FGoto('999')  # goto 999" in body
    assert "try:  # forward-goto region (label 999)" in body
    assert "try:  # forward-goto region (label 60)" in body
    # A forward label inside the loop body forms its region there.
    assert "try:  # forward-goto region (label 20)" in body
    assert "raise _FGoto('20')  # goto 20" in body


def test_a_loop_label_jumped_into_from_before_it_gets_an_entry_region(source: Path) -> None:
    """coicsr's 65: ``goto 65`` from inside the loop of label 6 lands on
    the first pass of the loop of label 65, which follows -- so the
    statements before it, the loop of 6 included, sit in a region for 65
    and the loop itself comes right after the handler."""
    lines, report = rendered(source, "chase")
    assert all(entry["status"] == "mechanical" for entry in report), report
    body = stripped(lines)
    entry = body.index("try:  # forward-goto region (label 65)")
    loop = body.index("while True:  # backward-goto region (label 65)")
    inner = body.index("while True:  # backward-goto region (label 6)")
    assert entry < inner < loop
    assert body[loop - 1] == "pass  # 65 (region exit)"
    outer = body.index("while True:  # backward-goto region (label 5)")
    assert outer < entry
    # ``70 do i = 1, n`` -- a label on a DO statement -- is the last label.
    assert "try:  # forward-goto region (label 70)" in body
    assert body.index("try:  # forward-goto region (label 70)") < outer


def test_a_jump_to_the_terminator_from_a_nested_loop_is_a_region(source: Path) -> None:
    """``goto 90`` from the inner ``do k`` inside ``do 90 i``: Python's
    ``continue`` would cycle the inner loop, so the terminator stays in the
    body as a labelled statement and every jump to it is the region's
    exception -- the one from the body's own level included."""
    lines, report = rendered(source, "skim")
    assert all(entry["status"] == "mechanical" for entry in report), report
    body = stripped(lines)
    assert "try:  # forward-goto region (label 90)" in body
    assert body.count("raise _FGoto('90')  # goto 90") == 2
    assert not any(line.startswith("continue  # goto 90") for line in body)


def test_a_labelled_do_terminator_from_its_own_body_is_still_a_cycle(source: Path) -> None:
    body = stripped(rendered(source, "wander")[0])
    assert "continue  # goto 4 == cycle (labeled-DO terminator)" in body


def test_a_goto_out_of_an_if_body_reaches_a_label_past_a_return(source: Path) -> None:
    """BESSELJY's ``goto 5`` inside ``if ... then``, to ``5 write(*,10)``
    after the RETURN, and the labelled-DO ``do 1 ... / 1 if (...) goto 2``
    whose terminator is the IF that leaves it."""
    lines, report = rendered(source, "wander")
    assert all(entry["status"] == "mechanical" for entry in report), report
    body = stripped(lines)
    assert "try:  # forward-goto region (label 5)" in body
    assert body.count("raise _FGoto('5')  # goto 5") == 2
    assert "try:  # forward-goto region (label 2)" in body
    assert "raise _FGoto('2')  # goto 2" in body
    assert "y[lmax - 1] = c" in body


def test_a_computed_goto_is_a_chain_over_its_labels(source: Path) -> None:
    lines, report = rendered(source, "dispatch")
    assert all(entry["status"] == "mechanical" for entry in report), report
    body = stripped(lines)
    chain = body.index("if mode == 1:  # computed goto")
    assert body[chain : chain + 6] == [
        "if mode == 1:  # computed goto",
        "raise _FGoto('10')  # goto 10",
        "elif mode == 2:  # computed goto",
        "raise _FGoto('20')  # goto 20",
        "elif mode == 3:  # computed goto",
        "raise _FGoto('30')  # goto 30",
    ]


def test_an_arithmetic_if_is_a_three_way_goto(source: Path) -> None:
    """``if (n-1-nstop) 200, 300, 300``: back to 200 while negative, on to
    300 otherwise -- the loop of 200 with the region of 300 around it."""
    body = stripped(rendered(source, "dispatch")[0])
    at = body.index("_aif = ((n - 1) - nstop)  # arithmetic IF")
    assert body[at + 1 : at + 7] == [
        "if _aif < 0:",
        "raise _FGoto('200')  # goto 200",
        "elif _aif == 0:",
        "raise _FGoto('300')  # goto 300",
        "else:",
        "raise _FGoto('300')  # goto 300",
    ]
    assert body.index("try:  # forward-goto region (label 300)") < body.index(
        "while True:  # backward-goto region (label 200)"
    )


def test_a_jump_into_a_nested_construct_is_refused_with_the_label_named(
    tmp_path: Path,
) -> None:
    path = tmp_path / "leap_mod.f90"
    path.write_text(ILLEGAL)
    _, report = rendered(path, "leap")
    refused = [entry for entry in report if entry["status"] == "agent_queue"]
    assert len(refused) == 1
    assert refused[0]["reason"].startswith("goto 7 is not a loop-exit pattern (label 7 ")


# --- the numbers --------------------------------------------------------------


def translated(tmp_path: Path) -> Any:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "goto_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:goto_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    assert not candidate.deferred, candidate.deferred
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        sys.modules.pop("goto_mod_numpy", None)
        return importlib.import_module("goto_mod_numpy")
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("goto_mod_numpy", None)


def fortran_run(tmp_path: Path) -> dict[str, list[str]]:
    build_dir = tmp_path / "gf"
    build_dir.mkdir()
    (build_dir / "goto_mod.f90").write_text(SOURCE)
    (build_dir / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O0", "-o", "drive", "goto_mod.f90", "drive.f90"],
        check=True,
        cwd=build_dir,
        capture_output=True,
    )
    output = subprocess.run(
        [str(build_dir / "drive")], check=True, cwd=build_dir, capture_output=True, text=True
    ).stdout
    return {line.split()[0]: line.split()[1:] for line in output.splitlines() if line.strip()}


def ints(words: list[str]) -> list[int]:
    return [int(w) for w in words]


def reals(words: list[str]) -> list[float]:
    return [float(w) for w in words]


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_structured_regions_run_as_the_fortran_does(tmp_path: Path) -> None:
    """Every fixture routine, on inputs that take each jump at least once,
    against the same source compiled by gfortran: bit for bit."""
    import numpy as np

    truth = fortran_run(tmp_path)
    module = translated(tmp_path)

    elist = np.array([0.5, 0.9, 0.1, 0.7, 0.3, 0.0, 0.0, 0.0])
    iord = np.array([2, 1, 4, 3, 5, 0, 0, 0], dtype=np.int32)
    maxerr, ermax, iord, nrmax = module.sift(8, 5, 2, elist, iord, 1)
    assert [int(maxerr), int(nrmax), *iord[:5].tolist()] == ints(truth["sift"])
    assert float(ermax) == reals(truth["sift_ermax"])[0]
    iord = np.array([1, 2, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    maxerr, ermax, iord, nrmax = module.sift(8, 2, 1, elist, iord, 1)
    assert [int(maxerr), int(nrmax), *iord[:2].tolist()] == ints(truth["sift2"])

    for key, n, x, tol in (
        ("tally", 4, [1.0, -2.0, 3.0, 4.0], 0.05),
        ("tally_err", 4, [5.0, 6.0, 7.0, 8.0], 0.1),
        ("tally_one", 1, [2.5], 0.1),
        ("tally_none", 0, [2.5], 0.1),
    ):
        total, ier = module.tally(n, np.array(x), tol)
        assert [float(total)] == reals(truth[key][:1]), key
        assert int(ier) == ints(truth[key][1:])[0], key

    for key, ia in (("chase", [3, 1, 2, 6, 4, 5]), ("chase2", [2, 1, 3, 5, 4, 6])):
        ia_out, iwk = module.chase(6, np.array(ia, dtype=np.int32))
        assert ia_out.tolist() + iwk.tolist() == ints(truth[key]), key

    for key, x in (("wander", 4.2), ("wander_fail", 3.0), ("wander_neg", -1.0)):
        y, ifail = module.wander(x, 4)
        assert int(ifail) == ints(truth[key][:1])[0], key
        assert y.tolist() == reals(truth[key][1:]), key

    for key, mode, nstop in (
        ("dispatch1", 1, 3),
        ("dispatch2", 2, 1),
        ("dispatch3", 3, 2),
        ("dispatch4", 4, 2),
    ):
        y, n = module.dispatch(mode, nstop)
        assert [float(y), int(n)] == [reals(truth[key][:1])[0], ints(truth[key][1:])[0]], key

    a = np.array([1.0, -1.0, 2.0, 3.0, 5.0, 11.0, 4.0, 6.0, 7.0]).reshape((3, 3), order="F")
    assert float(module.skim(3, 3, a)) == reals(truth["skim"])[0]
