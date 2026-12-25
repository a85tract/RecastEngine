"""The read/write gate on blocks the goto lowering and the in-place deferral
reshape.

NJOY2016's ``ccccr``, ``errorr``, ``groupr``, ``reconr`` and ``samm`` stopped
at ``static.rwset`` under the repaired engine with one to four blocks each
disagreeing with the source. Each excerpt below is the shape of one of them,
cut to a few statements (NJOY is public domain):

* a block that refuses *whole* after an earlier statement of the same
  construct was refused in place (``covcal``: an internal write, then a goto
  that is not a loop-exit pattern) must be queued as a whole-block raise --
  the renderer used to keep the *previous* block's body under this block's
  marker, so the emitted span was a neighbour's translation;
* a ``dcmplx(...)`` is an intrinsic call, not a read of a variable
  (``cshybr``);
* ``dtype=object`` on a character allocation spells a type, not a read of a
  variable called ``object`` (``ruina``);
* a module variable whose name begins with ``want_`` is that variable, not
  the optional-argument sentinel for the name after the prefix (``betset``'s
  ``Want_Partial_Derivs``);
* a call block immediately before a backward-goto region owns only its own
  lines, not the region's (``dldata``'s ``call tpidio`` before label 110).
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.executors.local import LocalExecutor
from recast.fortran.frontend import FortranFrontend
from recast.transform.numpy.translate import NumpyTranslation
from recast.verify.rwset import ReadWriteSetVerifier

SOURCE = """\
module lowered_mod
  implicit none
  integer, parameter :: kr = selected_real_kind(12)
  logical, public :: want_partial_derivs
  logical :: want_partial_u = .false.
  integer :: math = 0
  character(4), allocatable :: card(:)
contains

  ! reconr/cshybr: dcmplx is an intrinsic, not a variable read.
  subroutine cshybr(e, sigp)
    real(kr), intent(in) :: e
    real(kr), intent(out) :: sigp
    complex(kr) :: eye, one
    real(kr) :: zero = 0
    real(kr) :: uno = 1
    eye = dcmplx(zero, uno)
    one = dcmplx(uno, zero)
    sigp = e * dble(one) + aimag(eye)
  end subroutine cshybr

  ! reconr/ruina: allocate(card(nw)) on a character array emits dtype=object.
  subroutine ruina(ncards, nw)
    integer, intent(in) :: ncards
    integer, intent(out) :: nw
    integer :: i
    nw = 17 * ncards
    allocate(card(nw))
    do i = 1, nw
      card(i) = 'abcd'
    enddo
  end subroutine ruina

  ! samm/betset: a module variable called want_..., read inside a construct
  ! one of whose statements is refused in place.
  subroutine betset(nres, knpar, eres, str1)
    integer, intent(in) :: nres
    integer, intent(out) :: knpar
    real(kr), intent(in) :: eres
    character(len=*), intent(out) :: str1
    integer :: ires
    knpar = 0
    if (nres > 0) then
      do ires = 1, nres
        if (eres < 0) then
          write(str1, '(''p<0 set to 1 at eres='', 1p, e12.4)') eres
        endif
        if (want_partial_derivs) then
          knpar = knpar + 1
          if (want_partial_u) knpar = knpar + 1
        endif
      enddo
    endif
  end subroutine betset

  ! errorr/covcal: an internal write refused in place, then a goto the
  ! lowering refuses (a jump into the body of a nested DO), inside one
  ! labelled-DO construct.
  subroutine covcal(nl, lb, strng, cov)
    integer, intent(in) :: nl, lb
    character(len=*), intent(out) :: strng
    real(kr), intent(inout) :: cov(nl)
    integer :: il, j, k
    do 650 il = 1, nl
    if (lb > 8) then
      write(strng, '(''unpermitted for lb='', i2)') lb
    endif
    k = 0
    if (lb == 7) go to 345
    do 340 j = 1, 3
      cov(il) = cov(il) + 1
  345 k = k + 1
  340 continue
    cov(il) = cov(il) + k
  650 continue
  end subroutine covcal

  ! ccccr/dldata: a call block right before a backward-goto region.
  subroutine dldata(nin, e, ng)
    integer, intent(in) :: nin
    real(kr), intent(inout) :: e(10)
    integer, intent(out) :: ng
    integer :: nb, nw
    ng = 0
    call tpidio(nin, e, nb, nw)
  110 call contio(nin, e, nb, nw)
    if (math == -1) return
    ng = ng + nb
    if (nw > 0) go to 110
  end subroutine dldata

  subroutine tpidio(nin, e, nb, nw)
    integer, intent(in) :: nin
    real(kr), intent(inout) :: e(10)
    integer, intent(out) :: nb, nw
    e(1) = nin
    nb = 1
    nw = 0
  end subroutine tpidio

  subroutine contio(nin, e, nb, nw)
    integer, intent(in) :: nin
    real(kr), intent(inout) :: e(10)
    integer, intent(out) :: nb, nw
    e(2) = nin
    nb = 2
    nw = 0
    math = -1
  end subroutine contio
end module lowered_mod
"""


@pytest.fixture(scope="module")
def gated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("lowered")
    root = tmp_path / "tree"
    root.mkdir()
    (root / "lowered_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:lowered_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    verdict = ReadWriteSetVerifier().check(unit, candidate, tmp_path / "v", LocalExecutor(), {})
    emitted = next(iter(candidate.files.values())).decode()
    return {"candidate": candidate, "verdict": verdict, "emitted": emitted}


def _disagreeing(gated: dict[str, Any], subprogram: str) -> list[dict[str, Any]]:
    return [
        failure
        for failure in gated["verdict"].metrics.get("failures", [])
        if failure["block"].startswith(f"{subprogram}/")
    ]


def test_a_dcmplx_call_is_not_a_read_of_dcmplx(gated: dict[str, Any]) -> None:
    assert _disagreeing(gated, "cshybr") == []


def test_a_character_allocation_does_not_read_object(gated: dict[str, Any]) -> None:
    assert "dtype=object" in gated["emitted"]
    assert _disagreeing(gated, "ruina") == []


def test_a_module_variable_named_want_is_itself(gated: dict[str, Any]) -> None:
    assert _disagreeing(gated, "betset") == []


def test_a_block_refused_whole_after_an_in_place_refusal_is_a_raise(
    gated: dict[str, Any],
) -> None:
    report = gated["candidate"].notes["blocks"]
    refused = [
        entry
        for entry in report
        if entry["subprogram"] == "covcal" and entry["status"] == "agent_queue"
    ]
    assert refused, "the goto refusal was expected to queue covcal's loop block"
    goto_refusals = [entry for entry in refused if "not a loop-exit pattern" in entry["reason"]]
    assert goto_refusals, [entry["reason"] for entry in refused]
    for entry in goto_refusals:
        # A body could not be rendered: the block is a raise, not a
        # neighbour's translation kept under this block's marker (the
        # renderer used to take the previous block's body -- or, for a
        # subprogram's first block, no body at all).
        assert not entry.get("in_place"), entry
        lo, hi = entry["py_lines"]
        span = gated["emitted"].splitlines()[lo - 1 : hi]
        assert any(line.strip().startswith("raise NotImplementedError") for line in span)
    assert _disagreeing(gated, "covcal") == []


def test_a_call_block_before_a_backward_region_owns_its_own_lines(
    gated: dict[str, Any],
) -> None:
    assert "backward-goto region" in gated["emitted"]
    assert _disagreeing(gated, "dldata") == []


def test_the_whole_unit_passes_the_gate(gated: dict[str, Any]) -> None:
    assert gated["verdict"].metrics.get("failures", []) == []
