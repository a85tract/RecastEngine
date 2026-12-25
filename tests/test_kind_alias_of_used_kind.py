"""A module's kind parameter named after a kind it uses resolves through it.

Duo's timer module declares ``integer, parameter :: trk = rk`` (timer.f90 L27),
``rk`` coming from ``use accuracy`` (and, in the survey config, from
``kind_assumptions``: ``rk: float64``). The module's parameters were resolved
against each other alone, before the used and assumed kinds joined the map, so
``real(trk), save :: overflow = 0`` stayed ``UNKNOWN_REAL_KIND(trk)``; the
translation then did not keep it as SAVEd module state, and the replay of
``define_quanta_bookkeeping`` (TimerStart -> get_real_time) raised
``UnboundLocalError: cannot access local variable 'overflow'``. The rule: the
kinds a module sees from outside -- its USEs, the operator's assumptions -- are
where its own kind parameters are read, behind its own.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

TIMER = """\
module timer
  use accuracy
  implicit none
  integer, parameter :: trk = rk
  integer, parameter :: wide = trk
  real(trk) :: total = 0
contains
  function tick() result(t)
    real(wide) :: t
    real(trk), save :: overflow = 0
    overflow = overflow + 1
    t = overflow
  end function tick
end module timer
"""


def test_a_kind_named_after_a_used_one_resolves_through_it(tmp_path: Path) -> None:
    from recast.fortran import interface

    path = tmp_path / "timer.f90"
    path.write_text(TIMER)
    record = interface.extract(path, kind_assumptions={"rk": "float64"})
    assert record["kind_map"]["trk"] == "float64"
    assert record["kind_map"]["wide"] == "float64"
    assert {s["name"]: s["dtype"] for s in record["module_state"]}["total"] == "float64"
    (tick,) = [s for s in record["subprograms"] if s["name"] == "tick"]
    assert {v["name"]: v["dtype"] for v in tick["locals"]}["overflow"] == "float64"


def test_a_kind_the_module_declares_itself_stays_its_own(tmp_path: Path) -> None:
    from recast.fortran import interface

    path = tmp_path / "timer.f90"
    path.write_text(TIMER.replace("trk = rk", "trk = selected_real_kind(6)"))
    record = interface.extract(path, kind_assumptions={"rk": "float64", "trk": "float64"})
    assert record["kind_map"]["trk"] == "float32"
