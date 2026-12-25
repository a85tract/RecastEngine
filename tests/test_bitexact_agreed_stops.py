"""A routine that stops on every draw is compared on the stop.

Once character dummies are drawn, an error handler -- QE's ``errore``,
NJOY's ``error`` -- is gated, and every draw ends in its ERROR STOP. The
candidate's translated stop is a ``SystemExit``; with the reference in its
own process, the harness asks it the same draw and reads its exit status.
A stop on both sides with one status is what the source does on that
draw, and for such a routine the whole of what there is to compare: a
point per draw, named on the verdict. A reference that answered where the
candidate stopped, or stopped with another status, is a mismatch.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.executors.local import LocalExecutor
from recast.fortran.frontend import FortranFrontend
from recast.model import Confidence
from recast.verify.bitexact import BitexactVerifier, _stop_status, _with_character_facts

GFORTRAN = shutil.which("gfortran")

HANDLERS = """\
module handlers_mod
  implicit none
contains
  subroutine error(from, mess1, mess2)
    character(len=*), intent(in) :: from, mess1, mess2
    write(*, '(a)') trim(from) // ': ' // trim(mess1) // ' ' // trim(mess2)
    stop 77
  end subroutine error

  subroutine errore(calling_routine, message, ierr)
    character(len=*), intent(in) :: calling_routine, message
    integer, intent(in) :: ierr
    if (ierr <= 0) return
    write(*, *) trim(calling_routine), ': ', trim(message), ierr
    error stop 1
  end subroutine errore
end module handlers_mod
"""


def test_a_translated_stop_carries_the_status_the_process_would_end_with() -> None:
    assert _stop_status(None) == 0
    assert _stop_status(77) == 77
    assert _stop_status("1") == 1
    # A text stop-code is a STOP at status 0 or an ERROR STOP at 1, and the
    # translation does not say which: not compared.
    assert _stop_status("sigmas are undefined") is None


def test_a_flat_adapter_takes_its_character_facts_from_the_original() -> None:
    table = {
        "output_cool": {
            "kind": "subroutine",
            "args": [
                {
                    "name": "filename",
                    "dtype": "str",
                    "intent": "IN",
                    "path": "created",
                    "char_len": "80",
                },
            ],
        },
        "output_cool_flat": {
            "kind": "subroutine",
            "args": [
                {"name": "filename", "dtype": "str", "intent": "IN", "dims": None},
                {"name": "table__n1", "dtype": "int32", "intent": "IN"},
            ],
        },
    }
    filename = _with_character_facts(table)["output_cool_flat"]["args"][0]
    assert filename["path"] == "created" and filename["char_len"] == "80"
    assert "path" not in table["output_cool_flat"]["args"][1]


@pytest.mark.skipif(GFORTRAN is None, reason="needs gfortran")
def test_a_routine_that_stops_on_every_draw_is_compared_on_the_stop(tmp_path: Path) -> None:
    from recast.oracle.f2py import F2pyGoldenOracle
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "handlers_mod.f90").write_text(HANDLERS)
    workspace = tmp_path / "work"
    workspace.mkdir()
    executor = LocalExecutor()
    frontend = FortranFrontend()
    unit = {u.uid: u for u in frontend.discover(root)}["fortran:handlers_mod"]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    assert candidate.deferred == [], candidate.deferred
    config = {"root": root, "fc": GFORTRAN, "trials": 2, "draws": 4}
    ref = F2pyGoldenOracle().materialize(unit, facts, workspace, executor, config)
    assert not (ref.handle.get("ungated") or {}), ref.handle.get("ungated")
    verdict = BitexactVerifier().verify(unit, candidate, ref, workspace, executor, config)
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    stopped = verdict.metrics["stopped_together"]
    assert stopped["error"] == 4
    assert verdict.metrics["subprograms"]["error"]["points"] == 4
    assert "stopped on both sides on every draw, with one status: error (4 draw(s))" in (
        verdict.detail
    )
    # ``errore`` stops only on a positive ierr: whichever way its draws went,
    # it was compared, not refused.
    assert "errore" in verdict.metrics["subprograms"]
    assert not (verdict.metrics.get("ungated") or {})
