"""What ``differential.bitexact`` does when the candidate *defers* on a draw.

Since the transform defers an I/O statement in place (the construct around it
is translated; the statement itself is ``_f_deferred(...)``, which raises
``_FDeferred`` on the path that reaches it), a subprogram whose own blocks are
all mechanical can still reach a deferral at run time: the deferred statement
is inside a construct of its own, or in a companion it calls. The static skip
(``judged`` in the gate) cannot see that; the call can.

The survey line: Phantom's ``write_options_cooling`` (mechanical; it calls
``write_inopt`` from ``infile_utils``, whose ``write(..., iostat=)`` is
deferred) -- "1 subprogram(s) could not be compared: write_options_cooling:
candidate raised: _FDeferred: write with IOSTAT= control" -- failed eleven
units whose every numerical point compared bit-exact.

The rule: a deferral -- the emitted runtime's ``_FDeferred``, or a
``NotImplementedError`` raised by an ``AGENT_QUEUE`` block -- reports the
subprogram deferred by name, like the static skip, and does not fail a unit
whose other subprograms compared. Any other exception (``NameError``,
``TypeError``, a ``NotImplementedError`` from inside a library) is still a
comparison that failed; and a unit whose every subprogram deferred is still
"zero numerical points were compared; that is not a pass".
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("numpy", reason="needs recast-engine[translate]")

import numpy as np

from recast.executors.local import LocalExecutor
from recast.model import Candidate, Confidence, OracleRef, Unit
from recast.verify.bitexact import BitexactVerifier

GFORTRAN = shutil.which("gfortran")
MESON = importlib.util.find_spec("mesonbuild") is not None


# --- the gate's rule, over an emitted module spelled by hand -----------------


def _signature(name: str) -> dict[str, Any]:
    return {
        "kind": "function",
        "result": "y",
        "result_dtype": "float64",
        "args": [{"name": "x", "intent": "IN", "dtype": "float64"}],
    }


BODY = """\


class _FDeferred(RuntimeError):
    \"\"\"The emitted runtime's in-place deferral (inlined into every module).\"\"\"


def _f_deferred(reason, *reads):
    raise _FDeferred(reason)


def probe(x):
    return x * 2.0


def writer(x):
    \"\"\"An I/O statement deferred in place inside a construct it reaches.\"\"\"
    y = 0.0
    if y == 0.0:
        _f_deferred('write with IOSTAT= control')
    return y


def queued(x):
    \"\"\"A whole block on the queue, reached through a call.\"\"\"
    return _queued_body(x)


def _queued_body(x):
    # B001 <- L3-L3 AGENT_QUEUE: write with IOSTAT= control
    raise NotImplementedError('write with IOSTAT= control')  # B001


def broken(x):
    \"\"\"Not the queue: a NotImplementedError raised under no marker.\"\"\"
    raise NotImplementedError('no rule for this')
"""


def module(names: list[str]) -> str:
    """The module above, declaring (and so putting under the gate) ``names``."""
    table = ", ".join(f"{name!r}: {_signature(name)!r}" for name in names)
    return f"_SIGNATURES = {{{table}}}\n{BODY}"


def judge(tmp_path: Path, wrappers: dict[str, str], **config: Any) -> Any:
    """Run the gate over the module above against a Python reference that
    answers every subprogram (so that a deferral is never the reference's)."""

    def twice(x: Any) -> Any:
        return x * 2.0

    truth = SimpleNamespace(w_probe=twice, w_writer=twice, w_queued=twice, w_broken=twice)
    candidate = Candidate(
        unit="deferral:m",
        transform="test.deferral",
        files={Path("m_numpy.py"): module(sorted(wrappers)).encode()},
    )
    oracle = OracleRef(
        unit="deferral:m",
        oracle="test.python-truth",
        key="k",
        handle={"module": truth, "wrappers": wrappers},
    )
    return BitexactVerifier().verify(
        Unit(uid="deferral:m", kind="subprogram"),
        candidate,
        oracle,
        tmp_path,
        LocalExecutor(),
        {"trials": 2, **config},
    )


def test_a_deferral_reports_the_subprogram_deferred_and_the_rest_compares(
    tmp_path: Path,
) -> None:
    verdict = judge(tmp_path, {"probe": "w_probe", "writer": "w_writer", "queued": "w_queued"})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
    assert verdict.metrics["points"] > 0
    assert verdict.metrics["bit_exact"] == verdict.metrics["points"]
    assert verdict.metrics["deferred"] == {
        "writer": "write with IOSTAT= control",
        "queued": "write with IOSTAT= control",
    }
    assert "could not be compared" not in verdict.detail
    # The verdict text still names what was not compared, with the reason.
    assert (
        "2 subprogram(s) deferred at run time, not compared: "
        "queued (write with IOSTAT= control), writer (write with IOSTAT= control)"
    ) in verdict.detail
    # Not a silence either: the deferred ones were attempted, so they are
    # neither "never compared" nor points.
    assert verdict.metrics["uncovered"] == []
    assert set(verdict.metrics["subprograms"]) == {"probe", "writer", "queued"}


def test_an_ordinary_exception_is_still_a_comparison_that_failed(tmp_path: Path) -> None:
    verdict = judge(tmp_path, {"probe": "w_probe", "broken": "w_broken"})
    assert verdict.confidence is Confidence.FAILED
    assert "1 subprogram(s) could not be compared: broken: candidate raised: " in verdict.detail
    assert "NotImplementedError: no rule for this" in verdict.detail
    assert "deferred" not in verdict.metrics


def test_a_unit_whose_every_subprogram_deferred_is_not_a_pass(tmp_path: Path) -> None:
    verdict = judge(tmp_path, {"writer": "w_writer"})
    assert verdict.confidence is Confidence.FAILED
    assert "zero numerical points were compared" in verdict.detail
    assert verdict.metrics["deferred"] == {"writer": "write with IOSTAT= control"}
    assert "deferred at run time, not compared: writer" in verdict.detail


# --- the survey's shape, through the transform and the f2py reference --------

OPTIONS = """\
module opts_mod
  implicit none
  real(8), public :: gamma = 1.4d0
contains
  subroutine scale_density(n, rho, out)
    integer, intent(in) :: n
    real(8), intent(in) :: rho(n)
    real(8), intent(out) :: out(n)
    integer :: i
    do i = 1, n
      out(i) = rho(i) * gamma
    end do
  end subroutine scale_density

  ! Only writes, with IOSTAT: its one block is deferred whole, and the
  ! static skip leaves it out of the gate.
  subroutine write_options(iunit, ierr)
    integer, intent(in) :: iunit
    integer, intent(out) :: ierr
    write(iunit, "(a,es12.4)", iostat=ierr) 'gamma = ', gamma
  end subroutine write_options

  ! The write is inside a construct: deferred in place, the routine is
  ! translated and the gate calls it -- and reaches the deferral.
  subroutine write_options_guarded(iunit, ierr)
    integer, intent(in) :: iunit
    integer, intent(out) :: ierr
    ierr = 0
    if (ierr == 0) then
      write(iunit, "(a,es12.4)", iostat=ierr) 'gamma = ', gamma
    end if
  end subroutine write_options_guarded

  ! Mechanical itself; the deferred block is one call away (Phantom's
  ! write_options_cooling calling infile_utils' write_inopt).
  subroutine report(iunit, x, y, ierr)
    integer, intent(in) :: iunit
    real(8), intent(in) :: x
    real(8), intent(out) :: y
    integer, intent(out) :: ierr
    y = x * gamma
    call write_options(iunit, ierr)
  end subroutine report
end module opts_mod
"""


@pytest.mark.skipif(
    GFORTRAN is None or not MESON,
    reason="needs a Fortran compiler and the meson backend (recast-engine[verify])",
)
def test_a_module_with_one_numerical_routine_and_one_writer_passes_the_gate(
    tmp_path: Path,
) -> None:
    pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
    from recast.fortran.frontend import FortranFrontend
    from recast.oracle.f2py import F2pyGoldenOracle
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "opts_mod.f90").write_text(OPTIONS)
    workspace = tmp_path / "work"
    workspace.mkdir()
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:opts_mod")
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    # Both writers are on the queue (the in-place one as its block, with the
    # construct kept), so the static skip leaves them out; ``report`` is not
    # on it at all, and only the call tells the gate.
    assert {entry.split("/", 1)[0] for entry in candidate.deferred} == {
        "write_options",
        "write_options_guarded",
    }
    config = {"root": root, "fc": GFORTRAN, "trials": 3, "dims": {"n": 5}}
    executor = LocalExecutor()
    oracle = F2pyGoldenOracle()
    ref = oracle.materialize(unit, facts, workspace, executor, config)
    verdict = BitexactVerifier().verify(unit, candidate, ref, workspace, executor, config)
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
    assert verdict.metrics["points"] > 0
    assert verdict.metrics["bit_exact"] == verdict.metrics["points"]
    assert verdict.metrics["deferred"] == {"report": "write with IOSTAT= control"}
    assert (
        "1 subprogram(s) deferred at run time, not compared: report (write with IOSTAT= control)"
        in (verdict.detail)
    )
    assert "could not be compared" not in verdict.detail
    assert set(verdict.metrics["skipped"]) >= {"write_options", "write_options_guarded"}
    assert np.isfinite(verdict.metrics["max_rel"])
