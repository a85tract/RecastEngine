"""A DO loop whose step is zero at run time ends the process, on both sides.

The standard says the step of a DO loop shall not be zero; a program that
reaches one is not conforming, and gfortran -- which counts the trips by
dividing by the step -- ends the process on SIGFPE there. RAMSES's
``cmp_table`` loops ``do i_n = myid, nbin_n, ncpu`` over two module
variables its MPI setup fills; with the module unset both are zero, the
reference traps and the translation raised Python's ``range() arg 3 must
not be zero``, which the gate read as the translation failing on inputs the
reference took (``set_table: candidate raised: ValueError``). The
translation ends the way the processor does -- a stop at the status of a
process a SIGFPE ended -- and the gate, with the reference in its own
process, asks it the same draw and finds it ended the same way.
"""

from __future__ import annotations

import shutil
import signal
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.executors.local import LocalExecutor
from recast.fortran.frontend import FortranFrontend
from recast.model import Confidence
from recast.verify.bitexact import BitexactVerifier

GFORTRAN = shutil.which("gfortran")

STRIDED = """\
module strided_mod
  implicit none
contains
  subroutine sum_stride(n, first, stride, x, total)
    integer, intent(in) :: n, first, stride
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: total
    integer :: i
    total = 0
    do i = first, n, stride
      total = total + x(i)
    end do
  end subroutine sum_stride
end module strided_mod
"""


def _translate(tmp_path: Path) -> tuple[Path, object, object, object]:
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "strided_mod.f90").write_text(STRIDED)
    frontend = FortranFrontend()
    unit = {u.uid: u for u in frontend.discover(root)}["fortran:strided_mod"]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    assert candidate.deferred == [], candidate.deferred
    return root, unit, facts, candidate


def _load(candidate: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    import importlib.util

    out = tmp_path / "candidate"
    for relative, data in candidate.files.items():  # type: ignore[attr-defined]
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        (out / relative).write_bytes(data)
    path = next(out.rglob("strided_mod_numpy.py"))
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("strided_mod_numpy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_zero_step_stops_the_translation_at_the_status_a_sigfpe_ends_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    _root, _unit, _facts, candidate = _translate(tmp_path)
    module = _load(candidate, tmp_path, monkeypatch)
    x = np.arange(1.0, 7.0)
    # A step taken at run time runs either way, as before.
    assert module.sum_stride(6, 1, 2, x) == 1.0 + 3.0 + 5.0
    assert module.sum_stride(6, 5, 1, x) == 5.0 + 6.0
    assert module.sum_stride(6, 6, -2, x) == 6.0  # one trip: 6 down to 6
    assert module.sum_stride(6, 4, -1, x) == 0.0  # none: 4 down to 6
    with pytest.raises(SystemExit) as stopped:
        module.sum_stride(6, 1, 0, x)
    assert stopped.value.code == -int(signal.SIGFPE)


@pytest.mark.skipif(GFORTRAN is None, reason="needs gfortran")
def test_a_zero_step_is_compared_as_a_trap_on_both_sides(tmp_path: Path) -> None:
    from recast.oracle.f2py import F2pyGoldenOracle

    root, unit, facts, candidate = _translate(tmp_path)
    workspace = tmp_path / "work"
    workspace.mkdir()
    executor = LocalExecutor()
    config = {
        "root": root,
        "fc": GFORTRAN,
        "trials": 2,
        "draws": 4,
        "dims": {"n": 6},
        "ranges": {"first": [1, 1], "stride": [0, 0]},
    }
    ref = F2pyGoldenOracle().materialize(unit, facts, workspace, executor, config)
    verdict = BitexactVerifier().verify(unit, candidate, ref, workspace, executor, config)
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    assert verdict.metrics["stopped_together"]["sum_stride"] == 4
    assert "stopped on both sides on every draw, with one status: sum_stride" in verdict.detail
