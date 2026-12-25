"""``call cpu_time(time)`` reads the host's processor time.

Duo's timer module (timer.f90 L318, ``get_cpu_time``) calls ``cpu_time``
under every ``TimerStart``/``TimerStop``, beside ``system_clock``;
``define_quanta_bookkeeping`` starts a timer, and once the timer's name hash
translated (``test_numpy_boz_data``) its replay stopped at
``deferred: system call 'cpu_time' has no rule``, although nothing it
computes depends on the clock. The rule: CPU_TIME's TIME is INTENT(OUT) and is
assigned "a processor-dependent approximation to the processor time in
seconds" (F2018 16.9.57), so the host's process CPU clock is as much CPU_TIME
as the original's -- two runs of the original differ there as much. The value
is stored at the kind of the argument; a clock value that reaches an output is
still compared, and differs. The read/write check binds TIME as the
INTENT(OUT) it is. ``date_and_time`` keeps its deferral
(``test_numpy_io_deferral``).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

CPU = """\
module cputimer
  implicit none
  integer, parameter :: trk = selected_real_kind(12)
contains
  function get_cpu_time() result(t)
    real(trk) :: t
    call cpu_time(t)
  end function get_cpu_time

  subroutine both(t8, later)
    real(8), intent(out) :: t8, later
    call cpu_time(time=t8)
    call cpu_time(later)
  end subroutine both

  subroutine scaled(n, x, y, elapsed)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: y(n)
    real(8), intent(out) :: elapsed
    real(8) :: t0
    integer :: i
    t0 = get_cpu_time()
    do i = 1, n
      y(i) = 3.0d0 * x(i) + 1.0d0
    end do
    elapsed = get_cpu_time() - t0
  end subroutine scaled
end module cputimer
"""


def _translated(tmp_path: Path, facts_out: list | None = None):
    from recast.registry import REGISTRY

    root = tmp_path / "staged"
    root.mkdir()
    (root / "cputimer.f90").write_text(CPU)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("cputimer"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    work = tmp_path / "work"
    for name, blob in candidate.files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(blob)
    if facts_out is not None:
        facts_out += [unit, work]
    path = next(work.rglob("cputimer_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("cputimer_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return candidate, module


def test_cpu_time_translates_and_reads_the_processor_time(tmp_path: Path) -> None:
    import numpy as np

    candidate, cputimer = _translated(tmp_path)
    deferred = [str(d) for d in getattr(candidate, "deferred", ()) or ()]
    assert not any("cpu_time" in d for d in deferred), deferred

    first = cputimer.get_cpu_time()
    assert isinstance(first, (float, np.float64)) and float(first) >= 0.0
    assert float(cputimer.get_cpu_time()) >= float(first)
    t8, later = cputimer.both()
    assert isinstance(t8, (float, np.float64)) and float(t8) >= 0.0
    assert float(later) >= float(t8)

    x = np.array([0.5, -1.25, 2.0])
    y, elapsed = cputimer.scaled(3, x)
    assert np.array_equal(y, 3.0 * x + 1.0)
    assert float(elapsed) >= 0.0


def test_the_read_write_check_sees_the_time_argument_written(tmp_path: Path) -> None:
    """CPU_TIME's TIME is INTENT(OUT) by the standard: the source side
    writes it, as the translation does -- not an unknown callee's actual
    that the source reads and the target writes."""
    from recast.executors.local import LocalExecutor
    from recast.verify.rwset import ReadWriteSetVerifier

    where: list = []
    candidate, _ = _translated(tmp_path, where)
    unit, work = where
    gate = ReadWriteSetVerifier().check(unit, candidate, work, LocalExecutor(), {})
    assert gate.passed, gate.detail
