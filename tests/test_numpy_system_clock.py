"""``call system_clock(count, count_rate, count_max)`` reads the host's clock.

Duo's timer module (timer.f90 L299, ``get_real_time``) calls ``system_clock``
under every ``TimerStart``/``TimerStop``; ``define_quanta_bookkeeping`` starts a
timer when ``iverbose >= 4``, which the benchmark sets, and its replay stopped at
``deferred: system call 'system_clock' has no rule``, although nothing it computes
depends on the clock. The rule: SYSTEM_CLOCK's values are the processor's (F2018
16.9.186: ``count`` a processor-dependent clock, ``count_rate`` its ticks per
second, ``count_max`` its largest value), so the translation reads the host's
monotonic clock at a rate fixed per kind -- two runs of the original differ there
as much. A clock value that reaches an output is still compared, and differs. The
read/write check binds its three arguments as the INTENT(OUT) they are.
``cpu_time`` and ``date_and_time`` keep their deferral (``test_numpy_io_deferral``).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

CLOCK = """\
module clock
  implicit none
  integer, parameter :: ik = selected_int_kind(8)
  integer, parameter :: hik = selected_int_kind(16)
contains
  function real_time() result(t)
    real(8) :: t
    integer :: count, count_rate, count_max
    call system_clock(count, count_rate, count_max)
    t = real(count, 8) / count_rate
  end function real_time

  subroutine ticks(c, r, m, c8, r8)
    integer(ik), intent(out) :: c, r, m
    integer(hik), intent(out) :: c8
    real(8), intent(out) :: r8
    call system_clock(count_rate=r, count_max=m, count=c)
    call system_clock(c8)
    call system_clock(count_rate=r8)
  end subroutine ticks

  subroutine scaled(n, x, y, elapsed)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: y(n)
    real(8), intent(out) :: elapsed
    real(8) :: t0
    integer :: i
    t0 = real_time()
    do i = 1, n
      y(i) = 3.0d0 * x(i) + 1.0d0
    end do
    elapsed = real_time() - t0
  end subroutine scaled
end module clock
"""


def _translated(tmp_path: Path, facts_out: list | None = None):
    from recast.registry import REGISTRY

    root = tmp_path / "staged"
    root.mkdir()
    (root / "clock.f90").write_text(CLOCK)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("clock"))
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
    path = next(work.rglob("clock_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("clock_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return candidate, module


def test_system_clock_translates_and_reads_a_monotonic_clock(tmp_path: Path) -> None:
    import numpy as np

    candidate, clock = _translated(tmp_path)
    deferred = [str(d) for d in getattr(candidate, "deferred", ()) or ()]
    assert not any("system_clock" in d for d in deferred), deferred

    c, r, m, c8, r8 = clock.ticks()
    assert int(r) > 0 and int(m) == np.iinfo(np.int32).max
    assert 0 <= int(c) <= int(m)
    assert int(c8) >= 0 and float(r8) > 0
    first = clock.real_time()
    assert clock.real_time() >= first

    x = np.array([0.5, -1.25, 2.0])
    y, elapsed = clock.scaled(3, x)
    assert np.array_equal(y, 3.0 * x + 1.0)
    assert elapsed >= 0.0


def test_the_read_write_check_sees_the_clock_arguments_written(tmp_path: Path) -> None:
    """SYSTEM_CLOCK's arguments are INTENT(OUT) by the standard: the source
    side writes them, as the translation does. Read as an unknown callee's
    actuals instead, Duo's timer unit failed ``1/131 blocks disagree:
    get_real_time/B001`` (``reads_source_only: count, count_max, count_rate``,
    ``writes_target_only`` the same)."""
    from recast.executors.local import LocalExecutor
    from recast.verify.rwset import ReadWriteSetVerifier

    where: list = []
    candidate, _ = _translated(tmp_path, where)
    unit, work = where
    gate = ReadWriteSetVerifier().check(unit, candidate, work, LocalExecutor(), {})
    assert gate.passed, gate.detail
