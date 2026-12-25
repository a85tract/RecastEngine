"""A DO nest's indices are written by the DO statements, not read, on both sides of the gate.

Duo's ``brot_omega_create`` counts ``NBrot_omega = NBrot_omega + 1`` over ``do i = 1,N_i;
do j = 1,N_i`` and never reads ``i`` or ``j``. The nest is emitted as a lane nest
(``recast.transform.numpy.lanes``), which holds each index's value before the nest,
``_ln2_pre_i = i``, to restore it where the iteration space is empty; the gate counted
that load as a read of ``i`` the Fortran does not make, and diatom_module stopped at
static.rwset ("brot_omega_create/B003: reads_target_only i, j"). The rule: holding a
variable into scaffolding under its own name (``_ln<k>_pre_x = x``) is the emitted
code keeping a value, not a read of the source's; a lane nest's accumulator is still
read, because the body reads it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SOURCE = """\
module counts
  implicit none
contains
  subroutine count_pairs(n, k, s)
    integer, intent(in) :: n
    integer, intent(out) :: k
    real(8), intent(out) :: s
    integer :: i, j
    k = 0
    s = 0
    do i = 1, n
      do j = 1, n
        k = k + 1
        s = s + 0.5d0
      end do
    end do
  end subroutine count_pairs
end module counts
"""


def test_a_lane_nest_index_hold_is_not_a_read(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.registry import REGISTRY
    from recast.verify.rwset import factory

    root = tmp_path / "staged"
    root.mkdir()
    (root / "counts.f90").write_text(SOURCE)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("counts"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    emitted = b"".join(candidate.files.values()).decode()
    assert "_pre_i = i" in emitted, "the nest is no longer a lane nest: the fixture tests nothing"
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
