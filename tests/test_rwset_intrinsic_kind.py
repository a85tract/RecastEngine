"""A KIND= keyword on an intrinsic names a kind, not a value, on every intrinsic.

Duo's ``checkpointbasisrestore`` passes ``size(vibrational_contrfunc, kind=hik)`` to
its memory ledger. The translation spells ``np.size(vibrational_contrfunc)`` -- a kind
has no value in NumPy -- but the frontend's read/write analysis dropped KIND only for the
conversions (``real``, ``int``, ...), so it counted ``hik`` as a read and the block
disagreed ("checkpointbasisrestore/B010: reads_source_only hik"). The rule: ``kind=``
on an intrinsic reference (SIZE, LBOUND, COUNT, LEN, ...) is not dataflow; on a
procedure of the program's own, whose dummy happens to be called ``kind``, it is.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SOURCE = """\
module sizes
  implicit none
  integer, parameter :: hik = 8
contains
  subroutine measure(v, n, m)
    real(8), intent(in) :: v(:, :)
    integer(8), intent(out) :: n
    integer, intent(out) :: m
    n = size(v, kind=hik)
    m = scaled(3, kind=2)
  end subroutine measure

  integer function scaled(x, kind)
    integer, intent(in) :: x, kind
    scaled = x * kind
  end function scaled
end module sizes
"""


def test_a_kind_keyword_on_an_intrinsic_is_not_a_read(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.registry import REGISTRY
    from recast.verify.rwset import factory

    root = tmp_path / "staged"
    root.mkdir()
    (root / "sizes.f90").write_text(SOURCE)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("sizes"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
