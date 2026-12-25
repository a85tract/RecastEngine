"""A use-associated character variable is an internal file on both sides of the gate.

Duo's ``print_fileds_in_omega_representation`` builds its formats with
``write(my_fmt, '(A,I0,A)') '(f18.8,', Nomega_states, '(es22.8))'``, where ``my_fmt``
is ``accuracy``'s. The translation (whose declaration lookup reaches use-associated
state) assigns ``my_fmt`` and reads ``Nomega_states``; the frontend's read/write
analysis knew only the unit's own character declarations, read the statement as a log,
and the block disagreed ("B002: reads_target_only nomega_states, writes_target_only
my_fmt"). The rule: the two sides decide "internal unit" from the same declaration --
the nearest one, use-associated state included.
"""

from __future__ import annotations

from pathlib import Path

import pytest

FMTS = """\
module fmts
  implicit none
  character(len=80) :: my_fmt
end module fmts
"""

PRINTS = """\
module prints
  use fmts
  implicit none
contains
  subroutine show(n, x)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    write(my_fmt, '(A,I0,A)') '(', n, '(es22.8))'
    write(*, my_fmt) x
  end subroutine show
end module prints
"""


def test_a_write_to_a_use_associated_character_passes_the_gate(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.registry import REGISTRY
    from recast.verify.rwset import factory

    root = tmp_path / "staged"
    root.mkdir()
    (root / "fmts.f90").write_text(FMTS)
    (root / "prints.f90").write_text(PRINTS)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("prints"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
