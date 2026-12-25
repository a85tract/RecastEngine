"""A goto ladder deeper than Python's block limit does not sink its module.

NJOY's heatr ``nheat`` jumps forward to twenty labels of one statement list,
so its regions nest twenty ``try`` blocks inside the ``while`` of a backward
one; CPython refuses more than twenty statically nested blocks, and
``heatm_numpy.py`` did not import (``too many statically nested blocks``):
none of the nine kernels the benchmark recorded beside it was compared. The
region budget counted regions, not the blocks they open. A subprogram the
interpreter refuses for nesting is rendered with fewer regions, and the
sequence the regions no longer cover is one flat goto dispatch (three blocks
deep for any number of labels): the module imports and the ladder is
translated whole.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran.frontend import FortranFrontend  # noqa: E402
from recast.transform.numpy.translate import NumpyTranslation  # noqa: E402

LABELS = range(101, 124)


def source(labels: range) -> str:
    jumps = "\n".join(f"    if (n == {at - 100}) goto {at}" for at in labels)
    landings = "\n".join(f"{at} s = s + {at - 100}" for at in labels)
    return f"""\
module ladder_mod
  implicit none
contains
  subroutine ladder(n, s)
    integer, intent(in) :: n
    integer, intent(out) :: s
    integer :: i
    s = 0
    do i = 1, 2
      if (n == -i) goto {labels[-1]}
    end do
{jumps}
    s = 1000
{landings}
  end subroutine ladder

  subroutine twice(x, y)
    real(8), intent(in) :: x
    real(8), intent(out) :: y
    y = 2 * x
  end subroutine twice
end module ladder_mod
"""


def translated(tmp_path: Path, labels: range) -> tuple[Any, Any]:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "ladder_mod.f90").write_text(source(labels))
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:ladder_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        for name in [m for m in sys.modules if m.startswith("ladder_mod")]:
            sys.modules.pop(name)
        return importlib.import_module("ladder_mod_numpy"), candidate
    finally:
        sys.path.remove(str(out))
        for name in [m for m in sys.modules if m.startswith("ladder_mod")]:
            sys.modules.pop(name)


def expected(n: int, labels: range) -> int:
    """The ladder's answer: every landing from the one ``n`` picks on."""
    if n < 0:
        return labels[-1] - 100
    top = len(labels)
    return (1000 if n == 0 or n > top else 0) + sum(
        at - 100 for at in labels if at - 100 >= (n if 1 <= n <= top else 1)
    )


def test_the_module_imports_and_its_other_kernels_run(tmp_path: Path) -> None:
    module, candidate = translated(tmp_path, LABELS)
    assert module.twice(np.float64(1.25)) == 2.5
    # Past the nesting limit the ladder is a flat dispatch, not a deferral.
    assert not candidate.deferred, candidate.deferred
    for n in range(-2, len(LABELS) + 2):
        assert module.ladder(n) == expected(n, LABELS), n


def test_a_ladder_within_the_limit_is_translated_whole(tmp_path: Path) -> None:
    labels = range(101, 106)
    module, candidate = translated(tmp_path, labels)
    assert not candidate.deferred, candidate.deferred
    for n in range(-2, 7):
        assert module.ladder(n) == expected(n, labels)
