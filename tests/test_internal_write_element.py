"""An element of a character array is an internal file: a WRITE to it assigns it.

Duo's ``add_diagonal_spinspin`` writes its debug line with ``write(printout(ilevel),
'(A,F15.3,A)') "SS=", hmat_elem/sc, "; "``. The translator took only a character
*variable* as an internal unit, so the element was read as an external unit and the
statement became a log ``pass``; ``static.rwset`` said so ("add_diagonal_spinspin/B001:
writes_source_only printout") and the unit stopped before any gate. The rule: a unit
that is a character array element with scalar subscripts is one internal record, and
the WRITE assigns that element.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SOURCE = """\
module notes
  implicit none
contains
  subroutine note(k, v, lines)
    integer, intent(in) :: k
    real(8), intent(in) :: v
    character(len=20), intent(inout) :: lines(:)
    write(lines(k), '(A,F8.3,A)') "v=", v, ";"
  end subroutine note
end module notes
"""


def _translate(tmp_path: Path):
    from recast.registry import REGISTRY

    root = tmp_path / "staged"
    root.mkdir()
    (root / "notes.f90").write_text(SOURCE)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("notes"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    return unit, candidate


def test_a_write_to_an_array_element_passes_the_gate(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.verify.rwset import factory

    unit, candidate = _translate(tmp_path)
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail


def test_the_write_assigns_the_element(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    np = pytest.importorskip("numpy")

    _unit, candidate = _translate(tmp_path)
    work = tmp_path / "work"
    for name, blob in candidate.files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(blob)
    path = next(work.rglob("notes_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("notes_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    lines = np.array(["a", "b", "c"], dtype=object)
    out = module.note(2, 1.25, lines)
    assert str(out[0]).rstrip() == "a"
    assert str(out[1]).rstrip() == "v=   1.250;"
    assert str(out[2]).rstrip() == "c"
