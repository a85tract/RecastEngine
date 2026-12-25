"""A CHARACTER literal with a doubled delimiter is the delimiter once.

Duo's ``symmetryinitialize`` labels Cs(M)'s representations ``(/'A''','A"'/)``:
A' and A". The translation rendered an expression's literal as the text
between the delimiters as written, so ``'A'''`` became the three characters
``A''`` (a module initialiser already undid the escape,
``modules._character_literal``). Delegated in situ, the label the Fortran
reads back was ``A''`` where the original holds ``A'``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

SOURCE = """\
module quotes
  implicit none
contains
  subroutine labels(a, b, c, d)
    character(len=4), intent(out) :: a, b, c, d
    a = 'A'''
    b = "A""B"
    c = 'A"'
    d = "it's"
  end subroutine labels

end module quotes
"""


def _translated(tmp_path: Path):
    from recast.registry import REGISTRY

    root = tmp_path / "staged"
    root.mkdir()
    (root / "quotes.f90").write_text(SOURCE)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("quotes"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    work = tmp_path / "work"
    for name, blob in candidate.files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(blob)
    path = next(work.rglob("quotes_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("quotes_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def test_a_doubled_delimiter_is_one(tmp_path: Path) -> None:
    quotes = _translated(tmp_path)
    a, b, c, d = (str(x).rstrip() for x in quotes.labels())
    assert (a, b, c, d) == ("A'", 'A"B', 'A"', "it's")
