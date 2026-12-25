"""A Fortran name that is a Python keyword followed by underscores is its own name.

Duo's ``readinput`` has a local ``lambda_`` beside the component ``poten(i)%lambda``.
``pysafe`` renames the keyword ``lambda`` to ``lambda_`` and left ``lambda_`` as it was,
so the two Fortran names met in one Python spelling, and ``static.rwset``, which strips
the rename back, read the local as ``lambda``: "readinput/B051: reads_source_only
lambda_, reads_target_only lambda" (5/788 blocks, the unit stopped before any gate).
The rule: the rename adds an underscore to a keyword *and* to a keyword followed by
underscores, so ``lambda`` -> ``lambda_`` and ``lambda_`` -> ``lambda__``; reading back
strips exactly one.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

from recast.verify.rwset import Protocol, span_rwset

SOURCE = """\
module keys
  implicit none
contains
  subroutine pick(lambda, lambda_, out)
    real(8), intent(in) :: lambda, lambda_
    real(8), intent(out) :: out
    real(8) :: in_
    in_ = lambda_ * 2.0d0
    out = lambda - in_
  end subroutine pick
end module keys
"""


def test_the_rename_keeps_a_keyword_and_its_underscored_name_apart() -> None:
    from recast.transform.numpy.vocabulary import RESERVED, pysafe

    assert pysafe("lambda") == "lambda_"
    assert pysafe("lambda_") == "lambda__"
    assert pysafe("np") == "np_" and "np" in RESERVED
    assert pysafe("spin_") == "spin_"


def test_reading_back_strips_one_underscore() -> None:
    reads, _ = span_rwset(ast.parse("def f():\n    x = lambda__\n"), 2, 2, Protocol())
    assert reads == {"lambda_"}
    reads, _ = span_rwset(ast.parse("def f():\n    x = lambda_\n"), 2, 2, Protocol())
    assert reads == {"lambda"}
    reads, _ = span_rwset(ast.parse("def f():\n    x = spin_\n"), 2, 2, Protocol())
    assert reads == {"spin_"}


def test_a_translation_with_both_names_passes_the_gate(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.registry import REGISTRY
    from recast.verify.rwset import factory

    root = tmp_path / "staged"
    root.mkdir()
    (root / "keys.f90").write_text(SOURCE)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("keys"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail
    work = tmp_path / "work"
    for name, blob in candidate.files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(blob)
    path = next(work.rglob("keys_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("keys_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    assert module.pick(5.0, 1.5) == 2.0
