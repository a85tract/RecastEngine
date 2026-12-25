"""MAXLOC/MINLOC with MASK= locate among the selected elements only.

Duo's ``transform_sigma_lambda_to_omega_representation`` takes the dominant basis
contribution with ``maxloc(v(1:N_i,i,ieq)**2, dim=1, mask=v(1:N_i,i,ieq)**2 .ge. small_)``.
The translation emitted ``np.argmax(v**2, axis=0) + 1`` and dropped the mask, so
``static.rwset`` saw the source read ``small_`` and the target not ("B056:
reads_source_only small_"), and the value differs whenever the mask excludes the
extremum or selects nothing. The rule: the position of the first extremum among the
elements the mask selects, 1-based; 0 where it selects none (along DIM, per line).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SOURCE = """\
module locs
  implicit none
contains
  subroutine pick(n, v, lim, k, j, kk)
    integer, intent(in) :: n
    real(8), intent(in) :: v(n), lim
    integer, intent(out) :: k, j, kk(1)
    k = maxloc(v**2, dim=1, mask=v**2 .ge. lim)
    j = minloc(v, dim=1, mask=v > lim)
    kk = maxloc(v, mask=v < 4.0d0)
  end subroutine pick
end module locs
"""


def _translate(tmp_path: Path):
    from recast.registry import REGISTRY

    root = tmp_path / "staged"
    root.mkdir()
    (root / "locs.f90").write_text(SOURCE)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("locs"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    return unit, candidate


def test_the_mask_is_read(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    from recast.executors.local import LocalExecutor
    from recast.model import Confidence
    from recast.verify.rwset import factory

    unit, candidate = _translate(tmp_path)
    verdict = factory().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence is not Confidence.FAILED, verdict.detail


def test_the_location_is_among_the_selected_elements(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    np = pytest.importorskip("numpy")

    _unit, candidate = _translate(tmp_path)
    work = tmp_path / "work"
    for name, blob in candidate.files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(blob)
    path = next(work.rglob("locs_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("locs_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    v = np.array([3.0, -5.0, 1.0, 4.0])
    k, j, kk = module.pick(4, v, 10.0)
    assert (int(k), int(j)) == (2, 0)  # v**2 >= 10 selects -5 and 4; nothing exceeds 10
    k, j, kk = module.pick(4, v, 0.0)
    assert (int(k), int(j)) == (2, 3)  # the smallest positive is v(3), not v(2)
    k, j, kk = module.pick(4, v, 30.0)
    assert int(k) == 0  # the mask selects nothing
    assert list(np.ravel(kk)) == [1]  # the largest below 4 is v(1)
