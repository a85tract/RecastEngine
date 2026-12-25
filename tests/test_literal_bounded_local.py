"""A module array declared over literal bounds the body never spells translates.

RRTMG's SW ``cldprop_sw`` reads the cloud tables of ``rrsw_cld``, declared
``extice3(46, 16:29)``, ``fdlice3(46, 16:29)``, ...: bands 16 to 29. The
bound renderer took a literal only as a constant the body had hoisted
(``I_16``), and the body never spells 16, so the block reading them was
deferred (``declared dim literal 16``), and with it the subprogram.
A bound is exact as a Python int: the literal is emitted as written.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")
pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran.frontend import FortranFrontend  # noqa: E402

TABLES = """\
module bands_tab
  implicit none
  real(8) :: tab(4, 16:29)
end module bands_tab
"""

BANDS = """\
module bands_mod
  use bands_tab, only : tab
  implicit none
contains
  subroutine band_sum(lo, hi, total)
    integer, intent(in) :: lo, hi
    real(8), intent(out) :: total
    integer :: ib
    total = 0.0d0
    do ib = lo, hi
      total = total + tab(2, ib) * ib
    end do
  end subroutine band_sum
end module bands_mod
"""


def test_a_local_over_literal_bounds_is_translated_and_indexed_from_its_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "bands_tab.f90").write_text(TABLES)
    (root / "bands_mod.f90").write_text(BANDS)
    frontend = FortranFrontend(default_real="float64")
    unit = {u.uid: u for u in frontend.discover(root)}["fortran:bands_mod"]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    assert candidate.deferred == [], candidate.deferred
    out = tmp_path / "candidate"
    for relative, data in candidate.files.items():
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        (out / relative).write_bytes(data)
    path = next(out.rglob("bands_mod_numpy.py"))
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("bands_mod_numpy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tab = np.asfortranarray(np.arange(56.0).reshape(4, 14, order="F"))  # tab(4, 16:29)
    tables = next(m for n, m in sys.modules.items() if n.endswith("bands_tab_numpy"))
    tables.tab = tab
    want = sum(tab[1, ib - 16] * ib for ib in range(16, 30))
    assert module.band_sum(16, 29) == want
