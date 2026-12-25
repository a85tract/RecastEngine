"""A present optional OUT array is storage of its declared shape.

MFC's ``s_convert_species_to_mixture_variables_kernel(..., Re_K, G_K, G)`` declares
``real(wp), optional, dimension(2), intent(out) :: Re_K`` and fills both elements when
the caller passes it. The translation spelled every optional OUT array as ``None``
("may not be assigned"), so a call that wanted it raised on the first element store.
The rule: under the ``want_<name>`` sentinel the array is allocated at its declared
extents; absent, it stays ``None``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

VISC = """\
module viscs
  implicit none
contains
  subroutine visc(n, a, re, g)
    integer, intent(in) :: n
    real(8), intent(in) :: a(n)
    real(8), dimension(2), intent(out), optional :: re
    real(8), intent(out), optional :: g
    if (present(re)) then
      re(1) = sum(a)
      re(2) = maxval(a)
    end if
    if (present(g)) g = a(1) - a(n)
  end subroutine visc
end module viscs
"""


def test_a_wanted_optional_out_array_is_allocated_w7b(tmp_path: Path) -> None:
    pytest.importorskip("fparser")
    np = pytest.importorskip("numpy")
    from recast.registry import REGISTRY

    root = tmp_path / "staged"
    root.mkdir()
    (root / "viscs.f90").write_text(VISC)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("viscs"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    work = tmp_path / "work"
    for name, blob in candidate.files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(blob)
    path = next(work.rglob("viscs_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("viscs_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    a = np.array([1.5, 4.0, 2.5])
    re, g = module.visc(3, a, want_re=True)
    assert np.shape(re) == (2,)
    assert list(re) == [8.0, 4.0]
    re, g = module.visc(3, a, want_g=True)
    assert re is None
    assert g == -1.0
