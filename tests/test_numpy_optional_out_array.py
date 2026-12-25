"""An optional INTENT(OUT) array the caller passes is the callee's storage.

Found by the replay of MFC's ``s_convert_primitive_to_flux_variables`` (recorded
once plans over an array of a type were): it calls
``s_convert_species_to_mixture_variables_kernel(alpha_k, alpha_rho_k, rho, gamma,
pi_inf, qv, Re_K)``, whose ``Re_K(2)`` is ``optional, intent(out)``. The
translation spells an optional output as the ``want_re_k`` sentinel and bound the
dummy to ``None`` at entry, so the kernel's first ``Re_K = dflt_real`` was
``re_k[...] = ...`` on ``None`` -- a TypeError on every call. The Fortran rule: a
present optional dummy is the actual, an array of the declared shape the body may
define; an absent one is never referenced. So an optional OUT array of declared
shape is allocated at entry when it is wanted and stays ``None`` when not.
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

SOURCE = """\
module kern_mod
  implicit none
contains
  subroutine kern(a, rho, re)
    real(8), intent(in) :: a(2)
    real(8), intent(out) :: rho
    real(8), intent(out), optional :: re(2)
    rho = a(1) + a(2)
    if (present(re)) then
      re = 0.0d0
      re(1) = a(1) / 3.0d0
      re(2) = re(2) + a(2) * 1.1d0
    end if
  end subroutine kern

  subroutine mix(a, rho, s)
    real(8), intent(in) :: a(2)
    real(8), intent(out) :: rho, s
    real(8) :: re(2)
    call kern(a, rho, re)
    s = re(1) + re(2)
    call kern(a, rho)
  end subroutine mix
end module kern_mod
"""


def translated(tmp_path: Path) -> Any:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "kern_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:kern_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        for name in [m for m in sys.modules if m.startswith("kern_mod")]:
            sys.modules.pop(name)
        return importlib.import_module("kern_mod_numpy")
    finally:
        sys.path.remove(str(out))
        for name in [m for m in sys.modules if m.startswith("kern_mod")]:
            sys.modules.pop(name)


def test_a_wanted_optional_out_array_is_storage_and_an_unwanted_one_is_absent(
    tmp_path: Path,
) -> None:
    module = translated(tmp_path)
    a = np.array([0.7, 0.3])
    rho, s = module.mix(a)
    assert rho == 0.7 + 0.3
    assert s == 0.7 / 3.0 + (0.0 + 0.3 * 1.1)
    out = module.kern(a, want_re=True)
    assert np.shape(out[1]) == (2,)
    unwanted = module.kern(a)
    assert unwanted[1] is None
