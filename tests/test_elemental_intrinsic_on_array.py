"""An elemental intrinsic applied to an array expression is applied element by element.

CVMix's ``cvmix_init_bkgnd_bryanlewis_low`` writes the Bryan-Lewis profile as
``tdiff = bl1 + (bl2/cvmix_PI)*atan(bl3*(zw - bl4))``, ``zw`` an array dummy.
ATAN had a scalar spelling only, and the array branch fell back to it:
``math.atan(bl3 * (zw - bl4))``, a candidate that raises ``TypeError: only
0-dimensional arrays can be converted to Python scalars`` at its first call.
The same fallback put NINT, INT, MOD and DIM of an array through shims that
take one number (``_f_nint`` of an array truncated it; ``_f_mod`` raised).

Each now has an array spelling: the transcendental ones through libm, one
element at a time (``math.atan``, as the Fortran's ``atan`` call is; NumPy's
ufuncs may take a SIMD path an ULP off), NINT rounding half away from zero,
INT truncating, MOD as C ``fmod`` (gfortran's), DIM as ``x - y`` where ``x >
y`` and zero elsewhere. Every element is compared with the scalar spelling's
value, bit for bit.
"""

from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran import constants, interface
from recast.transform.numpy.constants import constants_module
from recast.transform.numpy.modules import Modules
from recast.transform.numpy.subprograms import Subprograms
from recast.transform.profiles import PROFILES

SOURCE = """\
module elem_mod
  implicit none
  integer, parameter :: dp = kind(1.0d0)
contains
  subroutine profile(n, zw, bl1, bl2, bl3, bl4, tdiff)
    integer, intent(in) :: n
    real(dp), intent(in) :: zw(n), bl1, bl2, bl3, bl4
    real(dp), intent(out) :: tdiff(n)
    real(dp), parameter :: pi = 3.14159265358979323846_dp
    tdiff = bl1 + (bl2 / pi) * atan(bl3 * (zw - bl4))
  end subroutine profile
  subroutine trig(n, x, y, r)
    integer, intent(in) :: n
    real(dp), intent(in) :: x(n), y(n)
    real(dp), intent(out) :: r(n)
    r = asin(x / 2.0_dp) + acos(x / 3.0_dp) + tan(x) + atan2(y, x)
  end subroutine trig
  subroutine counts(n, x, y, k, j, m, d)
    integer, intent(in) :: n
    real(dp), intent(in) :: x(n), y(n)
    integer, intent(out) :: k(n), j(n)
    real(dp), intent(out) :: m(n), d(n)
    k = nint(x)
    j = int(x)
    m = mod(x, y)
    d = dim(x, y)
  end subroutine counts
end module elem_mod
"""


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, types.ModuleType]:
    source = tmp_path_factory.mktemp("elem") / "elem_mod.f90"
    source.write_text(SOURCE)
    renderer = Modules(
        subprograms=Subprograms(
            record=interface.extract(source),
            constants=constants.extract(source),
            profile=PROFILES["gfortran"],
        ),
        companion_imports=(),
    )
    text, _report = renderer.render(source)
    consts = types.ModuleType("constants")
    exec(
        compile(constants_module(constants.extract(source)), "constants.py", "exec"),
        consts.__dict__,
    )
    module = types.ModuleType("elem_mod_numpy")
    sys.modules["constants"] = consts
    try:
        exec(compile(text, "elem_mod_numpy.py", "exec"), module.__dict__)
    finally:
        sys.modules.pop("constants", None)
    return text, module


def _bits(a: np.ndarray) -> list[int]:
    return [int(v) for v in np.asarray(a, dtype=np.float64).view(np.uint64)]


def test_atan_of_an_array_expression(rendered: tuple[str, types.ModuleType]) -> None:
    text, module = rendered
    assert "math.atan(" not in text.split("def profile", 1)[1].split("def trig", 1)[0]
    zw = np.array([0.0, 25.0, 1000.0, 2500.0, 4000.0])
    bl1, bl2, bl3, bl4 = 8.0e-5, 1.05e-4, 4.5e-3, 2500.0
    got = np.asarray(module.profile(np.int32(5), zw, bl1, bl2, bl3, bl4))
    pi = 3.14159265358979323846
    want = np.array([bl1 + (bl2 / pi) * math.atan(bl3 * (z - bl4)) for z in zw])
    assert _bits(got) == _bits(want)


def test_inverse_trig_and_atan2_of_arrays(rendered: tuple[str, types.ModuleType]) -> None:
    _text, module = rendered
    x = np.array([0.25, -0.5, 1.5, 2.0])
    y = np.array([1.0, -2.0, 0.0, -0.0])
    got = np.asarray(module.trig(np.int32(4), x, y))
    want = np.array(
        [
            math.asin(a / 2.0) + math.acos(a / 3.0) + math.tan(a) + math.atan2(b, a)
            for a, b in zip(x, y, strict=False)
        ]
    )
    assert _bits(got) == _bits(want)


def test_nint_int_mod_dim_of_arrays(rendered: tuple[str, types.ModuleType]) -> None:
    _text, module = rendered
    x = np.array([2.5, -2.5, 0.49999999999999994, -7.25, 3.0])
    y = np.array([2.0, 2.0, 1.0, 3.0, 4.0])
    k, j, m, d = (np.asarray(o) for o in module.counts(np.int32(5), x, y))
    assert [int(v) for v in k] == [3, -3, 0, -7, 3]
    assert [int(v) for v in j] == [2, -2, 0, -7, 3]
    assert _bits(m) == _bits(np.array([math.fmod(a, b) for a, b in zip(x, y, strict=False)]))
    assert _bits(d) == _bits(np.array([0.5, 0.0, 0.0, 0.0, 0.0]))
