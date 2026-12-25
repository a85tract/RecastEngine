"""An intrinsic call inside a declared extent is spelled as the intrinsic.

CVMix's ``cvmix_coeffs_kpp_low`` declares its boundary-layer work arrays
``dimension(nint(kOBL_depth))``, ``kOBL_depth`` a real dummy. The bound
renderer read ``nint`` as a plain name and emitted ``np.zeros((nint(kobl_depth),),
...)``: a candidate that imports and then raises ``NameError: name 'nint' is
not defined`` at its first call. A bound may call the integer-valued elemental
intrinsics (NINT, INT, CEILING, FLOOR, ABS, MOD, MODULO, DIM, SIGN, MAX, MIN);
each is spelled as the body spells it (``_f_nint``), so ``nint(2.5)`` sizes
three elements, not two.
"""

from __future__ import annotations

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
module extent_mod
  implicit none
  integer, parameter :: dp = kind(1.0d0)
contains
  subroutine by_nint(depth, n, total)
    real(dp), intent(in) :: depth
    integer, intent(out) :: n
    real(dp), intent(out) :: total
    real(dp), dimension(nint(depth)) :: work
    integer :: k
    do k = 1, size(work)
      work(k) = real(k, dp)
    end do
    n = size(work)
    total = sum(work)
  end subroutine by_nint
  subroutine by_ceiling(depth, m, n)
    real(dp), intent(in) :: depth
    integer, intent(in) :: m
    integer, intent(out) :: n
    real(dp) :: work(ceiling(depth) + mod(m, 3), max(1, int(depth)))
    work = 0.0_dp
    n = size(work)
  end subroutine by_ceiling
end module extent_mod
"""


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, types.ModuleType]:
    source = tmp_path_factory.mktemp("extent") / "extent_mod.f90"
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
    module = types.ModuleType("extent_mod_numpy")
    sys.modules["constants"] = consts
    try:
        exec(compile(text, "extent_mod_numpy.py", "exec"), module.__dict__)
    finally:
        sys.modules.pop("constants", None)
    return text, module


def test_nint_in_a_bound_is_the_intrinsic(rendered: tuple[str, types.ModuleType]) -> None:
    text, module = rendered
    assert "_f_nint(depth)" in text
    assert "(nint(" not in text
    # NINT rounds half away from zero: 2.5 sizes three elements.
    n, total = module.by_nint(np.float64(2.5))
    assert int(n) == 3
    assert float(total) == 6.0
    n, total = module.by_nint(np.float64(4.4))
    assert int(n) == 4
    assert float(total) == 10.0


def test_ceiling_mod_int_in_bounds(rendered: tuple[str, types.ModuleType]) -> None:
    text, module = rendered
    assert "_f_ceiling(depth)" in text
    assert "_f_mod(m, I_3)" in text
    assert "_f_int(depth)" in text
    # (ceiling(2.2) + mod(5, 3)) * max(1, int(2.2)) = (3 + 2) * 2
    assert int(module.by_ceiling(np.float64(2.2), np.int32(5))) == 10
    # (ceiling(0.5) + mod(3, 3)) * max(1, int(0.5)) = 1 * 1
    assert int(module.by_ceiling(np.float64(0.5), np.int32(3))) == 1
