"""The numeric-model inquiries beyond ``epsilon``/``huge``/``tiny``.

NJOY's mathm spells SLATEC's d1mach as ``two**(-digits(one))``; the emitter
did not know ``digits`` and wrote ``digits[one - 1]``, a subscript of an
array no module defines (``NameError: name 'digits'`` on erfc and csevl in
the wave-4 replay). ``digits``, ``maxexponent``, ``minexponent``, ``range``
and ``precision`` are inquiries about the argument's kind, answered from its
dtype at run time and folded in a constant expression.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran import constants, interface  # noqa: E402
from recast.fortran._parse import f03, parse, walk  # noqa: E402
from recast.transform.numpy import runtime  # noqa: E402
from recast.transform.numpy.subprograms import Subprograms  # noqa: E402
from recast.transform.profiles import PROFILES  # noqa: E402

SOURCE = """\
module machine_mod
  implicit none
  integer, parameter :: kr = selected_real_kind(12)
  real(kr), parameter :: one = 1
  real(kr), parameter :: two = 2
contains
  subroutine d1mach(x, n, eps, sqeps, p, r, me, mi, d)
    real(kr), intent(in) :: x
    integer, intent(in) :: n
    real(kr), intent(out) :: eps, sqeps
    integer, intent(out) :: p, r, me, mi, d
    eps = two**(-digits(one))
    sqeps = sqrt(two**(1 - digits(one)))
    p = precision(x)
    r = range(x) + range(n)
    me = maxexponent(x)
    mi = minexponent(x)
    d = digits(n)
  end subroutine d1mach
end module machine_mod
"""


def node_of(path: Path, name: str) -> Any:
    return next(
        sub
        for sub in walk(parse(path), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == name
    )


def lowered(tmp_path: Path) -> str:
    path = tmp_path / "machine_mod.f90"
    path.write_text(SOURCE)
    made = Subprograms(
        record=interface.extract(path, kind_assumptions={}),
        constants=constants.extract(path),
        profile=PROFILES["gfortran"],
        patches={},
        intrinsics={},
        poison_undefined=False,
        poison_integers=False,
    ).render(node_of(path, "d1mach"), "d1mach")[0]
    return "\n".join(made)


def test_digits_is_an_inquiry_not_a_subscript(tmp_path: Path) -> None:
    text = lowered(tmp_path)
    assert "digits[" not in text
    assert "_f_powi(TWO, ((-_f_digits(ONE, 'float64'))))" in text
    assert "_f_sqrt(_f_powi(TWO, ((1 - _f_digits(ONE, 'float64')))))" in text
    assert "_f_precision(x, 'float64')" in text
    assert "(_f_range(x, 'float64') + _f_range(n, 'int32'))" in text
    assert "_f_maxexponent(x, 'float64')" in text
    assert "_f_minexponent(x, 'float64')" in text
    assert "_f_digits(n, 'int32')" in text


def test_the_inquiries_answer_for_the_argument_kind() -> None:
    assert runtime._f_digits(1.0) == 53
    assert runtime._f_digits(np.float64(1)) == 53
    assert runtime._f_digits(np.float32(1)) == 24
    assert runtime._f_digits(np.zeros(3, dtype=np.float32)) == 24
    assert runtime._f_digits(np.int32(1)) == 31
    assert runtime._f_digits(np.int64(1)) == 63
    assert runtime._f_digits(7) == 31
    assert runtime._f_precision(1.0) == 15
    assert runtime._f_precision(np.float32(1)) == 6
    assert runtime._f_range(1.0) == 307
    assert runtime._f_range(np.float32(1)) == 37
    assert runtime._f_range(np.int32(1)) == 9
    assert runtime._f_range(np.int64(1)) == 18
    assert runtime._f_maxexponent(1.0) == 1024
    assert runtime._f_minexponent(1.0) == -1021
    assert runtime._f_maxexponent(np.float32(1)) == 128
    assert runtime._f_minexponent(np.float32(1)) == -125
    assert runtime._f_epsilon(np.float32(1)) == np.finfo(np.float32).eps
    assert runtime._f_huge(np.int64(1)) == np.iinfo(np.int64).max
    assert runtime._f_tiny(1.0) == np.finfo(np.float64).tiny


def test_d1mach_is_the_machine_epsilon() -> None:
    """What the SLATEC spelling is for: ``two**(-digits(one))`` is
    ``epsilon(one)`` exactly, and the square-root line is d1mach(4)'s."""
    two, one = np.float64(2.0), np.float64(1.0)
    assert runtime._f_powi(two, -runtime._f_digits(one)) * 2 == np.finfo(np.float64).eps
