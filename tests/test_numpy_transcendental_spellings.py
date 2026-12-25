"""The inverse hyperbolic, gamma and Bessel intrinsics have a spelling.

Phantom's ``cubicsolve_complex`` writes ``asinh(q/sqrtp**3)`` and its
``eos_zerotemp`` ``3*asinh(x)``; the renderer had no entry for ``asinh`` and,
with nothing in scope claiming the name, emitted the call verbatim -- a
candidate that imports and then raises ``NameError: name 'asinh' is not
defined`` at the first draw. Same for ``acosh``, ``atanh``, ``log_gamma`` and
the ``bessel_*`` family. Every intrinsic below now spells through ``math``
or a runtime shim, at scalar and at array rank.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran import constants, interface
from recast.transform.numpy.constants import constants_module
from recast.transform.numpy.modules import Modules
from recast.transform.numpy.subprograms import Subprograms
from recast.transform.profiles import PROFILES

SOURCE = """\
module hyper_mod
  implicit none
  integer, parameter :: dp = kind(1.0d0)
contains
  function f_asinh(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = asinh(x)
  end function f_asinh
  function f_acosh(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = acosh(x)
  end function f_acosh
  function f_atanh(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = atanh(x)
  end function f_atanh
  function f_hyper(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = sinh(x) + cosh(x) + tanh(x)
  end function f_hyper
  function f_erf(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = erf(x) + erfc(x)
  end function f_erf
  function f_gamma(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = gamma(x) + log_gamma(x)
  end function f_gamma
  function f_bessel(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = bessel_j0(x) + bessel_j1(x) + bessel_y0(x) + bessel_y1(x) &
        + bessel_jn(2, x) + bessel_yn(2, x)
  end function f_bessel
  subroutine v_asinh(n, x, y)
    integer, intent(in) :: n
    real(dp), intent(in) :: x(n)
    real(dp), intent(out) :: y(n)
    y = asinh(x) + acosh(x + 2.0_dp) + atanh(x / 4.0_dp) + sinh(x) + cosh(x) + log_gamma(x + 3.0_dp)
  end subroutine v_asinh
end module hyper_mod
"""


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, types.ModuleType]:
    source = tmp_path_factory.mktemp("hyper") / "hyper_mod.f90"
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
    # The rendered module imports its constants module by name; render that
    # one too so ``dp`` binds, and take it back out of ``sys.modules`` after.
    consts = types.ModuleType("constants")
    exec(
        compile(constants_module(constants.extract(source)), "constants.py", "exec"),
        consts.__dict__,
    )
    module = types.ModuleType("hyper_mod_numpy")
    sys.modules["constants"] = consts
    try:
        exec(compile(text, "hyper_mod_numpy.py", "exec"), module.__dict__)
    finally:
        sys.modules.pop("constants", None)
    return text, module


@pytest.mark.parametrize(
    ("name", "spelling"),
    [
        ("f_asinh", "math.asinh("),
        ("f_acosh", "math.acosh("),
        ("f_atanh", "math.atanh("),
        ("f_hyper", "math.sinh("),
        ("f_hyper", "math.cosh("),
        ("f_hyper", "math.tanh("),
        ("f_erf", "math.erf("),
        ("f_erf", "math.erfc("),
        ("f_gamma", "math.gamma("),
        ("f_gamma", "math.lgamma("),
        ("f_bessel", "_f_bessel_j0("),
        ("f_bessel", "_f_bessel_jn(2, "),
        ("f_bessel", "_f_bessel_yn(2, "),
        ("v_asinh", "_f_vasinh("),
        ("v_asinh", "_f_vacosh("),
        ("v_asinh", "_f_vatanh("),
        ("v_asinh", "_f_vsinh("),
        ("v_asinh", "_f_vcosh("),
        ("v_asinh", "_f_vlgamma("),
    ],
)
def test_the_intrinsic_is_spelled_not_copied(
    rendered: tuple[str, types.ModuleType], name: str, spelling: str
) -> None:
    text, _module = rendered
    body = text[text.index(f"def {name}(") :]
    body = body[: body.find("\ndef ", 1)] if "\ndef " in body[1:] else body
    assert spelling in body
    assert "AGENT_QUEUE" not in body


def test_the_scalar_spellings_agree_with_libm(rendered: tuple[str, types.ModuleType]) -> None:
    _text, module = rendered
    x = 0.75
    assert module.f_asinh(x) == math.asinh(x)
    assert module.f_acosh(1.0 + x) == math.acosh(1.0 + x)
    assert module.f_atanh(x) == math.atanh(x)
    assert module.f_hyper(x) == math.sinh(x) + math.cosh(x) + math.tanh(x)
    assert module.f_gamma(1.0 + x) == math.gamma(1.0 + x) + math.lgamma(1.0 + x)


def test_the_array_spellings_run_elementwise(rendered: tuple[str, types.ModuleType]) -> None:
    _text, module = rendered
    x = np.array([0.25, 0.5, 1.0])
    y = module.v_asinh(3, x)
    want = [
        math.asinh(v)
        + math.acosh(v + 2.0)
        + math.atanh(v / 4.0)
        + math.sinh(v)
        + math.cosh(v)
        + math.lgamma(v + 3.0)
        for v in x
    ]
    assert list(y) == want


def test_the_bessel_shims_reach_scipy(rendered: tuple[str, types.ModuleType]) -> None:
    special = pytest.importorskip("scipy.special")
    _text, module = rendered
    x = 1.5
    want = (
        special.j0(x) + special.j1(x) + special.y0(x) + special.y1(x) + special.jv(2, x)
    ) + special.yv(2, x)
    assert module.f_bessel(x) == want


def test_the_source_of_the_probe_is_a_fixture(tmp_path: Path) -> None:
    """The fixture above is what the module-scoped render used; a stray edit
    to ``SOURCE`` that drops a subprogram fails here, by name."""
    for name in ("f_asinh", "f_acosh", "f_atanh", "f_bessel", "v_asinh"):
        assert f"function {name}" in SOURCE or f"subroutine {name}" in SOURCE
