"""A bit intrinsic works in the KIND its operand was declared with.

RRTMG's Mersenne Twister (``mcica_random_numbers.f90``) tempers and twists
``integer(kind=im)`` (4-byte) values: ``ishft(mixbits(u, v), -1_im)`` and
``ieor(x, ishft(x, -18))`` are LOGICAL right shifts of 32 bits. In the
translation a scalar of the kind is a Python int, which has no width, so
``_f_ishft`` shifted a negative one arithmetically and kept its sign: the
replay found twist and temper differing in the sign bit (or more) on 15 to
28 of 50 recorded calls. The emitter now passes the declared width
(``bits=32``) to ``_f_ishft``/``_f_iand``/``_f_ior``/``_f_ieor`` wherever a
declaration with an explicit kind gives it: a dummy, a local, a component,
an element, a function's result, or another bit intrinsic over one. A
default-kind declaration passes none (its width is the compiler's).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")
pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran.frontend import FortranFrontend  # noqa: E402

TWISTER = """\
module twister_mod
  implicit none
  integer, parameter :: im = selected_int_kind(8)
  integer(kind=im), parameter :: UMASK = -2147483647_im - 1_im, LMASK = 2147483647_im
  integer(kind=im), parameter :: MATRIX_A = -1727483681_im
  integer(kind=im), parameter :: TMASKB = -1658038656, TMASKC = -272236544
contains
  function mixbits(u, v)
    integer(kind=im), intent(in) :: u, v
    integer(kind=im) :: mixbits
    mixbits = ior(iand(u, UMASK), iand(v, LMASK))
  end function mixbits
  function twist(u, v)
    integer(kind=im), intent(in) :: u, v
    integer(kind=im) :: twist
    integer(kind=im), parameter, dimension(0:1) :: t_matrix = (/ 0_im, MATRIX_A /)
    twist = ieor(ishft(mixbits(u, v), -1_im), t_matrix(iand(v, 1_im)))
  end function twist
  function temper(y)
    integer(kind=im), intent(in) :: y
    integer(kind=im) :: temper
    integer(kind=im) :: x
    x      = ieor(y, ishft(y, -11))
    x      = ieor(x, iand(ishft(x,  7), TMASKB))
    x      = ieor(x, iand(ishft(x, 15), TMASKC))
    temper = ieor(x, ishft(x, -18))
  end function temper
end module twister_mod
"""


def _translate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, object]:
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "twister_mod.f90").write_text(TWISTER)
    frontend = FortranFrontend(default_real="float64")
    unit = {u.uid: u for u in frontend.discover(root)}["fortran:twister_mod"]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    assert candidate.deferred == [], candidate.deferred
    out = tmp_path / "candidate"
    for relative, data in candidate.files.items():
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        (out / relative).write_bytes(data)
    path = next(out.rglob("twister_mod_numpy.py"))
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("twister_mod_numpy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return path.read_text(), module


def _u32(v: int) -> int:
    return v & 0xFFFFFFFF


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def _twist(u: int, v: int) -> int:
    mix = (_u32(u) & 0x80000000) | (_u32(v) & 0x7FFFFFFF)
    return _s32((mix >> 1) ^ (0x9908B0DF if v & 1 else 0))


def _temper(y: int) -> int:
    x = _u32(y)
    x ^= x >> 11
    x ^= (x << 7) & 0x9D2C5680
    x ^= (x << 15) & 0xEFC60000
    x ^= x >> 18
    return _s32(x)


def test_a_right_shift_of_a_negative_kind_4_scalar_is_logical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, module = _translate(tmp_path, monkeypatch)
    # the width the declarations give, on the dummy, the local and the function result
    assert "_f_ishft(mixbits(u, v), (-1), bits=32)" in text
    assert "bits=32" in text.split("def temper")[1].split("\n    return")[0].splitlines()[-1]
    rng = np.random.default_rng(7)
    pairs = rng.integers(-(2**31), 2**31, size=(500, 2), dtype=np.int64)
    for u, v in pairs.tolist():
        assert module.twist(u, v) == _twist(u, v), (u, v)
        assert module.temper(u) == _temper(u), u
    # the sign bit set: the case the arithmetic shift got wrong
    assert module.twist(-1062651539, 3) == _twist(-1062651539, 3)
    assert module.temper(-1082737560) == _temper(-1082737560)


def test_the_runtime_takes_the_declared_width_for_a_python_int() -> None:
    import math
    import os
    import re
    from typing import Any

    from recast.transform.numpy import runtime

    ns: dict[str, Any] = {"np": np, "math": math, "os": os, "_re": re, "Any": Any}
    exec(runtime.emit(), ns)
    assert ns["_f_ishft"](-1, -1, bits=32) == 2147483647
    assert ns["_f_ishft"](-1, -1) == -1, "no width: unbounded, as before"
    assert ns["_f_ieor"](2**31 - 1, -1, bits=32) == -(2**31)
    assert ns["_f_iand"](2**40 + 5, -1, bits=32) == 5
    assert ns["_f_ior"](2**31, 0, bits=32) == -(2**31)
