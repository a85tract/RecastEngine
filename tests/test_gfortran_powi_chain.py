"""A literal integer power rounds the way gfortran's *optimising* build does.

QE's ``glyp`` (``rhom13**5``) and ``cpbe2d`` (``t**6``, ``t**9``) replayed on
the recorded benchmark inputs one to forty ULP off a ``-O3`` build, and the
f2py reference (``-O1``) disagreed the same way under the survey's draws.
gfortran's frontend expands only ``x**2`` and ``x**(-1)`` itself; every other
literal exponent goes to ``__builtin_powi``, which GCC's middle end expands
through its ``powi_table`` (``x**5 = x**2 * x**3``, ``x**6 = x**3 * x**3``)
whenever it optimises at all. The engine wrote the LSB-first chain of
libgcc's ``__powidf2`` (``x**5 = x * (x**2)**2``), which is what only ``-O0``
runs -- one to three ULP away on ordinary values.

The rule: a literal integer power is the power-tree product GCC's table
gives, at every optimising level; a *runtime* integer exponent stays libgcc's
LSB-first chain (``_f_powi``), because that is the call the binary makes
either way.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.transform.numpy import runtime
from recast.transform.numpy.expressions import POWI_TABLE, expand_power

SAMPLES = (0.0111108641, 1.1999021, 3.7, 0.37295074725, 123.456, 0.9876543)
EXPONENTS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, -1, -2, -3, -5)


def gcc_chain(x: float, n: int) -> float:
    """``powi_as_mults`` (tree-ssa-math-opts.cc), transcribed."""
    cache = {1: x}

    def power(k: int) -> float:
        if k not in cache:
            cache[k] = power(k - POWI_TABLE[k]) * power(POWI_TABLE[k])
        return cache[k]

    result = power(abs(n))
    return 1.0 / result if n < 0 else result


def lsb_chain(x: float, n: int) -> float:
    """libgcc's ``__powidf2``, transcribed."""
    remaining, result, square = abs(n), 1.0, x
    while remaining:
        if remaining & 1:
            result = result * square
        remaining >>= 1
        square = square * square
    return 1.0 / result if n < 0 else result


@pytest.mark.parametrize("exponent", EXPONENTS)
def test_the_expansion_is_the_power_tree_chain(exponent: int) -> None:
    for x in SAMPLES:
        assert eval(expand_power("x", exponent), {"x": x}) == gcc_chain(x, exponent)


def test_the_two_chains_differ_from_the_fifth_power_up() -> None:
    """The difference this exists for, on the exponents QE's kernels use."""
    for exponent in (5, 6, 9):
        assert any(gcc_chain(x, exponent) != lsb_chain(x, exponent) for x in SAMPLES)
    for exponent in (2, 3, 4):
        assert all(gcc_chain(x, exponent) == lsb_chain(x, exponent) for x in SAMPLES)


def test_a_runtime_exponent_keeps_the_libgcc_chain() -> None:
    """``x**(j-1)`` compiles to a ``__powidf2`` call at every level."""
    for exponent in EXPONENTS:
        for x in SAMPLES:
            assert runtime._f_powi(x, exponent) == lsb_chain(x, exponent)


def test_the_factors_are_shared_not_repeated() -> None:
    assert expand_power("x", 6) == "((x * (x * x)) * (x * (x * x)))"
    assert expand_power("x", 5) == "((x * x) * (x * (x * x)))"
    assert expand_power("x", -3) == "(1.0 / (x * (x * x)))"
    assert expand_power("x", 2) == "(x * x)"


PROGRAM = """\
program powers
  implicit none
  integer, parameter :: dp = kind(1.d0)
  real(dp) :: x({count})
  integer :: i
  x = [{values}]
  do i = 1, {count}
    write(*,'({width}(z16.16,1x))') {terms}
  end do
end program powers
"""


def bits(value: float) -> str:
    return struct.pack(">d", value).hex().upper()


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
@pytest.mark.parametrize("level", ["-O1", "-O2", "-O3"])
def test_gfortran_takes_the_power_tree_at_every_optimising_level(
    tmp_path: Path, level: str
) -> None:
    exponents = [e for e in EXPONENTS if e > 0] + [-3]
    source = PROGRAM.format(
        count=len(SAMPLES),
        values=", ".join(f"{v!r}_dp" for v in SAMPLES),
        width=len(exponents),
        terms=", ".join(f"x(i)**({e})" for e in exponents),
    )
    (tmp_path / "powers.f90").write_text(source)
    subprocess.run(
        ["gfortran", level, "-o", "powers", "powers.f90"],
        check=True,
        cwd=tmp_path,
        capture_output=True,
    )
    out = subprocess.run(
        [str(tmp_path / "powers")], check=True, cwd=tmp_path, capture_output=True, text=True
    ).stdout
    rows = [line.split() for line in out.splitlines() if line.strip()]
    for x, row in zip(SAMPLES, rows, strict=True):
        for exponent, word in zip(exponents, row, strict=True):
            assert bits(eval(expand_power("x", exponent), {"x": x})) == word, (x, exponent, level)


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_only_an_unoptimised_build_takes_the_libgcc_chain(tmp_path: Path) -> None:
    """Why the profile assumes an optimising reference: ``-O0`` is the one
    level whose chain the expansion does not match, and neither the engine's
    own oracle (``-O1``) nor any project's release build uses it."""
    exponents = [5, 6, 9]
    source = PROGRAM.format(
        count=len(SAMPLES),
        values=", ".join(f"{v!r}_dp" for v in SAMPLES),
        width=len(exponents),
        terms=", ".join(f"x(i)**({e})" for e in exponents),
    )
    (tmp_path / "powers.f90").write_text(source)
    subprocess.run(
        ["gfortran", "-O0", "-o", "powers", "powers.f90"],
        check=True,
        cwd=tmp_path,
        capture_output=True,
    )
    out = subprocess.run(
        [str(tmp_path / "powers")], check=True, cwd=tmp_path, capture_output=True, text=True
    ).stdout
    rows = [line.split() for line in out.splitlines() if line.strip()]
    for x, row in zip(SAMPLES, rows, strict=True):
        for exponent, word in zip(exponents, row, strict=True):
            assert bits(lsb_chain(x, exponent)) == word, (x, exponent)
