"""Whole-module translations of the Fortran shapes the component-library
survey stopped on, each run through the emitted Python.

Each fixture is the smallest module that reproduces one survey failure line;
the test says what the rule is and checks the numbers the emitted code
returns, not only the text it emits.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

import numpy as np

from recast.fortran.frontend import FortranFrontend
from recast.model import Candidate
from recast.transform.numpy.translate import NumpyTranslation


def translate(tmp_path: Path, module: str, source: str) -> Candidate:
    (tmp_path / f"{module}.f90").write_text(source)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == f"fortran:{module}")
    facts = frontend.analyze(unit, tmp_path)
    return NumpyTranslation().apply(unit, facts, {"root": tmp_path})


def rwset_agrees(tmp_path: Path, module: str, candidate: Candidate) -> None:
    """The read/write-set gate over the candidate: every block agreeing.

    The gate compares what each block reads and writes on the two sides, so
    a rule that spells a value by reading a name the Fortran does not read
    (``.reshape(icb.shape)``) fails here before it fails anywhere else.
    """
    from recast.executors.local import LocalExecutor
    from recast.verify.rwset import ReadWriteSetVerifier

    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == f"fortran:{module}")
    verdict = ReadWriteSetVerifier().check(unit, candidate, tmp_path, LocalExecutor(), {})
    assert verdict.confidence.value == "sampled", verdict.metrics.get("failures")
    assert verdict.metrics["blocks_matched"] == verdict.metrics["blocks_checked"]


@contextmanager
def imported(tmp_path: Path, module: str, candidate: Candidate) -> Iterator[Any]:
    """The candidate's ``<module>_numpy`` imported from a scratch directory."""
    out = tmp_path / "emitted"
    out.mkdir(exist_ok=True)
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        yield importlib.import_module(f"{module}_numpy")
    finally:
        sys.path.remove(str(out))
        for name in list(sys.modules):
            if name.startswith(module):
                sys.modules.pop(name, None)


# -- B1: DATA for a rank-N array --------------------------------------------

RANK_N_DATA = """\
module data2_mod
  implicit none
  integer, parameter :: nb = 3
contains
  subroutine lookup(ib, ig, iout, rout)
    integer, intent(in) :: ib, ig
    integer, intent(out) :: iout
    real(8), intent(out) :: rout
    integer :: icb(nb, 0:2)
    real(8) :: tab(2, 0:2)
    data icb /1, 2, 3, 4, 5, 6, 7, 8, 9/
    data tab /1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0, 6.0d0/
    iout = icb(ib, ig)
    rout = tab(ib, ig)
  end subroutine lookup
end module data2_mod
"""


def test_a_rank_n_data_table_reads_back_in_fortran_element_order(tmp_path: Path) -> None:
    """RRTMG's rrtmg_lw_cldprop: ``data icb /48 values/`` for
    ``icb(nbndlw, 0:2)`` came out ``icb[:] = np.array([...])`` and raised
    ``could not broadcast (48,) into (16, 3)`` on the first call. DATA fills
    in array element order -- column-major -- so the values are laid out at
    translation into the nested literal NumPy reads, ``icb(ib, ig)`` reads
    the number Fortran reads, 0-based dimension included, and the block
    reads no name the DATA does not (the read/write gate agrees)."""
    candidate = translate(tmp_path, "data2_mod", RANK_N_DATA)
    assert candidate.deferred == []
    text = candidate.files[Path("data2_mod_numpy.py")].decode()
    # nb is a parameter, not a literal: its extent is what 9 values over 3 columns leave.
    assert (
        "icb[...] = np.array([[1, I_4, I_7], [2, I_5, I_8], [I_3, I_6, I_9]], dtype=np.int32)"
        in text
    )
    assert (
        "tab[...] = np.array([[1.0, F_3P0E0, F_5P0E0], [F_2P0E0, F_4P0E0, F_6P0E0]], "
        "dtype=np.float64)" in text
    )
    rwset_agrees(tmp_path, "data2_mod", candidate)
    with imported(tmp_path, "data2_mod", candidate) as module:
        # Column-major: icb(1,0)=1, icb(2,0)=2, icb(3,0)=3, icb(1,1)=4, ...
        # and tab(1,0)=1, tab(2,0)=2, tab(1,1)=3, tab(2,1)=4, tab(1,2)=5, tab(2,2)=6.
        assert module.lookup(2, 0) == (2, 2.0)
        assert module.lookup(1, 1) == (4, 3.0)
        assert module.lookup(2, 1) == (5, 4.0)
        assert module.lookup(1, 2) == (7, 5.0)
        assert module.lookup(2, 2) == (8, 6.0)


# -- B2: a second module in the file, with a generic over RESULT() functions --

TWO_MODULES = """\
module first_mod
  implicit none
contains
  function twice(x) result(y)
    integer, intent(in) :: x
    integer :: y
    y = 2 * x
  end function twice
end module first_mod

module gen_mod
  implicit none
  interface make
    module procedure make_s, make_v
  end interface make
  public :: make, use_it
contains
  function make_s(seed) result(new)
    integer, intent(in) :: seed
    integer :: new
    new = seed + 1
  end function make_s
  function make_v(seed) result(new)
    integer, dimension(:), intent(in) :: seed
    integer :: new
    new = seed(1) + 2
  end function make_v
  subroutine use_it(a, v, r)
    integer, intent(in) :: a
    integer, intent(in) :: v(3)
    integer, intent(out) :: r
    r = make(a) + make(v)
  end subroutine use_it
end module gen_mod
"""


def test_the_second_module_of_a_file_translates_from_its_own_parse_nodes(tmp_path: Path) -> None:
    """RRTMG's mcica_random_numbers.f90 holds MersenneTwister and then
    mcica_random_numbers, whose generic ``initializeRandomNumberStream`` is
    over two ``result()`` functions. Translating the second module raised
    ``subprogram 'initializerandomnumberstream_s' has an interface record
    but no parse node``: the record was the second module's, the nodes the
    first's. The nodes come from the program unit the record names, and the
    generic resolves over its RESULT-named specifics."""
    candidate = translate(tmp_path, "gen_mod", TWO_MODULES)
    assert candidate.deferred == []
    text = candidate.files[Path("gen_mod_numpy.py")].decode()
    assert "def make_s(seed):" in text and "def make_v(seed):" in text
    assert "def twice(" not in text
    rwset_agrees(tmp_path, "gen_mod", candidate)
    with imported(tmp_path, "gen_mod", candidate) as module:
        assert module.use_it(3, np.array([10, 0, 0], dtype=np.int32)) == 16


# -- B3: a FORMAT with i4.4, and MERGE by keyword -----------------------------

FORMAT_AND_MERGE = """\
module cosp_bits
  implicit none
contains
  subroutine fmt_it(n, r)
    integer, intent(in) :: n
    real(8), intent(out) :: r
    character(len=10) :: ftn09
    write(ftn09, 11) n
11  format('ftn09.', i4.4)
    r = 1.0d0
  end subroutine fmt_it
  subroutine merge_it(a, b, m, n, r, s, rr)
    real(8), intent(in) :: a, b
    logical, intent(in) :: m
    integer, intent(in) :: n
    integer, intent(out) :: r
    real(8), intent(out) :: s
    real(8), intent(inout) :: rr(n)
    r = int(merge(1, 0, mask=(a > 0.0d0) .and. m))
    s = merge(a, b, m)
    rr = merge(tsource=rr, fsource=0.0d0, mask=rr > 0.0d0)
  end subroutine merge_it
end module cosp_bits
"""


def test_a_format_with_a_width_and_minimum_digits_translates_its_write(tmp_path: Path) -> None:
    """COSP's icarus: ``format('ftn09.', i4.4)``. fparser hangs the *class*
    ``Int_Literal_Constant`` under the ``Data_Edit_Desc``, and the statement
    scan iterated its ``children`` property: ``TypeError: 'property' object
    is not iterable``, the whole module lost. The FORMAT itself is
    declarative; the internal WRITE that names its label takes its
    specification (the body's FORMAT statements, by label: it was a deferred
    block before), and the whole module translates and runs."""
    candidate = translate(tmp_path, "cosp_bits", FORMAT_AND_MERGE)
    assert candidate.deferred == []
    text = candidate.files[Path("cosp_bits_numpy.py")].decode()
    assert "pass  # FORMAT statement (declarative)" in text
    assert """_f_fmt_write("('ftn09.', I4.4)", n)""" in text
    with imported(tmp_path, "cosp_bits", candidate) as module:
        assert module._f_fmt_write("('ftn09.', I4.4)", 42) == "ftn09.0042"
        assert module.merge_it(2.0, 3.0, True, 2, np.array([1.0, -1.0]))[0] == 1


def test_merge_takes_its_arguments_by_keyword_as_well_as_by_position(tmp_path: Path) -> None:
    """COSP's mod_cosp: ``merge(1, 0, mask = ...)`` came out ``if
    (mask=(...))`` -- an emitted file that did not parse. A keyword names
    the dummy it stands for: ``tsource``, ``fsource``, ``mask``, in any
    order and mixed with positionals; and a keyword's value ranks like a
    positional one, so a merge whose only array is its mask is an array
    merge."""
    candidate = translate(tmp_path, "cosp_bits", FORMAT_AND_MERGE)
    text = candidate.files[Path("cosp_bits_numpy.py")].decode()
    assert "r = _f_int(((1) if ((((a > 0.0)) and m)) else (0)))" in text
    assert "s = ((a) if (m) else (b))" in text
    assert "rr[...] = np.where((rr > 0.0), rr, 0.0)" in text
    assert "mask=" not in text
    rwset_agrees(tmp_path, "cosp_bits", candidate)
    with imported(tmp_path, "cosp_bits", candidate) as module:
        r, s, rr = module.merge_it(2.0, 3.0, True, 3, np.array([1.0, -1.0, 2.0]))
        assert (r, s) == (1, 2.0) and rr.tolist() == [1.0, 0.0, 2.0]
        r, s, _ = module.merge_it(2.0, 3.0, False, 3, np.array([1.0, -1.0, 2.0]))
        assert (r, s) == (0, 3.0)


# -- B4: cmplx(x, y [, kind]) ---------------------------------------------------

TWO_PART_CMPLX = """\
module mie_mod
  implicit none
  integer, parameter :: f = selected_real_kind(15)
contains
  subroutine parts(x, y, i, z1, z2, zk)
    real(f), intent(in) :: x, y
    integer, intent(in) :: i
    complex(f), intent(out) :: z1, z2, zk
    z1 = cmplx(x, -y, kind=f)
    z2 = cmplx(i, y, f)
    zk = cmplx(x, y)
  end subroutine parts
  subroutine placed(n, xs, ys, zs)
    integer, intent(in) :: n
    real(f), intent(in) :: xs(n), ys(n)
    complex(f), intent(out) :: zs(n)
    zs = cmplx(xs, ys, kind=f)
  end subroutine placed
end module mie_mod
"""


def test_the_two_part_cmplx_is_the_complex_at_its_kind(tmp_path: Path) -> None:
    """CARMA's Mie kernels (``xi = cmplx(apsi, -chi, kind=f)``, 30 blocks)
    and COSP's optics: the two-part form was refused outright. It is the
    complex whose parts are the two arguments at the kind -- spelled as the
    constants folder spells a two-part literal for scalars, and placed part
    by part over arrays so a signed zero survives. Without a kind the parts
    round to the default (single) complex, as the compiler rounds them, and
    the value widens on assignment as it does in Fortran."""
    candidate = translate(tmp_path, "mie_mod", TWO_PART_CMPLX)
    assert candidate.deferred == []
    text = candidate.files[Path("mie_mod_numpy.py")].decode()
    assert "z1 = np.complex128(complex(x, (-y)))" in text
    assert "z2 = np.complex128(complex(i, y))" in text
    assert "zk = np.complex64(complex(x, y))" in text
    assert "zs[...] = _f_cmplx(xs, ys, np.complex128)" in text
    rwset_agrees(tmp_path, "mie_mod", candidate)
    with imported(tmp_path, "mie_mod", candidate) as module:
        z1, z2, zk = module.parts(1.5, 0.1, 3)
        assert z1 == 1.5 - 0.1j and z1.dtype == np.complex128
        assert z2 == 3 + 0.1j and z2.dtype == np.complex128
        assert zk.dtype == np.complex64 and zk.real == np.float32(1.5)
        assert zk.imag == np.float32(0.1) and float(zk.imag) != 0.1
        zs = module.placed(2, np.array([1.0, np.inf]), np.array([-0.0, 2.0]))
        assert zs.dtype == np.complex128 and zs.tolist() == [1.0 - 0.0j, complex(np.inf, 2.0)]
        assert np.signbit(zs[0].imag)


# -- B5: reductions with dim= and mask= -----------------------------------------

MASKED_REDUCTIONS = """\
module modis_bits
  implicit none
contains
  subroutine reduce_it(n, k, a, m, s1, s2, c1, mx, mn, p, nn, sp)
    integer, intent(in) :: n, k
    real(8), intent(in) :: a(n, k)
    logical, intent(in) :: m(n, k)
    real(8), intent(out) :: s1(n), s2, mx(n), mn, p, sp
    integer, intent(out) :: c1(n), nn
    s1 = sum(a, mask=m, dim=2)
    s2 = sum(a, mask=m)
    c1 = count(m, dim=2)
    mx = maxval(a, dim=2, mask=m)
    mn = minval(a, mask=m)
    p = product(a, mask=m)
    nn = size(a, dim=2)
    sp = sum(a, m)
  end subroutine reduce_it
end module modis_bits
"""


def test_reductions_take_dim_and_mask_by_keyword(tmp_path: Path) -> None:
    """COSP's modis_simulator: ``sum(optical_thickness, mask = cloudMask,
    dim = 2)`` and ``count(cloudMask, dim = 2)``, four blocks refused with
    ``sum with a dim= or mask= keyword``. ``dim = d`` is ``axis = d - 1`` on
    the same Fortran-ordered view; ``mask`` replaces the unselected elements
    by the operation's identity ahead of the same ordered fold, so element
    order is kept, and MAXVAL/MINVAL answer -HUGE/+HUGE where a row selects
    nothing, as Fortran does. ``sum(a, m)`` with a logical second positional
    is the SUM(ARRAY, MASK) form."""
    candidate = translate(tmp_path, "modis_bits", MASKED_REDUCTIONS)
    assert candidate.deferred == []
    text = candidate.files[Path("modis_bits_numpy.py")].decode()
    assert "s1[...] = _f_vsum(np.where(m, a, 0), axis=(2) - 1)" in text
    assert "s2 = _f_vsum(np.where(m, a, 0))" in text
    assert "c1[...] = np.count_nonzero(m, axis=(2) - 1)" in text
    assert "mx[...] = _f_maxval(a, m, axis=(2) - 1)" in text
    assert "mn = _f_minval(a, m)" in text
    assert "p = np.prod(np.where(m, a, 1))" in text
    assert "nn = np.size(a, axis=(2) - 1)" in text
    assert "sp = _f_vsum(np.where(m, a, 0))" in text
    rwset_agrees(tmp_path, "modis_bits", candidate)
    with imported(tmp_path, "modis_bits", candidate) as module:
        a = np.asfortranarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        m = np.asfortranarray([[True, False, True], [False, False, False]])
        s1, s2, c1, mx, mn, p, nn, sp = module.reduce_it(2, 3, a, m)
        assert s1.tolist() == [4.0, 0.0] and s2 == 4.0 and sp == 4.0
        assert c1.tolist() == [2, 0] and nn == 3
        assert mx.tolist() == [3.0, -np.finfo(np.float64).max]
        assert mn == 1.0 and p == 3.0
