"""A module variable a DATA statement initialises starts at those values.

CARMA's ``sulfate_utils`` declares ``real(kind=f) :: dnwtp(46), dnc0(46),
dnc1(46)`` and fills them by ``data dnc0 / 1._f, 1.13185_f, ... /``. The
translated module held ``np.zeros((46,))``: a NumPy callee that read the table
(``sulfate_density``'s ``den2 = dnc0(i) + dnc1(i)*temp_loc``) read zeros
whenever no delegated call had carried the table in from the Fortran -- the
one-at-a-time rows of ``step``, ``microfast``, ``newstate``, ``newstate_calc``
in four sulfate tests. The values are compared with gfortran's, bit for bit.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran import constants, interface
from recast.transform.numpy.modules import Modules
from recast.transform.numpy.subprograms import Subprograms
from recast.transform.profiles import PROFILES

SOURCE = """\
module tables_mod
  implicit none
  integer, parameter :: f = selected_real_kind(12)
  real(kind=f), public :: dnwtp(4), dnc0(4)
  real(kind=f) :: grid(2, 3)
  real(kind=f) :: single(2)
  integer :: counts(5)
  real(kind=f) :: scale
  logical :: ready
  data dnwtp / 0._f, 1._f, 5._f, 10._f /
  data dnc0 / 1._f, 1.13185_f, -0.000435022_f, 1.2e-3_f /
  data grid / 1.5_f, 2.5_f, 3.5_f, 4.5_f, 5.5_f, 6.5_f /
  data single / 0.1, 0.3 /
  data counts / 3*7, -2, 4 /
  data scale, ready / 0.25d0, .true. /
contains
  subroutine show()
    write (*, '(z16.16)') dnwtp, dnc0, grid, single, scale
    write (*, '(i0)') counts
    write (*, '(l1)') ready
  end subroutine show
end module tables_mod
"""

DRIVER = """\
program main
  use tables_mod
  call show()
end program main
"""


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "tables_mod.f90"
    path.write_text(SOURCE)
    return path


@pytest.fixture(scope="module")
def state(source: Path) -> dict[str, object]:
    """The module-state lines of the translation, executed."""
    renderer = Modules(
        subprograms=Subprograms(
            record=interface.extract(source, kind_assumptions={"f": "float64"}),
            constants=constants.extract(source),
            profile=PROFILES["ifx"],
        )
    )
    body, _ = renderer.body(renderer._subprogram_nodes(source), renderer.module_data(source))
    namespace: dict[str, object] = {"np": np}
    for line in body:
        if line.startswith("def "):
            break
        if line and not line.startswith((" ", "#")):
            exec(line, namespace)
    return namespace


def test_a_data_table_is_its_values_not_zeros(state: dict[str, object]) -> None:
    dnc0 = np.asarray(state["dnc0"])
    assert dnc0.dtype == np.float64
    assert dnc0.tolist() == [1.0, 1.13185, -0.000435022, 1.2e-3]
    assert np.asarray(state["dnwtp"]).tolist() == [0.0, 1.0, 5.0, 10.0]


def test_a_rank_two_table_fills_in_array_element_order(state: dict[str, object]) -> None:
    grid = np.asarray(state["grid"])
    assert grid.shape == (2, 3)
    assert grid[:, 0].tolist() == [1.5, 2.5] and grid[1, 2] == 6.5


def test_repeat_counts_scalars_and_logicals(state: dict[str, object]) -> None:
    assert np.asarray(state["counts"]).tolist() == [7, 7, 7, -2, 4]
    assert state["scale"] == 0.25
    assert state["ready"] is True


def test_a_default_real_literal_is_single_in_a_double_table(state: dict[str, object]) -> None:
    """``data single / 0.1, 0.3 /`` into real(8): the binary32 0.1, widened."""
    assert np.asarray(state["single"]).tolist() == [
        float(np.float32("0.1")),
        float(np.float32("0.3")),
    ]


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_values_are_gfortrans_bit_for_bit(
    source: Path, state: dict[str, object], tmp_path: Path
) -> None:
    driver = tmp_path / "main.f90"
    driver.write_text(DRIVER)
    exe = tmp_path / "main"
    subprocess.run(
        ["gfortran", "-O0", "-J", str(tmp_path), str(source), str(driver), "-o", str(exe)],
        check=True,
    )
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.split()
    reals = [
        *np.asarray(state["dnwtp"]).ravel(order="F"),
        *np.asarray(state["dnc0"]).ravel(order="F"),
        *np.asarray(state["grid"]).ravel(order="F"),
        *np.asarray(state["single"]).ravel(order="F"),
        state["scale"],
    ]
    hexed = [f"{np.float64(v).view(np.uint64):016X}" for v in reals]
    assert out[: len(hexed)] == hexed
    assert out[len(hexed) : len(hexed) + 5] == [str(c) for c in np.asarray(state["counts"])]
    assert out[-1] == "T"
