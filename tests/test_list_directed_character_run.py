"""gfortran writes no separator between two adjacent CHARACTER items of a
list-directed WRITE (DELIM='NONE').

CISM's ``point_diag`` (glimmer_utils) heads each dump with ``write(iulog,*)
trim(field_string), ': i, j, rank =', ipt, jpt, rpt``: gfortran prints
`` usrf (m): i, j, rank =          12          12           0``. The
runtime's ``_f_list_write`` gave every character item its leading blank, so
the delegated ``glissade_velo_higher_solve`` printed ``usrf (m) : i, j, ...``
and halfar-HO-t0 with it alone compared ``run.log`` DIFFERENT at line 14,
``out.nc`` and the CISM log identical (job 33417066).

The records below are gfortran 14's (``write(*,*)`` of the same items); the
test compiles and runs the program too where a gfortran is on the PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="needs recast-engine[translate]")

import numpy as np

from recast.transform.numpy.runtime import _f_list_write

PROGRAM = """\
program ld
  character(len=12) :: s = 'usrf (m)'
  integer :: i = 12
  real(8) :: x = 0.5d0
  logical :: t = .true.
  write(*,*) trim(s), ': i, j, rank =', i, i, 0
  write(*,*) 'a', 'b', 'c'
  write(*,*) 'a', i, 'b', 'c', x, 'd', t, 'e', 'f'
  write(*,*) i, 'x'
  write(*,*) t, 'y', 'z'
  write(*,*) ' '
  write(*,*) '', 'q'
end program ld
"""

TWELVE = np.int32(12)
CASES = [
    (
        ("usrf (m)", ": i, j, rank =", TWELVE, TWELVE, np.int32(0)),
        " usrf (m): i, j, rank =          12          12           0",
    ),
    (("a", "b", "c"), " abc"),
    (
        ("a", TWELVE, "b", "c", 0.5, "d", True, "e", "f"),
        " a          12 bc  0.50000000000000000      d T ef",
    ),
    ((TWELVE, "x"), "          12 x"),
    ((True, "y", "z"), " T yz"),
    ((" ",), "  "),
    (("", "q"), " q"),
]


def test_adjacent_character_items_take_no_separator() -> None:
    # before: " usrf (m) : i, j, rank =", " a b c", " T y z", "  q"
    assert [_f_list_write(*items) for items, _ in CASES] == [record for _, record in CASES]


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="no gfortran on the PATH")
def test_the_records_are_gfortrans(tmp_path: Path) -> None:
    source = tmp_path / "ld.f90"
    source.write_text(PROGRAM)
    subprocess.run(["gfortran", str(source), "-o", str(tmp_path / "ld")], check=True)
    out = subprocess.run([str(tmp_path / "ld")], check=True, capture_output=True, text=True)
    assert out.stdout.splitlines() == [record for _, record in CASES]
