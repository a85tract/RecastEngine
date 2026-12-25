"""The reference wrapper passes a character dummy the callee defines as itself.

``trim(x)`` is an expression. It is the right actual for an IN path dummy --
the wrapper's dummy is ``character(len=128)`` and the callee's ``len=*``,
so TRIM restores the length the caller chose -- and the wrong one for a
dummy the callee assigns: gfortran refuses ``call download_datafile(url,
dir, filename, trim(filepath), ierr)`` with "Non-variable expression in
variable definition context", and the unit lost its reference (Phantom's
``datautils``). An OUT, INOUT or intent-less character dummy gets the
variable itself.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran.interface import extract
from recast.oracle.f2py import wrappers_for

GFORTRAN = shutil.which("gfortran")

SOURCE = """\
module fetch_mod
  implicit none
contains
  !> the path the file was put at comes back: an OUT path dummy
  subroutine fetch_file(url, filename, filepath, ierr)
    character(len=*), intent(in) :: url, filename
    character(len=*), intent(out) :: filepath
    integer, intent(out) :: ierr
    integer :: u
    filepath = trim(filename)
    open(newunit=u, file=trim(filepath), status='replace', action='write', iostat=ierr)
    if (ierr == 0) then
      write(u, '(a)') trim(url)
      close(u)
    end if
  end subroutine fetch_file

  !> a path the caller may leave blank and the callee then fills: INOUT
  subroutine default_path(filepath, x)
    character(len=*), intent(inout) :: filepath
    real(kind=8), intent(in) :: x
    integer :: u
    if (len_trim(filepath) == 0) filepath = 'default.dat'
    open(newunit=u, file=trim(filepath), status='replace', action='write')
    write(u, *) x
    close(u)
  end subroutine default_path

  !> an IN path keeps its TRIM: the callee sees the caller's own length
  subroutine save_named(filename, x)
    character(len=*), intent(in) :: filename
    real(kind=8), intent(in) :: x
    integer :: u
    open(newunit=u, file=trim(filename), status='replace', action='write')
    write(u, *) x
    close(u)
  end subroutine save_named
end module fetch_mod
"""

NAMES = ["fetch_file", "default_path", "save_named"]


def _record(tmp_path: Path) -> dict:  # type: ignore[type-arg]
    path = tmp_path / "fetch_mod.f90"
    path.write_text(SOURCE)
    return extract(path, kind_assumptions={})


def test_the_frontend_sees_the_out_and_inout_paths(tmp_path: Path) -> None:
    record = _record(tmp_path)
    by_name = {s["name"]: s for s in record["subprograms"]}
    filepath = next(a for a in by_name["fetch_file"]["args"] if a["name"] == "filepath")
    assert (filepath["intent"], filepath.get("path")) == ("OUT", "created")
    inout = next(a for a in by_name["default_path"]["args"] if a["name"] == "filepath")
    assert (inout["intent"], inout.get("path")) == ("INOUT", "created")


def test_a_defined_character_dummy_is_passed_as_the_variable(tmp_path: Path) -> None:
    text, names = wrappers_for(_record(tmp_path), NAMES)
    assert names == ["w_fetch_file", "w_default_path", "w_save_named"]
    calls = [line.strip() for line in text.splitlines() if line.strip().startswith("call ")]
    assert calls == [
        "call fetch_file(url, filename, filepath, ierr)",
        "call default_path(filepath, x)",
        "call save_named(trim(filename), x)",
    ]


@pytest.mark.skipif(GFORTRAN is None, reason="needs gfortran")
def test_gfortran_accepts_the_wrapper(tmp_path: Path) -> None:
    """The survey's failure was a compile error in the reference build: the
    wrapper has to be Fortran gfortran takes, not just text."""
    text, _names = wrappers_for(_record(tmp_path), NAMES)
    (tmp_path / "wrappers.f90").write_text(text)
    for name in ("fetch_mod.f90", "wrappers.f90"):
        done = subprocess.run(
            [GFORTRAN or "gfortran", "-c", name],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
