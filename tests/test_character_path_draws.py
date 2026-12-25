"""A character dummy an OPEN names its file by is a path, not a string to draw.

``file=trim(filename)`` names the dummy whole, and the harness draws it a
scratch path per side as it does for ``file=filename``. ``file=trim(name)//
'.dat'`` only builds a name from it: the file lands where neither side can
be told to look, and a drawn value would leave files named by the draw in
whatever directory the reference ran (Duo's ``diatom`` writers did, before
this rule). Such a dummy has no generated draw, and the verdict says so.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran.interface import extract
from recast.oracle.f2py import unexercisable
from recast.verify.bitexact import drawable_path

WRITERS = """\
module writers_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
contains
  subroutine save_trimmed(filename, x)
    character(len=*), intent(in) :: filename
    real(wp), intent(in) :: x
    integer :: u
    open(newunit=u, file=trim(filename), status='replace', action='write')
    write(u, *) x
    close(u)
  end subroutine save_trimmed

  subroutine save_suffixed(name, x)
    character(len=*), intent(in) :: name
    real(wp), intent(in) :: x
    integer :: u
    open(newunit=u, file=trim(name)//'.dat', status='replace', action='write')
    write(u, *) x
    close(u)
  end subroutine save_suffixed

  subroutine save_prefixed(tag, x)
    character(len=*), intent(in) :: tag
    real(wp), intent(in) :: x
    integer :: u
    character(len=64) :: fname
    fname = 'out_' // tag
    open(newunit=u, file=fname, status='replace', action='write')
    write(u, *) x
    close(u)
  end subroutine save_prefixed

  subroutine relay_trimmed(filename, x)
    character(len=*), intent(in) :: filename
    real(wp), intent(in) :: x
    call save_trimmed(filename, x)
  end subroutine relay_trimmed

  subroutine relay_suffixed(name, x)
    character(len=*), intent(in) :: name
    real(wp), intent(in) :: x
    call relay_twice(x, name)
  end subroutine relay_suffixed

  subroutine relay_twice(x, name)
    real(wp), intent(in) :: x
    character(len=*), intent(in) :: name
    call save_suffixed(name, x)
  end subroutine relay_twice

  subroutine describe(name, x, text)
    character(len=*), intent(in) :: name
    real(wp), intent(in) :: x
    character(len=*), intent(out) :: text
    write(text, '(a, f8.3)') trim(name), x
  end subroutine describe
end module writers_mod
"""


def test_the_frontend_tells_a_path_named_whole_from_one_only_built_from(
    tmp_path: Path,
) -> None:
    (tmp_path / "writers_mod.f90").write_text(WRITERS)
    record = extract(tmp_path / "writers_mod.f90")
    by_name = {s["name"].lower(): s for s in record["subprograms"]}
    trimmed = by_name["save_trimmed"]["args"][0]
    suffixed = by_name["save_suffixed"]["args"][0]
    prefixed = by_name["save_prefixed"]["args"][0]
    # TRIM changes nothing about which file is meant: a scratch path works.
    assert trimmed["path"] == "created"
    assert drawable_path(trimmed)
    # A name built from the dummy is not a path anyone handing it a value chooses.
    assert suffixed["path"] == "built"
    assert not drawable_path(suffixed)
    # ... nor is one the body first copies into a local the OPEN then names.
    assert prefixed["path"] == "built"
    assert not drawable_path(prefixed)
    # A dummy handed whole to a sibling takes the sibling's reading, through
    # as many calls as it goes (positional or not).
    assert by_name["relay_trimmed"]["args"][0]["path"] == "created"
    assert by_name["relay_suffixed"]["args"][0]["path"] == "built"
    assert by_name["relay_twice"]["args"][1]["path"] == "built"
    # A character dummy no OPEN reaches is a string, drawn as one.
    assert by_name["describe"]["args"][0].get("path") is None


def test_a_built_file_name_is_disclaimed_by_name_not_drawn() -> None:
    sub = {
        "kind": "subroutine",
        "args": [{"name": "name", "dtype": "str", "intent": "IN", "path": "built"}],
    }
    reason = str(unexercisable(sub))
    assert "name built from it" in reason and "name:" in reason
