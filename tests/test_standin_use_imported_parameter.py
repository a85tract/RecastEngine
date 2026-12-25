"""A stood-in module's PARAMETER initialized from a name the module
use-imports from a translated module.

WW3's w3gdatmd (a stood-in data module in a hosted run) declares
``INTEGER, PARAMETER :: ICLOSE_TRPL = ICLO_TRPL`` under ``USE W3GSRUMD``;
w3gsrumd is translated, neither a stub nor a constants module, so it was not
on the stand-in's search path: ``iclose_trpl`` was skipped, and w3pro3md's
w3xyp3 (``IF ( ICLOSE .EQ. ICLOSE_TRPL )``) failed the run with
``AttributeError: module 'w3gdatmd_numpy' has no attribute 'iclose_trpl'``
(exit 97). The stand-in now resolves over the modules its module
use-imports, transitively; they only fill what the module itself and the
stub/constants modules leave unresolved.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("fparser")

DEEP = """\
module gdeep
  implicit none
  integer, parameter, public :: base = 4
  integer, parameter, public :: shadow = 1
end module gdeep
"""

GSRU = """\
module gsru
  use gdeep
  implicit none
  integer, parameter, public :: iclo_none = -1
  integer, parameter, public :: iclo_trpl = 2 * base
  integer, parameter, public :: shadow = 7
contains
  subroutine search(x)
    real, intent(inout) :: x
    x = x + 1.0
  end subroutine search
end module gsru
"""

GDAT = """\
module gdat
  use gsru
  implicit none
  integer :: nx = -1
  integer, parameter :: iclose_none = iclo_none
  integer, parameter :: iclose_trpl = iclo_trpl
  integer, parameter :: own = shadow
  real, parameter :: half = 0.5
end module gdat
"""


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_stand_in_carries_parameters_from_a_use_imported_module(tmp_path: Path) -> None:
    from recast.transform.numpy.standins import stand_ins

    root = tmp_path / "src"
    root.mkdir()
    (root / "gdeep.f90").write_text(DEEP)
    (root / "gsru.f90").write_text(GSRU)
    (root / "gdat.f90").write_text(GDAT)
    emitted = "import numpy as np\nimport gdat_numpy as _gdat\n"
    files, report = stand_ins(emitted, root, set(), modules=frozenset({"gdat"}))
    entry = report["gdat"]
    assert not [
        s for s in entry["skipped"] if s.split()[0] in {"iclose_trpl", "iclose_none", "own"}
    ], entry
    out = tmp_path / "py"
    out.mkdir()
    for name, blob in files.items():
        (out / name).write_bytes(blob)
    gdat = _load(out / "gdat_numpy.py")
    assert gdat.iclose_trpl == 8  # through gsru, and gsru's own USE of gdeep
    assert gdat.iclose_none == -1
    # the module's own USE wins a name a deeper module also declares
    assert gdat.own == 7
    assert gdat.half == 0.5
    assert gdat.nx == -1
