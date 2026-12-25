"""A function with optional intent(out) dummies hands them back beside its result.

CCPP's ``ccp_is_instantiated(this, errcode, errmsg)`` is a LOGICAL FUNCTION
whose ``errcode``/``errmsg`` are optional intent(out): set under
``present()``. Its translation took their ``want_`` sentinels and returned
the result alone, and every reference through the binding --
``if (this%is_instantiated(errcode, errmsg)) then``, 20 sites in
``ccpp_constituent_prop_mod`` -- was emitted ``ccp_is_instantiated(this,
errcode=errcode, errmsg=errmsg)``, keywords the translation does not take
(``TypeError`` in situ, and ``1 value(s) returned, 3 expected`` where
Fortran called the function itself). Now such a function returns
``(result, *outputs)`` as a subroutine returns its outputs; a reference that
passes them asks through ``want_<name>=`` and unpacks the tuple (an IF's test
evaluates it first, into ``_fo<n>``), and a reference that passes none takes
the result alone (``[0]``).
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran.frontend import FortranFrontend
from recast.transform.numpy.translate import NumpyTranslation

SOURCE = """\
module props_mod
  implicit none
  type :: prop_t
    character(len=:), allocatable :: std_name
    logical :: active = .false.
  contains
    procedure :: is_ready => p_is_ready
    procedure :: is_active => p_is_active
  end type prop_t
contains
  logical function p_is_ready(this, errcode, errmsg)
    class(prop_t), intent(in) :: this
    integer, optional, intent(out) :: errcode
    character(len=*), optional, intent(out) :: errmsg
    p_is_ready = allocated(this%std_name)
    if (present(errcode)) errcode = 0
    if (present(errmsg)) errmsg = ''
    if (.not. p_is_ready) then
      if (present(errcode)) errcode = 7
      if (present(errmsg)) errmsg = 'not instantiated'
    end if
  end function p_is_ready

  subroutine p_is_active(this, val_out, errcode, errmsg)
    class(prop_t), intent(in) :: this
    logical, intent(out) :: val_out
    integer, optional, intent(out) :: errcode
    character(len=*), optional, intent(out) :: errmsg
    if (this%is_ready(errcode, errmsg)) then
      val_out = this%active
    else
      val_out = .false.
    end if
  end subroutine p_is_active

  subroutine probe(this, ready, code, msg, plain)
    type(prop_t), intent(in) :: this
    logical, intent(out) :: ready
    integer, intent(out) :: code
    character(len=32), intent(out) :: msg
    integer, intent(out) :: plain
    ready = this%is_ready(code, msg)
    plain = 0
    if (this%is_ready()) plain = plain + 1
    if (p_is_ready(this)) plain = plain + 10
  end subroutine probe
end module props_mod
"""

DRIVER = """\
program drive
  use props_mod
  implicit none
  type(prop_t) :: on, off
  logical :: val, ready
  integer :: code, plain
  character(len=32) :: msg
  on%std_name = 'air'
  on%active = .true.
  off%active = .true.
  call on%is_active(val, code, msg)
  print '(a,1x,l1,1x,i0,1x,a)', 'on', val, code, '"' // trim(msg) // '"'
  call off%is_active(val, code, msg)
  print '(a,1x,l1,1x,i0,1x,a)', 'off', val, code, '"' // trim(msg) // '"'
  call off%is_active(val)
  print '(a,1x,l1)', 'bare', val
  call probe(off, ready, code, msg, plain)
  print '(a,1x,l1,1x,i0,1x,a,1x,i0)', 'probe', ready, code, '"' // trim(msg) // '"', plain
  call probe(on, ready, code, msg, plain)
  print '(a,1x,l1,1x,i0,1x,a,1x,i0)', 'probe', ready, code, '"' // trim(msg) // '"', plain
end program drive
"""


def translated(tmp_path: Path) -> tuple[Any, Any]:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "props_mod.f90").write_text(SOURCE)
    frontend = FortranFrontend()
    unit = next(u for u in frontend.discover(root) if u.uid == "fortran:props_mod")
    candidate = NumpyTranslation().apply(unit, frontend.analyze(unit, root), {"root": root})
    out = tmp_path / "emitted"
    out.mkdir()
    for path, content in candidate.files.items():
        (out / path.name).write_bytes(content)
    sys.path.insert(0, str(out))
    try:
        sys.modules.pop("props_mod_numpy", None)
        return importlib.import_module("props_mod_numpy"), candidate
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("props_mod_numpy", None)


def _prop(name: str | None, active: bool) -> Any:
    return types.SimpleNamespace(std_name=name, active=active)


def test_the_function_returns_its_optional_outputs(tmp_path: Path) -> None:
    module, candidate = translated(tmp_path)
    deferred = [str(site) for site in candidate.deferred]
    assert not deferred, deferred
    emitted = b"".join(candidate.files.values()).decode()
    assert "return p_is_ready, errcode, errmsg" in emitted, emitted
    # absent: the sentinels say so, and both slots are still in the tuple
    assert module.p_is_ready(_prop(None, True))[0] is False
    ready, code, msg = module.p_is_ready(_prop(None, True), want_errcode=True, want_errmsg=True)
    assert (ready, int(code), msg.rstrip()) == (False, 7, "not instantiated")


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_the_references_are_the_fortran_ones(tmp_path: Path) -> None:
    build = tmp_path / "gf"
    build.mkdir()
    (build / "props_mod.f90").write_text(SOURCE)
    (build / "drive.f90").write_text(DRIVER)
    subprocess.run(
        ["gfortran", "-O0", "-o", "drive", "props_mod.f90", "drive.f90"],
        check=True,
        cwd=build,
        capture_output=True,
    )
    lines = subprocess.run(
        [str(build / "drive")], check=True, cwd=build, capture_output=True, text=True
    ).stdout.splitlines()
    module, _ = translated(tmp_path)

    def word(flag: Any) -> str:
        return "T" if flag else "F"

    on, off = _prop("air", True), _prop(None, True)
    got = []
    for label, obj in (("on", on), ("off", off)):
        val, code, msg = module.p_is_active(obj, want_errcode=True, want_errmsg=True)
        got.append(f'{label} {word(val)} {int(code)} "{msg.rstrip()}"')
    val, _, _ = module.p_is_active(off)
    got.append(f"bare {word(val)}")
    for obj in (off, on):
        ready, code, msg, plain = module.probe(obj)
        got.append(f'probe {word(ready)} {int(code)} "{msg.rstrip()}" {int(plain)}')
    assert got == [line.strip() for line in lines]
