"""A dummy handed to another module's writer is written.

The Fortran rule: a dummy declared without INTENT that the body passes,
whole, to a use-associated procedure's ``intent(out)``/``intent(inout)``
dummy (declared, or inferred from that procedure's own body) is written
through the call, so it is ``intent(inout)`` here -- the caller's value
where the call does not happen, the callee's where it does. An intent-less
dummy handed to that procedure's ``intent(in)`` dummy only is read, and is
``intent(in)``. The same rule already held for a callee of the same file;
this is it for a callee of a sibling module, whose intents the frontend
reads from the sibling's own record.

The survey line this reproduces: NJOY's unresr ``intrf(e, gfx, iest, ifst,
ne, int, a)`` hands ``gfx`` to endf's ``terp1(x1, y1, x2, y2, x, y, i)`` as
``y``. Left UNKNOWN, the translation returned nothing, the recorded replay
had no output to compare (0 points on 50 calls), and every translated
caller lost the fission width: purr's ``unresx`` summed ``cgf = 0`` where
the run had 0.009005.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran.frontend import FortranFrontend
from recast.transform.numpy.translate import NumpyTranslation

INTERP = """\
module interp
  implicit none
  integer, parameter :: kr = kind(1.0d0)
contains
  subroutine terp1(x1, y1, x2, y2, x, y, i)
    real(kr) :: x1, y1, x2, y2, x, y
    integer :: i
    if (x2 .eq. x1) then
      y = y1
      return
    end if
    if (i .eq. 1) then
      y = y1
    else
      y = y1 + (x - x1)*(y2 - y1)/(x2 - x1)
    end if
  end subroutine terp1
end module interp
"""

UNRES = """\
module unres
  use interp, only: kr
  implicit none
contains
  subroutine intrf(e, gfx, iest, ifst, ne, int, a)
    use interp ! provides terp1
    integer :: iest, ifst, ne, int
    real(kr) :: e, gfx
    real(kr) :: a(*)
    integer :: i, i1, i2
    do i = 2, ne
      i1 = iest + i - 1
      i2 = ifst + i - 1
      if (e .ge. a(i1-1) .and. e .le. a(i1)) then
        call terp1(a(i1-1), a(i2-1), a(i1), a(i2), e, gfx, int)
      end if
    end do
  end subroutine intrf

  subroutine width(e, a, total)
    real(kr), intent(in) :: e
    real(kr), intent(in) :: a(6)
    real(kr), intent(out) :: total
    real(kr) :: gfx
    gfx = 0.5_kr
    call intrf(e, gfx, 1, 4, 3, 2, a)
    total = gfx + 1
  end subroutine width
end module unres
"""


# A third module calls intrf through its companion view of unres: that view
# has to settle gfx the way unres's own analysis does, or the call site here
# and the translated intrf there disagree on what it returns.
DRIVER = """\
module driver
  use interp, only: kr
  use unres, only: intrf
  implicit none
contains
  subroutine run(e, a, gfx)
    real(kr), intent(in) :: e
    real(kr), intent(in) :: a(6)
    real(kr), intent(inout) :: gfx
    call intrf(e, gfx, 1, 4, 3, 2, a)
  end subroutine run
end module driver
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "interp.f90").write_text(INTERP)
    (root / "unres.f90").write_text(UNRES)
    (root / "driver.f90").write_text(DRIVER)
    return root


def _analyzed(root: Path, uid: str = "fortran:unres"):
    frontend = FortranFrontend()
    units = {u.uid: u for u in frontend.discover(root)}
    unit = units[uid]
    return unit, frontend.analyze(unit, root)


def _port(root: Path, where: Path, uid: str, module_name: str):
    unit, facts = _analyzed(root, uid)
    candidate = NumpyTranslation().apply(unit, facts, {"root": str(root)})
    assert candidate.deferred == []
    where.mkdir()
    for path, blob in candidate.files.items():
        (where / path.name).write_bytes(blob)
    sys.path.insert(0, str(where))
    try:
        for name in [p.stem for p in candidate.files]:
            sys.modules.pop(name, None)
        return importlib.import_module(module_name)
    finally:
        sys.path.remove(str(where))


def test_a_dummy_handed_to_a_siblings_writer_is_inout(tree: Path) -> None:
    """``gfx`` goes to interp's ``terp1`` as ``y``, which terp1's body
    assigns: written. ``e``, ``int`` and the elements of ``a`` go to
    dummies terp1 only reads: read. The loop bounds are read."""
    _unit, facts = _analyzed(tree)
    intrf = next(s for s in facts.interface["subprograms"] if s["name"] == "intrf")
    intents = {a["name"]: a["intent"] for a in intrf["args"]}
    assert intents == {
        "e": "IN",
        "gfx": "INOUT",
        "iest": "IN",
        "ifst": "IN",
        "ne": "IN",
        "int": "IN",
        "a": "IN",
    }


def test_the_translation_hands_the_written_value_back(tree: Path, tmp_path: Path) -> None:
    """The translated ``intrf`` returns ``gfx``: interpolated where ``e``
    falls in a panel, the caller's value where it falls in none. And the
    caller in the same module gets it back."""
    import numpy as np

    module = _port(tree, tmp_path / "port", "fortran:unres", "unres_numpy")
    # energies 1, 2, 3 at a(1:3); widths 10, 20, 40 at a(4:6)
    a = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 40.0])
    inside = module.intrf(2.5, 0.5, 1, 4, 3, 2, a)
    assert inside == 30.0
    outside = module.intrf(7.0, 0.5, 1, 4, 3, 2, a)
    assert outside == 0.5
    assert module.width(1.5, a) == 16.0
    assert module.width(9.0, a) == 1.5


def test_a_caller_in_another_module_gets_the_written_value_back(tree: Path, tmp_path: Path) -> None:
    """``driver`` sees unres through its companion record, settled against
    unres's own companions as unres's analysis settles it: the call site
    takes ``gfx`` back from the translated ``intrf``."""
    import numpy as np

    _unit, facts = _analyzed(tree, "fortran:driver")
    unres = next(c for c in facts.provenance["companions"] if c["module"] == "unres")
    intrf = next(s for s in unres["record"]["subprograms"] if s["name"] == "intrf")
    assert {a["name"]: a["intent"] for a in intrf["args"]}["gfx"] == "INOUT"

    module = _port(tree, tmp_path / "port", "fortran:driver", "driver_numpy")
    a = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 40.0])
    assert module.run(2.5, a, 0.5) == 30.0
    assert module.run(7.0, a, 0.5) == 0.5
