"""An internal READ is translated, and IOSTAT= catches a bad field.

``read(string(1:n), *, iostat=ierr) fac`` is how a unit string is parsed:
the number in front of the unit name, if there is one. Fortran sets
``ierr`` on a string that holds no number and leaves ``fac`` as it was; the
translation raised ``ValueError: invalid literal for int() with base 10``
on the same draw (Phantom's ``select_unit``, ``is_time_unit``,
``is_length_unit``), because a substring unit slipped past the internal-unit
rule and was read as an external unit number.

The rule: a character scalar -- a variable, a substring, an element of a
character array -- is an internal file of one record, read as itself. Under
IOSTAT= (or END=/ERR=, which the emitter does not yet spell) a field that is
not a literal of the item's type is the status gfortran gives, 5010
(``LIBERROR_READ_VALUE``), and the items keep what they held; without
IOSTAT= the raise stays, which is the abort Fortran would make too. A
character *array* unit is refused by name.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.fortran import constants, interface
from recast.fortran._parse import f03, parse, walk
from recast.transform.numpy import runtime
from recast.transform.numpy.subprograms import Subprograms
from recast.transform.profiles import PROFILES

GFORTRAN = shutil.which("gfortran")

SOURCE = """\
module unitparse_mod
  implicit none
contains

  !> the number in front of a unit name: ``2.5 au`` is 2.5, ``au`` is 1
  subroutine number_prefix(string, fac, ierr)
    character(len=*), intent(in) :: string
    real(kind=8), intent(out) :: fac
    integer, intent(out) :: ierr
    character(len=len(string)) :: tmpstr
    integer :: i, n, stat
    fac = 1.d0
    ierr = 0
    tmpstr = adjustl(string)
    n = len_trim(tmpstr)
    do i = 1, len_trim(tmpstr)
      if (tmpstr(i:i) == ' ' .or. tmpstr(i:i) == '*') then
        n = i - 1
        exit
      end if
    end do
    if (n <= 0) then
      ierr = -1
      return
    end if
    read(tmpstr(1:n), *, iostat=stat) fac
    if (stat /= 0) then
      ierr = stat
    end if
  end subroutine number_prefix

  !> the count a line starts with, formatted; the line itself is the unit
  subroutine leading_count(line, k, ok)
    character(len=*), intent(in) :: line
    integer, intent(out) :: k
    logical, intent(out) :: ok
    integer :: ios
    k = -1
    read(line, '(i4)', iostat=ios) k
    ok = (ios == 0)
  end subroutine leading_count

  !> no IOSTAT=: a bad field is the abort it is in Fortran
  subroutine strict_prefix(string, fac)
    character(len=*), intent(in) :: string
    real(kind=8), intent(out) :: fac
    read(string, *) fac
  end subroutine strict_prefix

  !> a character array is a file of several records: refused by name
  subroutine from_lines(lines, x)
    character(len=16), intent(in) :: lines(3)
    real(kind=8), intent(out) :: x
    read(lines, *) x
  end subroutine from_lines

  !> six characters moved into a real's storage: a bit pattern, refused
  subroutine hollerith(hname, ta)
    character(len=6), intent(in) :: hname
    real(kind=8), intent(out) :: ta
    read(hname, '(a6)') ta
  end subroutine hollerith

  !> the same descriptor into a character item is a plain internal read
  subroutine six_chars(word, tuse)
    character(len=12), intent(in) :: word
    character(len=6), intent(out) :: tuse(2)
    read(word, '(2a6)') tuse(1), tuse(2)
  end subroutine six_chars
end module unitparse_mod
"""


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("unitparse") / "unitparse_mod.f90"
    path.write_text(SOURCE)
    return path


def rendered(path: Path, name: str) -> tuple[list[str], list[dict[str, Any]]]:
    node = next(
        sub
        for sub in walk(parse(path), (f03.Subroutine_Subprogram, f03.Function_Subprogram))
        if str(walk(sub, (f03.Subroutine_Stmt, f03.Function_Stmt))[0].children[1]).lower() == name
    )
    return Subprograms(
        record=interface.extract(path, kind_assumptions={}),
        constants=constants.extract(path),
        profile=PROFILES["ifx"],
        patches={},
        intrinsics={},
        poison_undefined=False,
        poison_integers=False,
    ).render(node, name)


def deferred(report: list[dict[str, Any]]) -> list[str]:
    return [e["reason"] for e in report if e["status"] == "agent_queue"]


# --- the runtime ---------------------------------------------------------------

REAL = [("float64", None, None)]
INT = [("int32", None, None)]


def test_a_number_is_read_off_an_internal_unit() -> None:
    ios, fac = runtime._f_read_internal("12.5", None, REAL, strict=False)
    assert (ios, fac) == (0, 12.5)
    assert isinstance(fac, np.float64)


def test_a_bad_field_is_the_status_gfortran_gives_and_the_item_keeps_its_value() -> None:
    """``'51RJ7D1'`` was the draw that raised. 5010 is LIBERROR_READ_VALUE,
    checked against gfortran on the same strings."""
    ios, fac = runtime._f_read_internal("51RJ7D1", None, REAL, strict=False, held=lambda: (1.0,))
    assert (ios, fac) == (5010, 1.0)
    ios, fac = runtime._f_read_internal("garbage", None, REAL, strict=False, held=lambda: (1.0,))
    assert (ios, fac) == (5010, 1.0)


def test_an_item_the_read_is_the_first_to_define_keeps_a_blank() -> None:
    def held() -> tuple[Any, ...]:
        raise NameError("free variable 'fac' referenced before assignment")

    ios, fac = runtime._f_read_internal("garbage", None, REAL, strict=False, held=held)
    assert (ios, fac) == (5010, 0.0)
    ios, fac = runtime._f_read_internal("garbage", None, REAL, strict=False)
    assert (ios, fac) == (5010, 0.0)


def test_a_blank_internal_unit_is_end_of_file() -> None:
    ios, fac = runtime._f_read_internal("   ", None, REAL, strict=False, held=lambda: (1.0,))
    assert (ios, fac) == (-1, 1.0)


def test_without_iostat_the_bad_field_still_raises() -> None:
    with pytest.raises(ValueError, match="5010"):
        runtime._f_read_internal("garbage", None, REAL)
    with pytest.raises(EOFError):
        runtime._f_read_internal("", None, REAL)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.5-3", 1.5e-3),  # the exponent with its letter dropped
        ("1d5", 1.0e5),
        (".5", 0.5),
        ("5.", 5.0),
        ("inf", np.inf),
    ],
)
def test_the_real_fields_fortran_accepts_are_read(text: str, expected: float) -> None:
    ios, value = runtime._f_read_internal(text, None, REAL, strict=False)
    assert (ios, value) == (0, expected)


@pytest.mark.parametrize("text", ["1_0", "1e", "+", "abc"])
def test_the_real_fields_fortran_rejects_are_bad_values(text: str) -> None:
    ios, _ = runtime._f_read_internal(text, None, REAL, strict=False)
    assert ios == 5010


@pytest.mark.parametrize("text", ["12.5", "1d5", ".5", "1.5-3"])
def test_a_real_field_is_a_bad_value_for_an_integer_item(text: str) -> None:
    """``int(float(text))`` read 12 where gfortran reports 5010."""
    ios, k = runtime._f_read_internal(text, None, INT, strict=False, held=lambda: (7,))
    assert (ios, k) == (5010, 7)


def test_a_formatted_internal_read_takes_its_field_width() -> None:
    ios, k = runtime._f_read_internal("  12", "(i4)", INT, strict=False)
    assert (ios, k) == (0, 12)
    ios, k = runtime._f_read_internal("12.5", "(i4)", INT, strict=False, held=lambda: (-1,))
    assert (ios, k) == (5010, -1)


def test_a_logical_field_that_is_neither_t_nor_f_is_a_bad_value() -> None:
    bools = [("bool", None, None)]
    assert runtime._f_read_internal("T", None, bools, strict=False) == (0, True)
    assert runtime._f_read_internal(".false.", None, bools, strict=False) == (0, False)
    ios, _ = runtime._f_read_internal("junk", None, bools, strict=False)
    assert ios == 5010


def test_an_external_read_under_iostat_keeps_its_items_too(tmp_path: Path) -> None:
    """The same rule for a connected unit: at end of file or on a bad
    record the items are left as they were, not zeroed."""
    path = tmp_path / "one.txt"
    path.write_text("garbage\n")
    _, unit = runtime._f_open(None, str(path), status="old")
    ios, x = runtime._f_read(unit, None, REAL, strict=False, held=lambda: (3.0,))
    assert (ios, x) == (5010, 3.0)
    ios, x = runtime._f_read(unit, None, REAL, strict=False, held=lambda: (3.0,))
    assert (ios, x) == (-1, 3.0)
    runtime._f_close(unit)


# --- the emitter ---------------------------------------------------------------


def test_a_substring_unit_is_an_internal_read_with_its_items_held(source: Path) -> None:
    lines, report = rendered(source, "number_prefix")
    assert deferred(report) == []
    assert any(
        "stat, fac = _f_read_internal(tmpstr[" in line
        and "strict=False, held=lambda: (fac,))" in line
        for line in lines
    ), "\n".join(lines)


def test_a_character_variable_unit_is_an_internal_read(source: Path) -> None:
    lines, report = rendered(source, "leading_count")
    assert deferred(report) == []
    assert any(
        "ios, k = _f_read_internal(line, '(i4)', [('int32', None, None)], strict=False, "
        "held=lambda: (k,))" in line
        for line in lines
    ), "\n".join(lines)


def test_without_iostat_nothing_is_held(source: Path) -> None:
    lines, report = rendered(source, "strict_prefix")
    assert deferred(report) == []
    assert any(
        "_, fac = _f_read_internal(string, None, [('float64', None, None)])" in line
        for line in lines
    ), "\n".join(lines)


def test_a_character_array_unit_is_refused_by_name(source: Path) -> None:
    _lines, report = rendered(source, "from_lines")
    assert deferred(report) == ["internal READ: the unit is a character array"]


def test_an_a_edit_into_a_numeric_item_is_refused_by_name(source: Path) -> None:
    """NJOY's ``read(hname,'(a6)') ta(j)``: the characters' bytes become the
    real's storage. Refused, rather than a run-time raise the gate scores
    as a candidate failure."""
    _lines, report = rendered(source, "hollerith")
    assert deferred(report) == ["internal READ: A edit descriptor into a numeric item"]


def test_an_a_edit_into_character_items_is_read(source: Path) -> None:
    lines, report = rendered(source, "six_chars")
    assert deferred(report) == []
    assert any("_f_read_internal(word, '(2a6)'" in line for line in lines), "\n".join(lines)
    ios, first, second = runtime._f_read_internal(
        "abcdefghijkl", "(2a6)", [("str", None, "6"), ("str", None, "6")]
    )
    assert (ios, first, second) == (0, "abcdef", "ghijkl")


# --- the spine -----------------------------------------------------------------


@pytest.mark.skipif(GFORTRAN is None, reason="needs gfortran")
def test_the_gate_compares_a_unit_parser_bit_exact_on_drawn_strings(tmp_path: Path) -> None:
    """Through gfortran and f2py, on the character draws the gate makes:
    the reference sets ``ierr`` on a string that holds no number and keeps
    ``fac`` at 1; the translation used to raise on the same draw."""
    from recast.executors.local import LocalExecutor
    from recast.fortran.frontend import FortranFrontend
    from recast.model import Confidence
    from recast.oracle.f2py import F2pyGoldenOracle
    from recast.transform.numpy.translate import NumpyTranslation
    from recast.verify.bitexact import BitexactVerifier

    root = tmp_path / "tree"
    root.mkdir()
    # The gate draws strings that hold no number: the routine without IOSTAT=
    # aborts on both sides (its emitter test is above), and the character
    # array unit has no draw, so neither is in the tree the gate compares.
    gated = (
        SOURCE.replace("read(lines, *) x", "x = 0.d0")
        .replace("read(string, *) fac", "fac = real(len_trim(string), 8)")
        .replace("read(hname, '(a6)') ta", "ta = real(len_trim(hname), 8)")
    )
    (root / "unitparse_mod.f90").write_text(gated)
    workspace = tmp_path / "work"
    workspace.mkdir()
    executor = LocalExecutor()
    frontend = FortranFrontend()
    unit = {u.uid: u for u in frontend.discover(root)}["fortran:unitparse_mod"]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    assert candidate.deferred == [], candidate.deferred
    config = {"root": root, "fc": GFORTRAN, "trials": 6}
    ref = F2pyGoldenOracle().materialize(unit, facts, workspace, executor, config)
    verdict = BitexactVerifier().verify(unit, candidate, ref, workspace, executor, config)
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    assert {"number_prefix", "leading_count"} <= set(verdict.metrics["subprograms"])
    assert verdict.metrics["bit_exact"] == verdict.metrics["points"] > 0
