"""A BOZ literal in a DATA statement gives the integer the bits it spells.

Duo's timer module hashes a timer's name with ``data mask/Z"1FFFFFF"/``
(timer.f90 L384, ``string_hash``, reached from every ``TimerStart``);
``define_quanta_bookkeeping`` starts a timer and its replay stopped at
``deferred: DATA deferred: DATA value Hex_Constant: Z"1FFFFFF"``. The rule
(F2018 5.4.3.2 and 16.3.3): a ``Z``, ``O`` or ``B`` constant in a DATA value
list initializes an integer, whose value is the one whose bits the literal
spells -- padded with zeros on the left, or cut from the left, to the
integer's size, and read as the processor reads a bit pattern (two's
complement: gfortran gives ``data k/Z'FFFFFFFF'/`` the value -1 for a default
integer). Either quote is a BOZ quote. A BOZ constant for a non-integer
object is refused.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

HASHING = """\
module hashing
  implicit none
  integer, parameter :: table_size = 1000
contains
  integer function string_hash(str) result(h)
    character(len=*), intent(in) :: str
    integer :: i, chr, g
    integer :: mask
    data mask/Z"1FFFFFF"/
    h = 0
    do i = 1, len_trim(str)
      chr = ichar(str(i:i))
      h   = ishft(h,  4) + chr
      g   = ishft(h, -24)
      h   = iand(ieor(h, g), mask)
    end do
    h = 1 + modulo(h, table_size)
  end function string_hash

  subroutine patterns(tab, neg, wide, lane)
    integer, intent(out) :: tab(3), neg, lane(4)
    integer(8), intent(out) :: wide
    integer :: t(3), n, l(4)
    integer(8) :: w
    integer :: i
    data t/Z'FF', B'101', O"17"/
    data n/Z'FFFFFFFF'/
    data w/Z'FFFFFFFFFF'/
    data (l(i), i = 1, 4)/2*Z'10', 2*b"11"/
    tab = t
    neg = n
    wide = w
    lane = l
  end subroutine patterns
end module hashing
"""


def _translated(tmp_path: Path, source: str = HASHING):
    from recast.registry import REGISTRY

    root = tmp_path / "staged"
    root.mkdir()
    (root / "hashing.f90").write_text(source)
    frontend = REGISTRY.get("frontend", "fortran")()
    unit = next(u for u in frontend.discover(root) if u.uid.endswith("hashing"))
    facts = frontend.analyze(unit, root)
    candidate = REGISTRY.get("transform", "translate.numpy")().apply(
        unit, facts, {"root": str(root)}
    )
    work = tmp_path / "work"
    for name, blob in candidate.files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(blob)
    path = next(work.rglob("hashing_numpy.py"))
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("hashing_numpy", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return candidate, module


def _reference_hash(text: str) -> int:
    h = 0
    for c in text.rstrip(" "):
        h = (h << 4) + ord(c)
        g = h >> 24
        h = (h ^ g) & 0x1FFFFFF
    return 1 + h % 1000


def test_a_boz_data_value_is_the_integer_of_its_bits(tmp_path: Path) -> None:
    candidate, hashing = _translated(tmp_path)
    deferred = [str(d) for d in getattr(candidate, "deferred", ()) or ()]
    assert not any("DATA" in d for d in deferred), deferred

    for name in ("define_quanta_bookkeeping", "TimerStart", "a much longer timer name   "):
        assert int(hashing.string_hash(name)) == _reference_hash(name)

    tab, neg, wide, lane = hashing.patterns()
    assert [int(v) for v in tab] == [255, 5, 15]
    assert int(neg) == -1
    assert int(wide) == 0xFFFFFFFFFF
    assert [int(v) for v in lane] == [16, 16, 3, 3]


def test_a_boz_data_value_for_a_real_is_refused(tmp_path: Path) -> None:
    source = HASHING.replace("integer :: mask\n", "real :: mask\n")
    candidate, _ = _translated(tmp_path, source)
    deferred = [str(d) for d in getattr(candidate, "deferred", ()) or ()]
    assert any("BOZ" in d and "mask" in d for d in deferred), deferred
