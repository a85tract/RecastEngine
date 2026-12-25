"""Tests for the two draws the gate used to have none of.

A character dummy is drawn: at its declared width, from the literals the body
compares it against where the frontend found any, and compared as bytes
under Fortran's blank-padded equality on the way back. A dummy declared
without INTENT is compared as INOUT -- drawn, passed, read back on both
sides -- rather than costing the subprogram its comparison; the verdict
names the assumption.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("numpy", reason="needs recast-engine[translate]")

import numpy as np

from recast.executors.local import LocalExecutor
from recast.fortran.frontend import FortranFrontend
from recast.fortran.interface import extract
from recast.model import Candidate, Confidence, OracleRef, Unit
from recast.oracle.f2py import FORTRAN_TYPES, unexercisable
from recast.verify.bitexact import (
    WRAPPER_CHARACTER_LEN,
    BitexactVerifier,
    _compared_characters,
    _draw_character,
)

GFORTRAN = shutil.which("gfortran")

DISPATCH = """\
module dispatch_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
contains
  subroutine dispatch(which, x, y)
    character(len=*), intent(in) :: which
    real(wp), intent(in) :: x
    real(wp), intent(out) :: y
    select case (trim(which))
    case ('LM', 'LA')
      y = x * 2.0_wp
    case ('SM')
      y = x * 0.5_wp
    case default
      y = -1.0_wp
    end select
    if (which == 'BE') y = 0.0_wp
  end subroutine dispatch

  function label(k) result(name)
    integer, intent(in) :: k
    character(len=6) :: name
    if (k > 0) then
      name = 'pos'
    else
      name = 'neg'
    end if
  end function label

  subroutine tag(k, hx)
    integer, intent(in) :: k
    character(10) :: hx
    hx = 'k:'
    if (k > 0) hx = 'k:+'
  end subroutine tag
end module dispatch_mod
"""


def test_the_frontend_collects_the_literals_a_character_dummy_is_compared_against(
    tmp_path: Path,
) -> None:
    (tmp_path / "dispatch_mod.f90").write_text(DISPATCH)
    record = extract(tmp_path / "dispatch_mod.f90")
    by_name = {s["name"].lower(): s for s in record["subprograms"]}
    which = by_name["dispatch"]["args"][0]
    assert which["dtype"] == "str"
    assert which["char_len"] == "*"
    # The SELECT CASE selectors and the IF's literal, whatever the construct.
    assert which["literals"] == ["BE", "LA", "LM", "SM"]
    (hx,) = [a for a in by_name["tag"]["args"] if a["name"] == "hx"]
    assert hx["char_len"] == "10"
    assert "literals" not in hx


def test_a_character_draw_is_the_dummys_width_and_from_its_literals() -> None:
    rng = np.random.default_rng(3)
    star = {"name": "which", "dtype": "str", "char_len": "*", "literals": ["LM", "SM"]}
    seen = {_draw_character(rng, star).rstrip() for _ in range(64)}
    assert {"LM", "SM"} <= seen
    # ... and one that matches none, so the default arm is exercised too.
    assert seen - {"LM", "SM"}
    assert all(len(_draw_character(rng, star)) == WRAPPER_CHARACTER_LEN for _ in range(4))
    eight = {"name": "hdate", "dtype": "str", "char_len": "8"}
    drawn = _draw_character(rng, eight)
    assert len(drawn) == 8 and drawn.strip() and " " not in drawn.strip()
    # The wrapper's width is the one the harness pads to.
    assert FORTRAN_TYPES["str"] == f"character(len={WRAPPER_CHARACTER_LEN})"


def test_character_values_are_compared_as_bytes_under_blank_padding() -> None:
    ours, theirs = _compared_characters(np, "pos", b"pos" + b" " * 125)
    assert ours.tolist() == theirs.tolist()
    ours, theirs = _compared_characters(np, "pos", np.array(b"pig", dtype="S128"))
    assert ours.shape == theirs.shape and int((ours != theirs).sum()) == 2
    # A string a byte longer is a mismatch at that byte, not a shape error.
    ours, theirs = _compared_characters(np, "ab", b"abc")
    assert ours.shape == (3,) and int((ours != theirs).sum()) == 1


def test_the_oracle_no_longer_disclaims_a_character_scalar_or_result() -> None:
    sub = {
        "kind": "function",
        "result_dtype": "str",
        "args": [{"name": "which", "dtype": "str", "intent": "IN", "optional": False}],
    }
    assert unexercisable(sub) is None
    existing = {
        "kind": "subroutine",
        "args": [{"name": "f", "dtype": "str", "intent": "IN", "path": "existing"}],
    }
    assert "STATUS='OLD'" in str(unexercisable(existing))


def judge(tmp_path: Path, module: str, truth: Any, **config: Any) -> Any:
    candidate = Candidate(
        unit="draw:m", transform="test.draw", files={Path("m_numpy.py"): module.encode()}
    )
    oracle = OracleRef(
        unit="draw:m",
        oracle="test.python-truth",
        key="k",
        handle={"module": truth, "wrappers": {"probe": "w_probe"}},
    )
    return BitexactVerifier().verify(
        Unit(uid="draw:m", kind="subprogram"),
        candidate,
        oracle,
        tmp_path,
        LocalExecutor(),
        config,
    )


CHARACTER = """\
_SIGNATURES = {
    "probe": {
        "kind": "function",
        "result": "name",
        "result_dtype": "str",
        "args": [
            {"name": "which", "intent": "IN", "dtype": "str", "char_len": "*",
             "literals": ["LM", "SM"]},
        ],
    }
}


def probe(which):
    return "long" if which.rstrip(" ") == "LM" else "other"
"""


def test_a_character_dummy_is_drawn_and_a_character_result_compared(tmp_path: Path) -> None:
    def w_probe(which: Any) -> bytes:
        # What f2py hands the harness: the drawn string at the wrapper's
        # width, and a result padded to it.
        assert isinstance(which, str) and len(which) == WRAPPER_CHARACTER_LEN
        return (b"long" if which.rstrip(" ") == "LM" else b"other").ljust(128)

    verdict = judge(tmp_path, CHARACTER, SimpleNamespace(w_probe=w_probe), trials=6)
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    assert verdict.metrics["subprograms"]["probe"]["integer_points"] > 0
    assert "probe" not in (verdict.metrics.get("ungated") or {})


def test_a_character_result_that_differs_is_a_mismatch(tmp_path: Path) -> None:
    def w_probe(which: Any) -> bytes:
        return b"other".ljust(128)

    verdict = judge(tmp_path, CHARACTER, SimpleNamespace(w_probe=w_probe), trials=6)
    assert verdict.confidence is Confidence.FAILED
    assert "integer point(s) differ" in verdict.detail


ASSUMED = """\
import numpy as np

_SIGNATURES = {
    "probe": {
        "kind": "subroutine",
        "args": [
            {"name": "n", "intent": "UNKNOWN", "dtype": "int32"},
            {"name": "a", "intent": "UNKNOWN", "dtype": "float64",
             "dims": [{"lb": "1", "ub": "n"}]},
            {"name": "s", "intent": "OUT", "dtype": "float64"},
        ],
    }
}


def probe(n, a):
    a[...] = a * 2.0
    return float(np.sum(a))
"""


def test_a_dummy_without_intent_is_compared_as_inout_and_named(tmp_path: Path) -> None:
    def w_probe(n: Any, a: Any) -> float:
        # The wrapper spells an intent-less dummy ``inout``: the array is
        # updated in place, the scalar arrives as a rank-0 buffer.
        assert isinstance(n, np.ndarray) and n.ndim == 0
        a[...] = a * 2.0
        return float(np.sum(a))

    verdict = judge(tmp_path, ASSUMED, SimpleNamespace(w_probe=w_probe), trials=4, dims={"n": 5})
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    outcome = verdict.metrics["subprograms"]["probe"]
    assert outcome["assumed_inout"] == ["n", "a"]
    # s and the five cells of a, per trial.
    assert outcome["points"] == 4 * 6
    assert verdict.metrics["assumed_inout"] == {"probe": ["n", "a"]}
    assert "declared without INTENT, compared as INOUT: probe: n, a" in verdict.detail


def test_an_intent_less_array_the_two_sides_leave_different_is_a_mismatch(
    tmp_path: Path,
) -> None:
    def w_probe(n: Any, a: Any) -> float:
        a[...] = a * 3.0
        return float(np.sum(a))

    verdict = judge(tmp_path, ASSUMED, SimpleNamespace(w_probe=w_probe), trials=4, dims={"n": 5})
    assert verdict.confidence is Confidence.FAILED
    assert "points differ" in verdict.detail


def test_an_intent_less_scalar_the_reference_changes_is_named_not_compared(
    tmp_path: Path,
) -> None:
    def w_probe(n: Any, a: Any) -> float:
        a[...] = a * 2.0
        n[...] = 0
        return float(np.sum(a))

    verdict = judge(tmp_path, ASSUMED, SimpleNamespace(w_probe=w_probe), trials=4, dims={"n": 5})
    assert verdict.confidence is Confidence.FAILED
    assert "n: declared without INTENT, and the reference updated it" in verdict.detail


HELPER = """\
module helper_mod
  implicit none
  integer, parameter :: wp = kind(1.0d0)
contains
  subroutine double_all(a, n)
    integer, intent(in) :: n
    real(wp), intent(inout) :: a(n)
    a = a * 2.0_wp
  end subroutine double_all
end module helper_mod
"""

ASSUMED_SOURCE = """\
module assumed_mod
  use helper_mod, only: double_all, wp
  implicit none
contains
  subroutine assumed(n, a, s)
    integer :: n
    real(wp) :: a(n)
    real(wp), intent(out) :: s
    call double_all(a, n)
    s = sum(a)
  end subroutine assumed
end module assumed_mod
"""


@pytest.mark.skipif(GFORTRAN is None, reason="needs gfortran")
@pytest.mark.parametrize(
    ("uid", "source", "expected"),
    [
        ("fortran:dispatch_mod", DISPATCH, {"dispatch", "label", "tag"}),
        ("fortran:assumed_mod", ASSUMED_SOURCE, {"assumed"}),
    ],
)
def test_the_spine_compares_character_and_intent_less_dummies_bit_exact(
    tmp_path: Path, uid: str, source: str, expected: set[str]
) -> None:
    """Through gfortran and f2py: a ``len=*`` dispatch on a name, a
    character result, a character dummy the body writes, and a dummy of
    no declared intent handed to a sibling module's writer."""
    from recast.oracle.f2py import F2pyGoldenOracle
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "helper_mod.f90").write_text(HELPER)
    (root / f"{uid.split(':')[1]}.f90").write_text(source)
    workspace = tmp_path / "work"
    workspace.mkdir()
    executor = LocalExecutor()
    frontend = FortranFrontend()
    unit = {u.uid: u for u in frontend.discover(root)}[uid]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    assert candidate.deferred == [], candidate.deferred
    config = {"root": root, "fc": GFORTRAN, "trials": 4, "dims": {"n": 5}}
    ref = F2pyGoldenOracle().materialize(unit, facts, workspace, executor, config)
    assert not (ref.handle.get("ungated") or {}), ref.handle.get("ungated")
    verdict = BitexactVerifier().verify(unit, candidate, ref, workspace, executor, config)
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    assert set(verdict.metrics["subprograms"]) == expected
    assert verdict.metrics["bit_exact"] == verdict.metrics["points"] > 0
    assert not (verdict.metrics.get("ungated") or {})
