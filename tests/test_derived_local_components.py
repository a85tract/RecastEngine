"""A TYPE(...) local or record result holds its declared components.

RRTMG's McICA generator declares ``type(randomNumberSequence) ::
randomNumbers`` and fills it through ``new_RandomNumberSequence(seed)``,
a function whose result ``twister`` is a record of
``integer(kind=im), dimension(0:blockSize - 1) :: state``. Two things
went wrong in the translation:

- the type's factory left an array component whose bounds are not
  ``1:<constant>`` as ``None`` (``'NoneType' object does not support item
  assignment`` at the first ``twister%state(0) = ...``), and gave a
  constant-shaped one a float64 buffer whatever its type;
- the record result has no declaration of its own, so its component was
  indexed from 1: ``twister%state(i)`` landed on ``state(i - 1)``.

The factory now allocates a component over constant bounds (digits and
reachable constants, any lower bound) in its declared integer dtype, and
the component's bounds are found through the variable's derived type,
which a function result has too.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")
pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran.frontend import FortranFrontend  # noqa: E402

SEQUENCE = """\
module sequence_mod
  implicit none
  integer, parameter :: im = selected_int_kind(8)
  integer(kind=im), parameter :: blockSize = 8
  type seqT
    integer(kind=im) :: currentElement
    integer(kind=im), dimension(0:blockSize - 1) :: state
  end type seqT
contains
  function initialize(seed) result(tw)
    integer(kind=im), intent(in) :: seed
    type(seqT) :: tw
    integer(kind=im) :: i
    tw%state(0) = seed
    do i = 1, blockSize - 1
      tw%state(i) = 3_im * tw%state(i - 1) + i
    end do
    tw%currentElement = blockSize
  end function initialize
  function nextval(tw)
    type(seqT), intent(inout) :: tw
    integer(kind=im) :: nextval
    if (tw%currentElement >= blockSize) tw%currentElement = 0
    nextval = tw%state(tw%currentElement)
    tw%currentElement = tw%currentElement + 1
  end function nextval
  subroutine draws(seed, n, out)
    integer(kind=im), intent(in) :: seed, n
    integer(kind=im), intent(out) :: out(n)
    type(seqT) :: s
    integer(kind=im) :: k
    s = initialize(seed)
    do k = 1, n
      out(k) = nextval(s)
    end do
  end subroutine draws
end module sequence_mod
"""


def _load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, object]:
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "sequence_mod.f90").write_text(SEQUENCE)
    frontend = FortranFrontend(default_real="float64", buffer_out_arrays="all")
    unit = {u.uid: u for u in frontend.discover(root)}["fortran:sequence_mod"]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    assert candidate.deferred == [], candidate.deferred
    out = tmp_path / "candidate"
    for relative, data in candidate.files.items():
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        (out / relative).write_bytes(data)
    path = next(out.rglob("sequence_mod_numpy.py"))
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("sequence_mod_numpy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return path.read_text(), module


def _want(seed: int, n: int) -> list[int]:
    state = [seed]
    for i in range(1, 8):
        state.append(3 * state[-1] + i)
    return [state[k % 8] for k in range(n)]


def test_a_record_result_and_local_hold_a_zero_based_integer_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, module = _load(tmp_path, monkeypatch)
    factory = text.split("def _make_seqt")[1].split("return o")[0]
    assert "o.state = None" not in factory
    assert "dtype=np.int32" in factory
    record = module.initialize(5)
    assert record.state.dtype == np.int32 and record.state.shape == (8,)
    assert record.state.tolist() == _want(5, 8), "tw%state(i) is element i of 0:7"
    out = np.zeros(11, dtype=np.int32)
    got = module.draws(5, 11, out)
    values = got if isinstance(got, np.ndarray) else out
    assert values.tolist() == _want(5, 11)
