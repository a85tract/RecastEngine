"""A component of a section of an array of records is the array of it.

MARBL's ``store_diagnostics_carbon_fluxes`` reads
``interior_tendencies(marbl_tracer_indices%zoo_inds(:)%c_ind, :)``: the
``c_ind`` of every element of ``zoo_inds``, as a vector subscript. The
translation spelled it ``interior_tendencies[marbl_tracer_indices.zoo_inds[:].c_ind
- 1, :]``, an attribute of the NumPy object array (or of a list) that holds the
records, and a hosted run stopped on an ``AttributeError`` (exit 97).

``a(:)%c`` and ``a(i:j)%c%d`` -- as a value or a vector subscript -- are the
array of that component over the section, in array element order, as gfortran
evaluates them, whatever the records' Python spelling (an object array, or a
list). Defining one (``a(:)%c = 0``) defines the component of each record of
the section, in array element order.
"""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="needs recast-engine[translate]")
pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran.frontend import FortranFrontend  # noqa: E402

SOURCE = """\
module recsec_mod
  implicit none
  type inner_t
    integer :: k
  end type inner_t
  type ind_t
    integer :: c_ind
    integer :: fe_ind
    type(inner_t) :: sub
  end type ind_t
  type indices_t
    type(ind_t), allocatable :: zoo_inds(:)
  end type indices_t
  type(ind_t) :: table(4)
contains
  subroutine table_sum(at, total)
    ! a module array of records, the elements not at ``at`` never touched
    integer, intent(in) :: at
    integer, intent(out) :: total
    table(at)%c_ind = 5
    total = sum(table(:)%c_ind) + size(table(2:3)%c_ind)
  end subroutine table_sum
  subroutine gather(idx, tend, n, total, picked, nested)
    type(indices_t), intent(in) :: idx
    integer, intent(in) :: n
    real(8), intent(in) :: tend(:, :)
    real(8), intent(out) :: total(n)
    real(8), intent(out) :: picked
    integer, intent(out) :: nested
    total = sum(tend(idx%zoo_inds(:)%c_ind, :), dim=1)
    picked = sum(tend(idx%zoo_inds(2:3)%fe_ind, 1))
    nested = sum(idx%zoo_inds(1:3:2)%sub%k)
  end subroutine gather
end module recsec_mod
"""


def _translate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> tuple[str, object]:
    from recast.transform.numpy.translate import NumpyTranslation

    root = tmp_path / "tree"
    root.mkdir()
    (root / "recsec_mod.f90").write_text(source)
    frontend = FortranFrontend(default_real="float64", buffer_out_arrays="all")
    unit = {u.uid: u for u in frontend.discover(root)}["fortran:recsec_mod"]
    facts = frontend.analyze(unit, root)
    candidate = NumpyTranslation().apply(unit, facts, {"root": root})
    out = tmp_path / "candidate"
    for relative, data in candidate.files.items():
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        (out / relative).write_bytes(data)
    path = next(out.rglob("recsec_mod_numpy.py"))
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("recsec_mod_numpy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return path.read_text(), module


def _records(spelling: str) -> object:
    made = [
        types.SimpleNamespace(
            c_ind=np.int32(c), fe_ind=np.int32(f), sub=types.SimpleNamespace(k=np.int32(k))
        )
        for c, f, k in [(4, 1, 10), (2, 3, 20), (5, 2, 40)]
    ]
    if spelling == "list":
        return made
    array = np.empty((3,), dtype=object)
    for k, r in enumerate(made):
        array[k] = r
    return array


@pytest.mark.parametrize("spelling", ["object array", "list"])
def test_a_component_of_a_section_of_records_is_an_array(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    text, module = _translate(tmp_path, monkeypatch, SOURCE)
    assert ".zoo_inds[:].c_ind" not in text, text
    tend = np.asfortranarray(np.arange(1.0, 13.0).reshape(6, 2, order="F"))
    idx = types.SimpleNamespace(zoo_inds=_records(spelling))
    total, picked, nested = module.gather(idx, tend, 2, np.zeros(2))
    # gfortran: rows 4, 2, 5 summed per column; rows 3 and 2 of column 1;
    # elements 1 and 3's sub%k
    assert np.asarray(total).tolist() == tend[[3, 1, 4], :].sum(axis=0).tolist()
    assert float(picked) == tend[2, 0] + tend[1, 0]
    assert int(nested) == 50


@pytest.mark.parametrize("spelling", ["object array", "list"])
def test_a_component_of_a_section_of_records_is_defined_record_by_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    # WAVEWATCH III's gsu_create: ``PTR%B(:,:)%N = 0`` before each pass
    source = SOURCE.replace(
        "    nested = sum(idx%zoo_inds(1:3:2)%sub%k)\n",
        "    nested = sum(idx%zoo_inds(1:3:2)%sub%k)\n  end subroutine gather\n"
        "  subroutine reset(idx)\n    type(indices_t), intent(inout) :: idx\n"
        "    idx%zoo_inds(2:3)%sub%k = idx%zoo_inds(1:2)%fe_ind\n"
        "    idx%zoo_inds(:)%c_ind = 0\n",
    )
    text, module = _translate(tmp_path, monkeypatch, source)
    assert "a component of a section of an array of records, defined" not in text
    idx = types.SimpleNamespace(zoo_inds=_records(spelling))
    out = module.reset(idx)
    records = list((out if out is not None else idx).zoo_inds)
    assert [int(r.c_ind) for r in records] == [0, 0, 0]
    assert [int(r.sub.k) for r in records] == [10, 1, 3]
    assert [int(r.fe_ind) for r in records] == [1, 3, 2]


def test_a_section_of_a_module_array_of_records_builds_its_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module array of records (``_Records``) builds an element the first
    time it is read: the section's untouched elements are records, not the
    ``None`` the buffer holds until then."""
    text, module = _translate(tmp_path, monkeypatch, SOURCE)
    assert "_derived_records(" in text
    assert int(module.table_sum(3)) == 5 + 2
