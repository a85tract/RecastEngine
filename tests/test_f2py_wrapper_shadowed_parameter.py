"""The f2py wrapper's folded constants: a name a dummy of the wrapped
procedure bears is not also declared a PARAMETER in that wrapper."""

from __future__ import annotations

from recast.oracle.f2py import wrappers_for

RECORD = {
    "module": "bounds_mod",
    "subprograms": [
        {
            "name": "configure",
            "kind": "subroutine",
            "args": [
                {"name": "num_dims", "dtype": "int32", "intent": "IN", "optional": False},
                {
                    "name": "beg",
                    "dtype": "int32",
                    "intent": "OUT",
                    "optional": False,
                    "dims": [{"lb": "1", "ub": "nb"}],
                },
            ],
        },
        {
            "name": "widen",
            "kind": "subroutine",
            "args": [
                {
                    "name": "beg",
                    "dtype": "int32",
                    "intent": "INOUT",
                    "optional": False,
                    "dims": [{"lb": "1", "ub": "num_dims"}],
                },
            ],
        },
    ],
}


def test_a_folded_constant_is_not_declared_where_a_dummy_bears_its_name() -> None:
    """The tree folds ``num_dims`` to 1 for the wrapper's PARAMETER lines;
    MFC's ``s_configure_coordinate_bounds`` also takes a dummy called
    ``num_dims``, and a name cannot be both ("PARAMETER attribute conflicts
    with DUMMY attribute"). The dummy is the name inside that wrapper; the
    constant is declared only in the wrappers where no dummy shadows it."""
    text, names = wrappers_for(RECORD, ["configure", "widen"], parameters={"num_dims": 1, "nb": 3})
    assert names == ["w_configure", "w_widen"]
    configure, widen = text.split("subroutine w_widen", 1)
    assert "integer, parameter :: nb = 3" in configure
    assert "integer, parameter :: num_dims = 1" not in configure
    assert "integer, intent(in) :: num_dims" in configure
    assert "integer, intent(out) :: beg(nb)" in configure
    assert "integer, parameter :: num_dims = 1" in widen
    assert "integer, parameter :: nb = 3" in widen
    assert "integer, intent(inout) :: beg(num_dims)" in widen
