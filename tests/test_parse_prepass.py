"""The source normalisations ``recast.fortran._parse`` applies before fparser.

Each one rewrites a construct fparser2 0.2.5 rejects into the equivalent it
accepts, without moving a line: the analysis reports line numbers, and a
rewrite that shifted them would make every deferred site name the wrong
line of the source.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran import interface
from recast.fortran._parse import _split_type_bound_lists, f03, parse, walk

FUEL_CLASSES = """\
module fuel_classes_mod
  implicit none
  private
  type :: fuel_classes_type
    integer, private :: twigs_i = 1
    integer, private :: trunks_i = 4
    procedure(sizer), pointer, nopass :: size_a, size_b
    contains
    procedure :: twigs, small_branches, trunks   ! a list, as compilers take it
    procedure, private :: dead_leaves, live_grass
    procedure :: alias_one => twigs, alias_two => trunks
    procedure :: lone
  end type fuel_classes_type
  abstract interface
    integer function sizer()
    end function sizer
  end interface
  type(fuel_classes_type), public :: fuel_classes
contains
  integer function twigs(this)
    class(fuel_classes_type), intent(in) :: this
    twigs = this%twigs_i
  end function twigs
  integer function small_branches(this)
    class(fuel_classes_type), intent(in) :: this
    small_branches = 2
  end function small_branches
  integer function trunks(this)
    class(fuel_classes_type), intent(in) :: this
    trunks = this%trunks_i
  end function trunks
  integer function dead_leaves(this)
    class(fuel_classes_type), intent(in) :: this
    dead_leaves = 5
  end function dead_leaves
  integer function live_grass(this)
    class(fuel_classes_type), intent(in) :: this
    live_grass = 6
  end function live_grass
  integer function lone(this)
    class(fuel_classes_type), intent(in) :: this
    lone = 0
  end function lone
end module fuel_classes_mod
"""


def test_a_multi_binding_procedure_statement_is_split_on_its_own_line() -> None:
    """``procedure :: a, b, c`` in a type's CONTAINS part (FATES's
    FatesFuelClassesMod) is the one-binding statements it abbreviates,
    joined by ``;`` so the line keeps its number. A component declaration
    before the CONTAINS -- ``procedure(sizer), pointer :: size_a, size_b``
    -- is a list fparser reads as one, and is left alone."""
    rewritten = _split_type_bound_lists(FUEL_CLASSES)
    assert rewritten.count("\n") == FUEL_CLASSES.count("\n")
    lines = rewritten.splitlines()
    assert lines[6] == "    procedure(sizer), pointer, nopass :: size_a, size_b"
    assert lines[8] == (
        "    procedure :: twigs; procedure :: small_branches; procedure :: trunks"
        " ! a list, as compilers take it"
    )
    assert lines[9] == "    procedure, private :: dead_leaves; procedure, private :: live_grass"
    assert lines[10] == "    procedure :: alias_one => twigs; procedure :: alias_two => trunks"
    assert lines[11] == "    procedure :: lone"


def test_the_split_source_parses_and_binds_every_name(tmp_path: Path) -> None:
    src = tmp_path / "fuel_classes_mod.f90"
    src.write_text(FUEL_CLASSES)
    tree = parse(src)
    bindings = [str(b) for b in walk(tree, f03.Specific_Binding)]
    assert bindings == [
        "PROCEDURE :: twigs",
        "PROCEDURE :: small_branches",
        "PROCEDURE :: trunks",
        "PROCEDURE, PRIVATE :: dead_leaves",
        "PROCEDURE, PRIVATE :: live_grass",
        "PROCEDURE :: alias_one => twigs",
        "PROCEDURE :: alias_two => trunks",
        "PROCEDURE :: lone",
    ]
    record = interface.extract(src)
    assert {s["name"] for s in record["subprograms"]} >= {"twigs", "trunks", "lone"}
    # Nothing after the rewritten lines moved: the module variable is still
    # declared on line 18 of the source.
    assert [s["line"] for s in record["module_state"]] == [18]


def test_a_source_without_the_construct_is_untouched() -> None:
    plain = "module m\n  type t\n    integer :: a, b\n  end type t\nend module m\n"
    assert _split_type_bound_lists(plain) is plain
