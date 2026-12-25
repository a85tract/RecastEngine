"""Tests for the module-file renderer.

The differential holds the module body byte-identical to the pipeline over
the corpus; these pin the state-initializer forms the corpus never uses
(HUGE, EPSILON, constant division, the honest TODO), the factory shapes, the
header the differential deliberately does not compare, and the promise that
``py_lines`` in the report point at the marker lines of the finished file.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")

from recast.fortran import constants, interface
from recast.transform.numpy.modules import Modules
from recast.transform.numpy.subprograms import Subprograms
from recast.transform.profiles import PROFILES

KINDS = {"wp_r8": "float64", "wp_r4": "float32", "wp_i8": "int64"}
"""What the fixtures' own precision module would have said, supplied the way
the frontend documents: a kind the tree use-imports from a file it does not
contain."""


SOURCE = """\
module top_mod
  use precision_mod, only: r8 => wp_r8
  implicit none
  integer, parameter :: plev = 4
  real(r8) :: grid(plev, 2)
  real(r8), allocatable :: pool(:)
  integer :: count = 3
  logical :: ready = .false.
  real(r8) :: weight = 2.5_r8
  character(len=8) :: tag = 'abc'
  real(r8) :: biggest = huge(1.0_r8)
  real(r8) :: eps_v = epsilon(qmin)
  real(r8) :: ratio = 2.0_r8 / 7.0_r8
  real(r8) :: table(2) = (/ 1.5_r8, 2.5_r8 /)
  integer :: unset
  real(r8) :: mystery = sin(1.0_r8)
  real(r8) :: gamma_eos
  logical :: flag_eos
  character(len=4) :: label_eos
  integer, allocatable :: nalloc
  real(r8) :: pars(npars)
  real(r8) :: pars2(0:npars, plev)
  real(r8) :: coef(2, 3) = reshape( (/ 1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0, 6.0d0 /), (/ 2, 3 /) )
  integer :: ordered(2, 2) = reshape( (/ 1, 2, 3, 4 /), (/ 2, 2 /), order = (/ 2, 1 /) )

  type cell_t
    real(r8) :: buf(3)
    integer :: id
    character(len=6) :: label
  end type cell_t
  type(cell_t) :: cells(plev)
  type(cell_t) :: mesh(2, 3)
  type(other_t) :: elsewhere(2)

contains

  subroutine touch(x)
    real(r8), intent(inout) :: x
    x = x + 1.0_r8
  end subroutine touch
end module top_mod
"""


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("mod") / "top_mod.f90"
    path.write_text(SOURCE)
    return path


@pytest.fixture(scope="module")
def renderer(source: Path) -> Modules:
    return Modules(
        subprograms=Subprograms(
            record=interface.extract(source, kind_assumptions=KINDS),
            constants=constants.extract(source),
            profile=PROFILES["ifx"],
        ),
        companion_imports=("import sibling_numpy as _sib",),
    )


@pytest.fixture(scope="module", autouse=True)
def companion_sizes(renderer: Modules) -> None:
    """``npars`` is a parameter of a module the fixture would use-import:
    the emitter spells it the way every use-imported name is spelled."""
    renderer.subprograms.companion_globals["npars"] = "_sizes.NPARS"


# --- module state ------------------------------------------------------------


def test_array_state_becomes_a_zero_buffer(source: Path, renderer: Modules) -> None:
    """Extents spelled with module parameters or digits render; the buffer is
    zeros because the module's init routine fills it (Fortran SAVE)."""
    body, _ = renderer.body(renderer._subprogram_nodes(source))
    assert "grid = np.zeros((PLEV, 2,), dtype=np.float64)  # module array state" in body
    assert "pool = None  # allocatable/assumed module array, set by init" in body


def test_save_initializers_render_by_form(source: Path, renderer: Modules) -> None:
    body, _ = renderer.body(renderer._subprogram_nodes(source))
    tail = "  # module state (%s), Fortran save-init"
    assert "count = 3" + tail % "int32" in body
    assert "ready = False" + tail % "bool" in body
    assert "weight = np.float64('2.5')" + tail % "float64" in body
    # A ``character(len=8)`` holds eight characters from the start.
    assert "tag = 'abc     '" + tail % "str" in body
    assert "biggest = np.finfo(np.float64).max  # HUGE(real(r8))" + tail % "float64" in body
    assert "eps_v = np.finfo(np.float64).eps  # EPSILON" + tail % "float64" in body
    assert "ratio = np.float64(0.2857142857142857)" + tail % "float64" in body
    assert (
        "table = np.array([np.float64('1.5'), np.float64('2.5')], dtype=np.float64)"
        ".reshape((2,), order='F')  # module array state (save-init)"
    ) in body


def test_an_unrecognized_initializer_is_deferred_not_guessed(
    source: Path, renderer: Modules
) -> None:
    """``sin(1.0_r8)`` is a constant expression Fortran folds at compile
    time; guessing its value here would bake in a rounding nobody checked.
    The binding stays ``None`` so the module imports, and the refusal is
    RECORDED as deferred work -- a comment alone let ``allocated(x)`` read
    "never allocated" with nothing anywhere saying the translation is
    incomplete."""
    body, report = renderer.body(renderer._subprogram_nodes(source))
    assert any(
        line.startswith("mystery = None  # AGENT_QUEUE: module-state initializer not renderable")
        for line in body
    )
    assert not any("TODO" in line and "mystery" in line for line in body)
    deferred = [entry for entry in report if entry["key"] == "module-state:mystery"]
    assert len(deferred) == 1
    assert deferred[0]["status"] == "agent_queue"
    assert deferred[0]["block"] == "S001"
    assert "SIN(1.0_r8)" in deferred[0]["reason"]
    # A binding the renderer CAN honour is not deferred.
    assert "unset = np.int32(0)  # module state (int32), zero until set by init" in body
    assert not any(entry["key"] == "module-state:unset" for entry in report)


def test_an_uninitialised_scalar_is_static_storage_at_zero(source: Path, renderer: Modules) -> None:
    """A plain module scalar with no initializer -- a namelist variable, a
    value an init routine sets -- exists at its declared type from the
    start and holds a zero, as the reference's SAVE storage does. ``None``
    reached the first kernel that read it as a TypeError. An allocatable
    scalar starts unallocated and stays ``None``."""
    body, report = renderer.body(renderer._subprogram_nodes(source))
    assert "gamma_eos = np.float64(0.0)  # module state (float64), zero until set by init" in body
    assert "flag_eos = False  # module state (bool), zero until set by init" in body
    assert "label_eos = '    '  # module state (str), set by init" in body
    assert "nalloc = None  # module state (int32), set by init" in body
    assert not any(entry["key"].startswith("module-state:gamma_eos") for entry in report)


def test_an_explicit_shape_array_sized_by_a_companion_parameter(
    source: Path, renderer: Modules
) -> None:
    """``pars(npars)`` with ``npars`` from a used module is static storage
    at that extent, spelled through the companion's import; a lower bound
    other than 1 widens the extent."""
    body, _ = renderer.body(renderer._subprogram_nodes(source))
    assert "pars = np.zeros((_sizes.NPARS,), dtype=np.float64)  # module array state" in body
    assert (
        "pars2 = np.zeros(((_sizes.NPARS) - (0) + 1, PLEV,), dtype=np.float64)"
        "  # module array state"
    ) in body


def test_a_reshape_table_folds_column_major(source: Path, renderer: Modules) -> None:
    """RESHAPE of a constructor to the declared shape is the table in
    column-major order; an ORDER= this does not fold is refused, not
    guessed."""
    body, report = renderer.body(renderer._subprogram_nodes(source))
    assert (
        "coef = np.array([np.float64('1.0e0'), np.float64('2.0e0'), np.float64('3.0e0'), "
        "np.float64('4.0e0'), np.float64('5.0e0'), np.float64('6.0e0')], dtype=np.float64)"
        ".reshape((2, 3,), order='F')  # module array state (save-init)"
    ) in body
    assert any(line.startswith("ordered = None  # AGENT_QUEUE:") for line in body)
    assert any(entry["key"] == "module-state:ordered" for entry in report)


# --- factories ---------------------------------------------------------------


def test_a_derived_type_gets_a_factory(source: Path, renderer: Modules) -> None:
    body, _ = renderer.body(renderer._subprogram_nodes(source))
    at = body.index("def _make_cell_t():")
    assert body[at + 1 : at + 7] == [
        '    """factory for type(cell_t) (components per Derived_Type_Def)."""',
        "    o = _new_derived()",
        "    o.buf = np.zeros((3,))",
        "    o.id = 0",
        "    o.label = '      '",
        "    return o",
    ]


def test_a_derived_type_module_array_is_records_at_the_declared_shape(
    source: Path, renderer: Modules
) -> None:
    """An explicit-shape module array of a derived type holds a record per
    element from the start (Phantom's ``warningdb(maxwarningdb)``, whose
    first write is ``warningdb(j)%wherefrom = ''``); a float64 zero buffer
    there was the one typed zero that did not follow the declared type. A
    type nothing here defines still gets a bare record per element."""
    body, report = renderer.body(renderer._subprogram_nodes(source))
    assert (
        "cells = _derived_records(_make_cell_t, (PLEV,))  # module array state "
        "(UNKNOWN(TYPE(CELL_T))), records set by init"
    ) in body
    assert (
        "mesh = _derived_records(_make_cell_t, (2, 3,))  # module array state "
        "(UNKNOWN(TYPE(CELL_T))), records set by init"
    ) in body
    assert (
        "elsewhere = _derived_records(_new_derived, (2,))  # module array state "
        "(UNKNOWN(TYPE(OTHER_T))), records set by init"
    ) in body
    assert not any(entry["key"] in ("module-state:cells", "module-state:mesh") for entry in report)


# --- the header --------------------------------------------------------------


def test_the_header_carries_imports_runtime_and_signatures(renderer: Modules) -> None:
    header = renderer.header()
    assert "import numpy as np" in header
    assert "from constants import *" in header
    assert "import sibling_numpy as _sib" in header
    assert "_RUNTIME = {'abort_msg': None}" in header
    assert "_LIBM_STRICT" in header  # the runtime rode along whole
    assert "def _fstr_eq" in header  # ...including the shim the pipeline strips
    sigs_line = next(line for line in header.splitlines() if line.startswith("_SIGNATURES = "))
    table = ast.literal_eval(sigs_line.removeprefix("_SIGNATURES = "))
    assert table["touch"]["args"][0] == {
        "name": "x",
        "dtype": "float64",
        "intent": "INOUT",
        "optional": False,
    }


def test_the_rendered_file_is_valid_python(source: Path, renderer: Modules) -> None:
    text, _ = renderer.render(source)
    compile(text, "top_mod_numpy.py", "exec")


def test_py_lines_point_at_the_markers_of_the_finished_file(
    source: Path, renderer: Modules
) -> None:
    """The numbers are scanned back out of the final text, not accumulated
    during emission, so they cannot drift from the file they describe."""
    text, report = renderer.render(source)
    lines = text.splitlines()
    assert any(entry["block"] == "S001" for entry in report)
    for entry in report:
        first, last = entry["py_lines"]
        if entry["block"] == "S001":
            # Module state carries no block marker: its entry points at the
            # one module-scope line that says it was refused.
            assert first == last
            assert lines[first - 1].startswith(f"{entry['subprogram']} = None  # AGENT_QUEUE: ")
            continue
        assert lines[first - 1].startswith(f"    # {entry['block']} <- ")
        assert last >= first


# --- procedures declared here and defined nowhere ----------------------------


INTERFACE_ONLY = """\
module libwrap
  implicit none
  interface
    subroutine dgesv(n, nrhs, a, lda, ipiv, b, ldb, info)
      integer :: info, lda, ldb, n, nrhs
      integer :: ipiv(*)
      double precision :: a(lda,*), b(ldb,*)
    end subroutine
    subroutine dsyevd(jobz, uplo, n, a, lda, w, info)
      character :: jobz, uplo
      integer :: info, lda, n
      double precision :: a(lda,*), w(*)
    end subroutine
    subroutine touch(x)
      double precision :: x
    end subroutine
  end interface
end module libwrap
"""


@pytest.fixture(scope="module")
def libwrap(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("libwrap") / "libwrap.f90"
    path.write_text(INTERFACE_ONLY)
    return path


def test_a_declared_procedure_recast_can_supply_is_defined_here(
    libwrap: Path, source: Path
) -> None:
    """``use lapack, only: dgesv`` binds an interface-only declaration like a
    module procedure, so a caller is emitted as ``_lapack.dgesv(...)`` -- into
    a file that had nothing of the name in it, because the bodies are in a
    library this build does not link. ``recast.references`` supplies one, and
    the reference build compiles its Fortran twin, so the call means the same
    thing on both sides.

    Only the names it has an implementation for: ``dsyevd`` is still
    declared, still undefined, and still disclaims its callers in the oracle.
    ``touch`` is defined by a sibling in this build, so nothing is missing.
    """
    renderer = Modules(
        subprograms=Subprograms(
            record=interface.extract(libwrap, kind_assumptions=KINDS),
            constants=constants.extract(libwrap),
            profile=PROFILES["gfortran"],
            companions=(interface.extract(source, kind_assumptions=KINDS),),
        ),
    )
    text, _ = renderer.render(libwrap)
    compile(text, "libwrap_numpy.py", "exec")
    assert "\ndef dgesv(" in text
    assert "\ndef dsyevd(" not in text
    assert "\ndef touch(" not in text


CONSTANT_SETTER = """\
module method_mod
  implicit none
  private
  public :: init_method, scaled, method_default
  integer, parameter :: method_default = 2
  integer :: method
  integer :: other
contains
  subroutine init_method()
    method = method_default
  end subroutine init_method
  real(8) function scaled( x )
    real(8), intent(in) :: x
    scaled = x * method + other
  end function scaled
end module method_mod
"""


def test_constant_state_starts_at_the_setters_constant(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """``method`` has no initializer, and the honest rendering of that is
    ``None`` -- which the first ``select case`` on it would read. But one
    public argument-less setter fixes it to a module parameter and nothing
    else writes it (the record's ``constant_state``), so the module starts
    it there, saying whose value that is. ``other``, with no setter, keeps
    the ``None``."""
    path = tmp_path_factory.mktemp("constant") / "method_mod.f90"
    path.write_text(CONSTANT_SETTER)
    renderer = Modules(
        subprograms=Subprograms(
            record=interface.extract(path, kind_assumptions=KINDS),
            constants=constants.extract(path),
            profile=PROFILES["ifx"],
        ),
    )
    body, report = renderer.body(renderer._subprogram_nodes(path))
    assert (
        "method = METHOD_DEFAULT  # module state (int32), what init_method sets it to "
        "and nothing else writes"
    ) in body
    assert "other = np.int32(0)  # module state (int32), zero until set by init" in body
    assert not any(entry["key"].startswith("module-state:") for entry in report)


HOURS_PARAMETERS = """\
module hours_mod
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  real(r8), parameter :: secs = 5400.0_r8
  real(r8), parameter :: per_hour = 3600.0_r8
  integer, parameter :: isecs = 86400
contains
  subroutine noop(y)
    integer, intent(out) :: y
    integer, parameter :: hours = nint(secs / 3600.0_r8)
    integer, parameter :: hours_too = nint(secs / per_hour)
    integer, parameter :: quarter = isecs / 4
    integer, parameter :: mixed = isecs / 4 + nint(secs / per_hour)
    y = hours + hours_too + quarter + mixed
  end subroutine noop
end module hours_mod
"""


def test_an_integer_parameters_real_quotients_stay_real(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """An integer parameter's initializer is not an integer expression
    throughout, only its result is. ``nint(secs / 3600.0_r8)`` is 2 in
    Fortran (1.5 rounded); every quotient made integer division, it was
    ``nint(1)``. A quotient under a real-taking intrinsic, or with a real
    literal (hoisted or not) or a REAL parameter as an operand, is real
    division; ``isecs / 4`` is still the integer one, in a larger expression
    too (#59)."""
    import re

    path = tmp_path_factory.mktemp("hours") / "hours_mod.f90"
    path.write_text(HOURS_PARAMETERS)
    renderer = Modules(
        subprograms=Subprograms(
            record=interface.extract(path, kind_assumptions=KINDS),
            constants=constants.extract(path),
            profile=PROFILES["ifx"],
        ),
    )
    body, _report = renderer.body(renderer._subprogram_nodes(path))
    text = "\n".join(body)
    assert re.search(r"hours = _f_nint\(SECS / F_3600P0\)", text), text
    assert "hours_too = _f_nint(SECS / PER_HOUR)" in text
    assert re.search(r"quarter = _f_int_div\(ISECS, (4|I_4)\)", text), text
    assert re.search(r"mixed = _f_int_div\(ISECS, (4|I_4)\) \+ _f_nint\(SECS / PER_HOUR\)", text)
