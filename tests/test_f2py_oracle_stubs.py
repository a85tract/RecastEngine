"""A stub module whose source is in the tree is compiled into the reference.

The reference is the untouched Fortran; stubbing is a candidate-side notion
(the translation answers a call into the stub with ``pass``). The plain
oracle compiled only the companions the frontend resolved, and the frontend
skips a stubbed module -- so CISM's every unit that ``use glimmer_log``
stopped at ``Fatal Error: Cannot open module file 'glimmer_log.mod'`` with
``glimmer_log.f90`` sitting in the tree, and WW3 lost ``w3pro3md`` the same
way over ``w3timemd``. Nor could ``extra_sources`` supply the module: the
companions are compiled first, and a companion that uses the stub fails
before the extras are reached.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.errors import OracleUnavailable
from recast.executors.local import LocalExecutor
from recast.fortran.frontend import FortranFrontend
from recast.oracle.f2py import F2pyGoldenOracle, companion_sources
from recast.plugins.executor import JobResult

GFORTRAN = shutil.which("gfortran")
MESON = importlib.util.find_spec("mesonbuild") is not None

KINDS = """\
module kinds_mod
  implicit none
  integer, parameter :: dp = kind(1.0d0)
end module kinds_mod
"""

# The stub: a logger the translation answers with ``pass``. It uses the
# kinds module, so it has to be compiled after it.
LOGGER = """\
module log_mod
  use kinds_mod, only: dp
  implicit none
  integer :: log_unit = 6
contains
  subroutine write_log(msg, value)
    character(len=*), intent(in) :: msg
    real(dp), intent(in) :: value
    write(log_unit, *) msg, value
  end subroutine write_log
end module log_mod
"""

# A companion that itself uses the stub: it has to be compiled after the
# stub, which no "companions, then extras" order can arrange.
HELPER = """\
module helper_mod
  use kinds_mod, only: dp
  use log_mod, only: write_log
  implicit none
contains
  function doubled(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = 2.0_dp * x
    if (x < 0.0_dp) call write_log('negative', x)
  end function doubled
end module helper_mod
"""

UNIT = """\
module physics_mod
  use kinds_mod, only: dp
  use helper_mod, only: doubled
  use log_mod, only: write_log
  implicit none
contains
  subroutine scale_all(n, a, x)
    integer, intent(in) :: n
    real(dp), intent(in) :: a
    real(dp), intent(inout) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = doubled(a) * x(i)
    end do
    if (n < 0) call write_log('empty', a)
  end subroutine scale_all
end module physics_mod
"""


def _tree(tmp_path: Path):
    (tmp_path / "kinds_mod.f90").write_text(KINDS)
    (tmp_path / "log_mod.f90").write_text(LOGGER)
    (tmp_path / "helper_mod.f90").write_text(HELPER)
    (tmp_path / "physics_mod.f90").write_text(UNIT)
    frontend = FortranFrontend(stub_modules=["log_mod"])
    unit = next(u for u in frontend.discover(tmp_path) if u.uid == "fortran:physics_mod")
    return unit, frontend.analyze(unit, tmp_path)


class _CaptureBuild:
    """Records every job; the reference compiles are reported as having
    succeeded and the f2py job stops the run."""

    name = "capture"

    def __init__(self) -> None:
        self.jobs: list[object] = []

    def run(self, job):
        self.jobs.append(job)
        if "numpy.f2py" not in job.argv:
            for at, token in enumerate(job.argv):
                if token == "-o":
                    (job.cwd / job.argv[at + 1]).write_bytes(b"")
            return JobResult(0, "", "")
        raise OracleUnavailable("captured before execution")


def test_the_frontend_leaves_the_stub_out_of_the_companions(tmp_path: Path) -> None:
    """The premise: the facts name the kinds and helper modules and not the
    stub, which is why the build cannot take its list from them alone."""
    _unit, facts = _tree(tmp_path)
    assert facts.provenance["stub_modules"] == ["log_mod"]
    assert companion_sources(facts, tmp_path) == [
        (tmp_path / "kinds_mod.f90").resolve(),
        (tmp_path / "helper_mod.f90").resolve(),
    ]


def test_the_reference_compiles_the_stub_in_dependency_order(tmp_path: Path) -> None:
    """The stub's source goes into the build between the module it uses and
    the companion that uses it: one order over the whole closure."""
    unit, facts = _tree(tmp_path)
    oracle = F2pyGoldenOracle()
    assert oracle.reference_sources(facts, tmp_path, {}) == [
        (tmp_path / "kinds_mod.f90").resolve(),
        (tmp_path / "log_mod.f90").resolve(),
        (tmp_path / "helper_mod.f90").resolve(),
    ]
    capture = _CaptureBuild()
    with pytest.raises(OracleUnavailable, match="captured before execution"):
        oracle.materialize(unit, facts, tmp_path / "work", capture, {"root": tmp_path})
    compiles = [job for job in capture.jobs if "numpy.f2py" not in job.argv]
    staged = [token for job in compiles for token in job.argv if token.startswith("sources/")]
    assert staged == [
        "sources/source_0000.f90",
        "sources/source_0001.f90",
        "sources/source_0002.f90",
        "sources/source_0003.f90",
    ]
    stage = compiles[0].cwd
    assert "module log_mod" in (stage / "sources/source_0001.f90").read_text()
    assert "module physics_mod" in (stage / "sources/source_0003.f90").read_text()


def test_a_module_an_extra_source_defines_is_not_taken_from_the_tree(tmp_path: Path) -> None:
    """An operator who hands the build a stand-in for the stub from outside
    the tree has chosen it over the tree's own file; both would be two
    definitions of one module."""
    _unit, facts = _tree(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-extras"
    outside.mkdir()
    (outside / "quiet_log.f90").write_text(LOGGER.replace("write(log_unit, *) msg, value", ""))
    config = {"root": tmp_path, "extra_sources": [str(outside / "quiet_log.f90")]}
    assert F2pyGoldenOracle().reference_sources(facts, tmp_path, config) == [
        (tmp_path / "kinds_mod.f90").resolve(),
        (tmp_path / "helper_mod.f90").resolve(),
    ]


def test_the_stub_moves_the_cache_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stub is part of the build, so its bytes are part of the key."""
    unit, facts = _tree(tmp_path)
    monkeypatch.setattr("recast.oracle.f2py._compiler_version", lambda _compiler: "test-fc 1")
    before = F2pyGoldenOracle().key(unit, facts, {"root": tmp_path})
    (tmp_path / "log_mod.f90").write_text(LOGGER.replace("log_unit = 6", "log_unit = 0"))
    assert F2pyGoldenOracle().key(unit, facts, {"root": tmp_path}) != before


@pytest.mark.skipif(GFORTRAN is None or not MESON, reason="needs gfortran and meson")
def test_a_unit_over_a_stubbed_sibling_gets_a_reference(tmp_path: Path) -> None:
    unit, facts = _tree(tmp_path)
    workspace = tmp_path / "work"
    workspace.mkdir()
    ref = F2pyGoldenOracle().materialize(
        unit, facts, workspace, LocalExecutor(), {"root": tmp_path, "fc": GFORTRAN}
    )
    assert ref.handle["wrappers"] == {"scale_all": "w_scale_all"}
