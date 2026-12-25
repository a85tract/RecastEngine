"""The run's toolchain reaches the oracles that compile.

``fc`` at the top level of the config names the Fortran compiler for the run.
The oracle stages read their own table only, so CISM's reference compiled
with the system gfortran while the config named a conda one (the meson log
said ``gcc 15.2.0 "GNU Fortran (Ubuntu ...)"``), and naming ``fc`` under the
stage instead made f2py link the extension with the system ``cc`` against
the conda toolchain's search dirs: ``cannot find /lib64/libm.so.6`` (the
sysroot's libm linker script). The top-level ``fc`` now reaches both golden
oracles, a ``cc`` may be set beside it, and without one the C compiler is
taken from beside ``fc`` when a matching ``gcc`` sits there.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
from pathlib import Path

import pytest

pytest.importorskip("fparser", reason="needs recast-engine[fortran]")
pytest.importorskip("numpy", reason="needs recast-engine[translate]")

from recast.errors import ConfigError, OracleUnavailable
from recast.oracle.f2py import F2pyGoldenOracle, _toolchain_cc
from recast.phases import _resolved_stage_config
from recast.plugins.executor import JobResult
from recast.plugins.recipe import Stage
from recast.recipes import BUILTIN, golden_toolchain
from tests._f2py_trees import _split_tree

GFORTRAN = shutil.which("gfortran")
MESON = importlib.util.find_spec("mesonbuild") is not None


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _recording_toolchain(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A ``gfortran`` and a ``gcc`` that record having been called and hand
    over to the real ones."""
    bin_dir = tmp_path / "toolchain" / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "calls.log"
    real_gcc = shutil.which("gcc") or shutil.which("cc") or "cc"
    fc = _script(
        bin_dir / "gfortran", f'echo "gfortran $@" >> "{log}"\nexec "{GFORTRAN or "gfortran"}" "$@"'
    )
    _script(bin_dir / "gcc", f'echo "gcc $@" >> "{log}"\nexec "{real_gcc}" "$@"')
    return fc, bin_dir / "gcc", log


# --- the config plumbing -----------------------------------------------------


def test_a_top_level_fc_reaches_both_golden_oracles_and_nothing_else() -> None:
    config = {"fc": "/opt/toolchain/bin/gfortran", "cc": "/opt/toolchain/bin/gcc"}
    assert golden_toolchain(config, "f2py-golden") == config
    assert golden_toolchain(config, "f2py-golden-flat") == config
    assert golden_toolchain(config, "numpy-anchor") == {}
    assert golden_toolchain(config, "translate.numpy") == {}
    assert golden_toolchain({"fc": None}, "f2py-golden") == {}

    for plugin in ("f2py-golden", "f2py-golden-flat"):
        assert _resolved_stage_config(Stage("oracle", plugin), config) == config
    assert _resolved_stage_config(Stage("transform", "translate.numpy"), config) == {}
    # The stage's own table still wins where an operator wrote both.
    both = {"fc": "/opt/a/gfortran", "stages": {"f2py-golden": {"fc": "/opt/b/gfortran"}}}
    assert _resolved_stage_config(Stage("oracle", "f2py-golden"), both) == {"fc": "/opt/b/gfortran"}
    with pytest.raises(ConfigError, match="contradicts compiler_semantics"):
        _resolved_stage_config(
            Stage("oracle", "f2py-golden"), {"fc": "ifx", "compiler_semantics": "gfortran"}
        )


def test_the_transform_lowers_under_the_top_level_fc_too() -> None:
    """The recipe binds the transform's profile to the oracle's compiler;
    the top-level ``fc`` is that compiler when the stage names none."""
    translate = BUILTIN["translate"]()

    def lowering(config: dict[str, object]) -> dict[str, object]:
        (stage,) = [s for s in translate.stages(config) if s.kind == "transform"]
        return stage.config

    assert lowering({"fc": "ifx"}) == {"profile": "ifx"}
    assert lowering({"fc": "ifx", "stages": {"f2py-golden": {"fc": "gfortran"}}}) == {
        "profile": "gfortran"
    }
    # A compiler spelled as a path still leaves the transform its default
    # rather than guessing (see ``test_contract``).
    assert lowering({"fc": "/opt/bin/gfortran-13"}) == {}


def test_the_run_hands_the_oracle_the_top_level_fc(tmp_path: Path) -> None:
    """Through ``run_recipe`` -- the CLI's path -- not only the phased one."""
    from recast.model import Confidence, OracleRef, Verdict
    from recast.plugins.oracle import Oracle
    from recast.plugins.verifier import Verifier
    from recast.registry import REGISTRY, Registry
    from recast.run import run_recipe

    seen: dict[str, object] = {}

    class SpyOracle(Oracle):
        name = "f2py-golden"
        cost = "build"

        def key(self, unit, facts, config):
            return "spy"

        def materialize(self, unit, facts, workspace, executor, config):
            seen.update(config)
            return OracleRef(unit=unit.uid, oracle=self.name, key="spy", handle={})

    class Passing(Verifier):
        name = "differential.bitexact"
        provides = Confidence.BIT_EXACT

        def verify(self, unit, candidate, oracle, workspace, executor, config) -> Verdict:
            return Verdict(
                unit=unit.uid,
                candidate=candidate.digest(),
                verifier=self.name,
                confidence=Confidence.BIT_EXACT,
                detail=f"saw oracle {oracle.oracle}",
            )

    registry = Registry()
    # The real plugins for every slot but the two spied on; entry-point
    # discovery would add the real oracle back, so every kind is marked as
    # already discovered (as ``test_run`` does).
    registry._loaded.update(
        {"executor", "frontend", "transform", "oracle", "verifier", "store", "recipe"}
    )
    registry.register("oracle", "f2py-golden", SpyOracle)
    registry.register("verifier", "differential.bitexact", Passing)
    for kind, name in (
        ("executor", "local"),
        ("frontend", "fortran"),
        ("transform", "translate.numpy"),
        ("verifier", "static.rwset"),
        ("verifier", "symbolic.notary"),
        ("store", "fs-evidence"),
    ):
        registry.register(kind, name, REGISTRY.get(kind, name))
    (tmp_path / "tree").mkdir()
    _unit, _facts = _split_tree(tmp_path / "tree")
    run_recipe(
        BUILTIN["translate"](),
        tmp_path / "tree",
        {"fc": "/opt/toolchain/bin/gfortran", "output": str(tmp_path / "out")},
        registry=registry,
    )
    assert seen.get("fc") == "/opt/toolchain/bin/gfortran"


# --- the C compiler ----------------------------------------------------------


def test_the_c_compiler_is_the_operators_or_the_one_beside_fc(tmp_path: Path) -> None:
    fc, gcc, _log = _recording_toolchain(tmp_path)
    assert _toolchain_cc(str(fc)) == str(gcc)
    assert _toolchain_cc(str(fc), "/opt/other/cc") == "/opt/other/cc"
    # A gfortran with no gcc beside it: nothing is guessed.
    alone = tmp_path / "alone" / "bin"
    alone.mkdir(parents=True)
    _script(alone / "gfortran", "exit 0")
    assert _toolchain_cc(str(alone / "gfortran")) is None
    # A prefixed cross toolchain is spelled the same way.
    cross = tmp_path / "cross" / "bin"
    cross.mkdir(parents=True)
    _script(cross / "x86_64-conda-linux-gnu-gfortran", "exit 0")
    _script(cross / "x86_64-conda-linux-gnu-gcc", "exit 0")
    assert _toolchain_cc(str(cross / "x86_64-conda-linux-gnu-gfortran")) == str(
        cross / "x86_64-conda-linux-gnu-gcc"
    )
    assert _toolchain_cc(str(tmp_path / "missing" / "gfortran")) is None


class _CaptureBuild:
    name = "capture"

    def __init__(self) -> None:
        self.job = None

    def run(self, job):
        if "numpy.f2py" not in job.argv:
            for at, token in enumerate(job.argv):
                if token == "-o":
                    (job.cwd / job.argv[at + 1]).write_bytes(b"")
            return JobResult(0, "", "")
        self.job = job
        raise OracleUnavailable("captured before execution")


def test_the_f2py_job_carries_the_toolchain_in_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fc, gcc, _log = _recording_toolchain(tmp_path)
    (tmp_path / "tree").mkdir()
    unit, facts = _split_tree(tmp_path / "tree")
    monkeypatch.setattr("recast.oracle.f2py._compiler_version", lambda _compiler: "test-fc 1")
    capture = _CaptureBuild()
    with pytest.raises(OracleUnavailable, match="captured before execution"):
        F2pyGoldenOracle().materialize(
            unit, facts, tmp_path / "work", capture, {"root": tmp_path / "tree", "fc": str(fc)}
        )
    assert capture.job is not None
    assert capture.job.env["FC"] == str(fc)
    assert capture.job.env["CC"] == str(gcc)

    capture = _CaptureBuild()
    with pytest.raises(OracleUnavailable, match="captured before execution"):
        F2pyGoldenOracle().materialize(
            unit,
            facts,
            tmp_path / "work",
            capture,
            {"root": tmp_path / "tree", "fc": str(fc), "cc": "/opt/other/cc"},
        )
    assert capture.job is not None
    assert capture.job.env["CC"] == "/opt/other/cc"


@pytest.mark.skipif(GFORTRAN is None or not MESON, reason="needs gfortran and meson")
def test_the_configured_toolchain_is_the_one_that_builds(tmp_path: Path) -> None:
    """End to end through the CLI's path: a top-level ``fc`` pointing at a
    wrapper that records being called, and the ``gcc`` beside it, are what
    the reference compile and the f2py link actually run."""
    from recast.cli import main

    fc, _gcc, log = _recording_toolchain(tmp_path)
    tree = tmp_path / "tree"
    tree.mkdir()
    _unit, _facts = _split_tree(tree)
    config = tmp_path / "recast.json"
    config.write_text(
        json.dumps({"fc": str(fc), "output": str(tmp_path / "out"), "units": ["fortran:toy_split"]})
    )
    code = main(["run", "translate", str(tree), "--config", str(config)])
    assert code == 0
    calls = log.read_text()
    assert "gfortran -c -fPIC" in calls
    assert "\ngcc " in "\n" + calls
    assert not os.environ.get("CC")
