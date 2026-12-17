"""The refactor workload's plugins, on a three-file carve-out of a toy model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from recast.errors import ConfigError, OracleUnavailable
from recast.model import Candidate, Confidence, Facts, OracleRef, Patch, Unit
from recast.plugins.executor import Executor, Job, JobResult
from recast.recipes import RefactorRecipe
from recast.refactor import carve, frontend, fullmodel, manifest, numerics, pinned_run
from recast.registry import Registry
from recast.run import run_recipe
from recast.store.filesystem import FilesystemEvidenceStore

UPSTREAM = """module physics
contains
subroutine step(t, q, dt)
  real(8) :: t, q, dt
  t = t + dt*2.0d0
  q = q*0.5d0
end subroutine step
end module physics
"""

PATCH = """--- a/src/physics.F90
+++ b/src/physics.F90
@@ -3,6 +3,10 @@
 subroutine step(t, q, dt)
   real(8) :: t, q, dt
-  t = t + dt*2.0d0
+  if (.not. python_owns_step) then
+    t = t + dt*2.0d0
+  end if
+  call hook_after(t)
   q = q*0.5d0
 end subroutine step
"""

HOOKS = """module hooks
use iso_c_binding, only: c_double
contains
subroutine hook_after(t, q)
  real(8) :: t, q
  real(c_double) :: s
  integer :: k
  s = real(t, c_double)
  q = q*0.5d0
  k = k + 1
end subroutine hook_after
end module hooks
"""

REVISION = "0123456789abcdef0123456789abcdef01234567"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _tree(
    root: Path,
    *,
    patch: str = PATCH,
    hooks: str = HOOKS,
    declared: list[dict[str, str]] | None = None,
    record: dict[str, Any] | None = None,
) -> Path:
    (root / "upstream/model/src").mkdir(parents=True)
    (root / "upstream/model/src/physics.F90").write_text(UPSTREAM)
    (root / "patches").mkdir()
    (root / "patches/0001-control.patch").write_text(patch)
    (root / "support").mkdir()
    (root / "support/hooks.F90").write_text(hooks)
    (root / "carved").mkdir()
    (root / "carved/provenance.json").write_text(
        json.dumps(
            record
            or {
                "applied": {"patches/0001-control.patch": _sha(patch)},
                "installed": {"support/hooks.F90": _sha(hooks)},
                "revisions": {".": REVISION},
            }
        )
    )
    (root / "recast").mkdir()
    (root / "recast/carve.json").write_text(
        json.dumps(
            {
                "schema": manifest.SCHEMA,
                "component": "toy",
                "upstream": {"path": "upstream", "revision": REVISION, "base": "model"},
                "patches": ["patches/0001-control.patch"],
                "files": [{"source": "support/hooks.F90", "target": "src/hooks.F90"}],
                "carved": {
                    "path": "carved",
                    "provenance": "provenance.json",
                    "patches_key": "applied",
                    "files_key": "installed",
                    "revision_key": "revisions",
                },
                "numerics": {"declared": declared or []},
            }
        )
    )
    return root


def _candidate(root: Path) -> tuple[Unit, Facts, Candidate]:
    front = frontend.factory()
    (unit,) = list(front.discover(root))
    facts = front.analyze(unit, root)
    return unit, facts, carve.factory().apply(unit, facts, {"root": root})


# --- the manifest ------------------------------------------------------------


def test_the_manifest_reports_every_problem_at_once(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    data = json.loads((root / "recast/carve.json").read_text())
    data["patches"].append("/elsewhere/0002.patch")
    data["files"].append({"source": "support/missing.F90", "target": "src/x.F90"})
    data["numerics"]["declared"] = [{"file": "src/hooks.F90", "statement": "x = 1.0"}]
    (root / "recast/carve.json").write_text(json.dumps(data))
    with pytest.raises(ConfigError) as error:
        manifest.load(root)
    text = str(error.value)
    assert "must be relative" in text and "reason are required" in text


def test_a_patch_splits_into_one_section_per_file_with_its_preamble() -> None:
    text = (
        "Subject: two files\n\n"
        "diff --git a/x.F90 b/x.F90\nindex 1..2 100644\n"
        "--- a/x.F90\n+++ b/x.F90\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/y.F90 b/y.F90\nnew file mode 100644\n"
        "--- /dev/null\n+++ b/y.F90\n@@ -0,0 +1 @@\n+c\n"
    )
    sections = manifest.split_patch(text)
    assert [path for path, _ in sections] == ["x.F90", "y.F90"]
    assert "".join(section for _, section in sections) == text
    assert sections[1][1].startswith("diff --git a/y.F90")


# --- frontend and transform --------------------------------------------------


def test_the_carve_is_one_unit_and_a_reproducible_candidate(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    unit, _facts, candidate = _candidate(root)
    assert unit.uid == "component:toy" and unit.kind == "component"
    assert [str(p.target) for p in candidate.patches] == ["model/src/physics.F90"]
    assert list(candidate.files) == [Path("model/src/hooks.F90")]
    assert candidate.notes["carve"]["patches"][0]["sha256"] == _sha(PATCH)
    assert not candidate.deferred
    assert _candidate(root)[2].digest() == candidate.digest()


def test_bytes_edited_after_analysis_are_not_carved_under_the_old_hash(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    front = frontend.factory()
    (unit,) = list(front.discover(root))
    facts = front.analyze(unit, root)
    (root / "support/hooks.F90").write_text(HOOKS + "! edited\n")
    with pytest.raises(ConfigError, match="changed after the frontend read it"):
        carve.factory().apply(unit, facts, {"root": root})


# --- static.no-numerics-moved -------------------------------------------------


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("  t = t + dt*2.0d0", "float"),
        ("  x(i) = sqrt(y(i))", "float"),
        ("  k = k + 1", "plain"),
        ("  call hook(t)", None),
        ("  ! q = q*0.5d0", None),
        ("  real(8) :: t, q", None),
        ("  real(8), parameter :: c = 2.0d0*pi", "float"),
        ("  write(*,*) 'a + b'", None),
    ],
)
def test_arithmetic_is_sorted_by_what_the_line_shows(line: str, kind: str | None) -> None:
    assert numerics.arithmetic(line) == kind


def test_a_kind_conversion_is_not_new_arithmetic() -> None:
    assert numerics.conversion("s = real(t, c_double)")
    assert numerics.conversion("a = real(get_nstep(), c_double); b = real(n, c_double)")
    assert not numerics.conversion("s = real(.5_r8*t, c_double)")


def _check(root: Path, candidate: Candidate) -> Any:
    unit = Unit(uid="component:toy", kind="component")
    return numerics.factory().check(unit, candidate, root, None, {"root": root})  # type: ignore[arg-type]


def test_wrapped_and_copied_arithmetic_passes_and_is_counted(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    verdict = _check(root, _candidate(root)[2])
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail
    metrics = verdict.metrics
    assert metrics["altered"] == 0 and metrics["undeclared"] == 0
    assert metrics["verbatim"] == 1 and metrics["conversion"] == 1 and metrics["plain"] == 1


def test_altered_upstream_arithmetic_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, patch=PATCH.replace("+    t = t + dt*2.0d0", "+    t = t + dt*2.5d0"))
    verdict = _check(root, _candidate(root)[2])
    assert verdict.confidence is Confidence.FAILED
    assert verdict.metrics["altered"] == 1
    assert "t = t + dt*2.0d0" in verdict.metrics["altered_examples"][0]


def test_invented_arithmetic_fails_until_declared_with_a_reason(tmp_path: Path) -> None:
    invented = HOOKS.replace("  k = k + 1\n", "  k = k + 1\n  t = t*1.5d0\n")
    root = _tree(tmp_path / "a", hooks=invented)
    verdict = _check(root, _candidate(root)[2])
    assert verdict.confidence is Confidence.FAILED and verdict.metrics["undeclared"] == 1
    declared = [{"file": "src/hooks.F90", "statement": "t = t * 1.5d0", "reason": "a test's"}]
    root = _tree(tmp_path / "b", hooks=invented, declared=declared)
    verdict = _check(root, _candidate(root)[2])
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail
    assert verdict.metrics["declared"] == 1 and not verdict.metrics["declarations_unused"]


# --- an executor that runs nothing and answers as told -----------------------


class _Batch(Executor):
    name = "toy-batch"
    supports_batch = True

    def __init__(self, act: Any = None, returncode: int = 0) -> None:
        self.act = act
        self.returncode = returncode
        self.jobs: list[Job] = []

    def submit(self, job: Job) -> str:
        self.jobs.append(job)
        return f"job-{len(self.jobs)}"

    def wait(self, handle: str, timeout_s: float | None = None) -> JobResult:
        if self.act is not None:
            self.act(self.jobs[-1])
        return JobResult(self.returncode, "ran", "")


# --- pinned-run ---------------------------------------------------------------


def _oracle_config(root: Path, output: Path, **extra: Any) -> dict[str, Any]:
    return {"root": root, "output": str(output), "expect": ["*.h0.nc"], "ranks": 4, **extra}


def test_an_existing_complete_reference_is_reused_and_never_resubmitted(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    unit, facts, _ = _candidate(root)
    (root / "ref").mkdir()
    (root / "ref/run.h0.nc").write_bytes(b"x")
    batch = _Batch()
    config = _oracle_config(root, root / "ref", job={"argv": ["run.pbs"]})
    ref = pinned_run.factory().materialize(unit, facts, tmp_path, batch, config)
    assert ref.handle["reused"] and ref.handle["files"] == {"*.h0.nc": ["run.h0.nc"]}
    assert not batch.jobs


def test_an_incomplete_reference_is_not_overwritten(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    unit, facts, _ = _candidate(root)
    (root / "ref").mkdir()
    batch = _Batch()
    config = _oracle_config(root, root / "ref", job={"argv": ["run.pbs"]})
    with pytest.raises(OracleUnavailable, match="not overwritten"):
        pinned_run.factory().materialize(unit, facts, tmp_path, batch, config)
    assert not batch.jobs


def test_a_missing_reference_is_produced_by_its_job_and_checked(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    unit, facts, _ = _candidate(root)

    def produce(job: Job) -> None:
        out = Path(job.env["OUT"])
        out.mkdir()
        (out / "run.h0.nc").write_bytes(b"x")

    batch = _Batch(produce)
    job = {"argv": ["run.pbs"], "env": {"OUT": "{reference}"}}
    ref = pinned_run.factory().materialize(
        unit, facts, tmp_path, batch, _oracle_config(root, root / "ref", job=job)
    )
    assert not ref.handle["reused"] and batch.jobs[0].resources["ranks"] == 4
    failing = _Batch(returncode=1)
    with pytest.raises(OracleUnavailable, match="ended with 1"):
        pinned_run.factory().materialize(
            unit, facts, tmp_path, failing, _oracle_config(root, root / "other", job=job)
        )


def test_the_reference_key_moves_with_the_executable_not_with_its_path(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    unit, facts, _ = _candidate(root)
    (root / "model.exe").write_bytes(b"one")
    oracle = pinned_run.factory()
    config = _oracle_config(root, root / "ref", key_files=["model.exe"])
    first = oracle.key(unit, facts, config)
    assert oracle.key(unit, facts, {**config, "output": str(root / "elsewhere")}) == first
    (root / "model.exe").write_bytes(b"two")
    assert oracle.key(unit, facts, config) != first


# --- fullmodel.bitwise --------------------------------------------------------


def _gate(root: Path, candidate: Candidate, batch: _Batch, workspace: Path) -> Any:
    reference = OracleRef(
        unit="component:toy", oracle="pinned-run", key="k", handle={"output": str(root / "ref")}
    )
    config = {
        "root": root,
        "job": {"argv": ["run.pbs"], "env": {"REF": "{reference}", "OUT": "{workspace}"}},
        "result": "{workspace}/compare.json",
        "result_key": "bfb",
        "metrics_keys": ["differing"],
    }
    unit = Unit(uid="component:toy", kind="component")
    return fullmodel.factory().verify(unit, candidate, reference, workspace, batch, config)


def _answer(bfb: Any, differing: int = 0) -> Any:
    def act(job: Job) -> None:
        if "OUT" not in job.env:  # a job before the run answers nothing
            return
        (Path(job.env["OUT"]) / "compare.json").write_text(
            json.dumps({"bfb": bfb, "differing": differing})
        )

    return act


def test_an_identical_run_of_the_candidates_tree_is_bit_exact(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    batch = _Batch(_answer(True))
    verdict = _gate(root, _candidate(root)[2], batch, tmp_path / "ws")
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    assert batch.jobs[0].env["REF"] == str(root / "ref")
    assert verdict.metrics["differing"] == 0


def test_a_tree_built_from_other_patches_is_refused_before_anything_runs(tmp_path: Path) -> None:
    stale = {
        "applied": {"patches/0001-control.patch": _sha("an older patch")},
        "installed": {"support/hooks.F90": _sha(HOOKS)},
        "revisions": {".": REVISION},
    }
    root = _tree(tmp_path, record=stale)
    batch = _Batch(_answer(True))
    verdict = _gate(root, _candidate(root)[2], batch, tmp_path / "ws")
    assert verdict.confidence is Confidence.FAILED and not batch.jobs
    assert "differs from the candidate's" in verdict.detail


@pytest.mark.parametrize(
    ("act", "returncode", "why"),
    [
        (_answer(False, differing=3), 1, "output differs"),
        (_answer(True), 1, "not trusted"),
        (None, 0, "no comparison result"),
    ],
)
def test_every_way_of_not_proving_identity_fails(
    tmp_path: Path, act: Any, returncode: int, why: str
) -> None:
    root = _tree(tmp_path)
    workspace = tmp_path / "ws"
    (workspace / "fullmodel").mkdir(parents=True)
    # A stale answer from an earlier run must not be read as this one's.
    (workspace / "fullmodel/compare.json").write_text(json.dumps({"bfb": True}))
    verdict = _gate(root, _candidate(root)[2], _Batch(act, returncode), workspace)
    assert verdict.confidence is Confidence.FAILED
    assert why in verdict.detail


# --- the whole recipe ---------------------------------------------------------


def test_refactor_todo_walks_the_carve_to_a_bit_exact_verdict(tmp_path: Path) -> None:
    root = _tree(tmp_path / "project")
    (root / "ref").mkdir()
    (root / "ref/run.h0.nc").write_bytes(b"x")
    batch = _Batch(_answer(True))
    registry = Registry(discover_installed=False)
    registry.register("frontend", "carve", frontend.factory)
    registry.register("transform", "refactor.carve", carve.factory)
    registry.register("verifier", "static.no-numerics-moved", numerics.factory)
    registry.register("oracle", "pinned-run", pinned_run.factory)
    registry.register("verifier", "fullmodel.bitwise", fullmodel.factory)
    registry.register("executor", "toy-batch", lambda **_: batch)
    registry.register("store", "fs-evidence", FilesystemEvidenceStore)
    config = {
        "reference_commit": REVISION,
        "executor": "toy-batch",
        "workspace": str(tmp_path / "ws"),
        "stages": {
            "pinned-run": {"output": str(root / "ref"), "expect": ["*.h0.nc"]},
            "fullmodel.bitwise": {
                "job": {"argv": ["run.pbs"], "env": {"OUT": "{workspace}"}},
                "result": "{workspace}/compare.json",
            },
        },
    }
    run = run_recipe(RefactorRecipe(), root, config, registry=registry)
    (unit_run,) = run.units
    assert [v.confidence for v in unit_run.verdicts] == [Confidence.SAMPLED, Confidence.BIT_EXACT]
    assert run.passed, [(o.plugin, o.status, o.detail) for o in unit_run.outcomes]
    assert batch.jobs[0].resources["ranks"] == 512


def test_the_refactor_recipe_names_the_carve_frontend() -> None:
    stages = RefactorRecipe().stages({"executor": "pbs", "reference_commit": REVISION})
    assert [(s.kind, s.plugin) for s in stages][:2] == [("executor", "pbs"), ("frontend", "carve")]


def test_patch_targets_are_relative_to_the_upstream_tree(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    candidate = _candidate(root)[2]
    assert all(isinstance(p, Patch) and not p.target.is_absolute() for p in candidate.patches)


def _sequence_gate(root: Path, batch: Executor, workspace: Path) -> Any:
    reference = OracleRef(
        unit="component:toy",
        oracle="pinned-run",
        key="k",
        handle={"output": str(root / "ref"), "ranks": 512},
    )
    config = {
        "root": root,
        "job": [
            {"argv": ["build.pbs"]},
            {"argv": ["run.pbs"], "env": {"OUT": "{workspace}"}},
        ],
        "result": "{workspace}/compare.json",
    }
    unit = Unit(uid="component:toy", kind="component")
    return fullmodel.factory().verify(
        unit, _candidate(root)[2], reference, workspace, batch, config
    )


def test_a_build_then_run_sequence_holds_only_the_run_to_the_references_scale(
    tmp_path: Path,
) -> None:
    root = _tree(tmp_path)
    batch = _Batch(_answer(True))
    verdict = _sequence_gate(root, batch, tmp_path / "ws")
    assert verdict.confidence is Confidence.BIT_EXACT, verdict.detail
    build, run = batch.jobs
    assert "ranks" not in build.resources and run.resources["ranks"] == 512
    assert [j["job"] for j in verdict.metrics["jobs"]] == ["job-1", "job-2"]


def test_a_failed_build_never_reaches_the_run(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    batch = _Batch(returncode=2)
    verdict = _sequence_gate(root, batch, tmp_path / "ws")
    assert verdict.confidence is Confidence.FAILED and len(batch.jobs) == 1
    assert "before the run" in verdict.detail


class _Refusing(_Batch):
    def submit(self, job: Job) -> str:
        raise RuntimeError("no such queue")


def test_a_refusing_executor_fails_the_gate_closed(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    verdict = _sequence_gate(root, _Refusing(), tmp_path / "ws")
    assert verdict.confidence is Confidence.FAILED and "refused" in verdict.detail


def test_a_later_patch_rewriting_an_earlier_patchs_line_is_not_altered_arithmetic(
    tmp_path: Path,
) -> None:
    first = PATCH.replace("+  call hook_after(t)\n", "+  call hook_after(t)\n+  k = k + 1\n")
    root = _tree(tmp_path, patch=first)
    second = (
        "--- a/src/physics.F90\n+++ b/src/physics.F90\n@@ -7,3 +7,3 @@\n"
        "   call hook_after(t)\n-  k = k + 1\n+  k = k + 2\n   q = q*0.5d0\n"
    )
    (root / "patches/0002-rewrite.patch").write_text(second)
    data = json.loads((root / "recast/carve.json").read_text())
    data["patches"].append("patches/0002-rewrite.patch")
    (root / "recast/carve.json").write_text(json.dumps(data))
    verdict = _check(root, _candidate(root)[2])
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail
    assert verdict.metrics["altered"] == 0 and verdict.metrics["rewritten"] == 1
