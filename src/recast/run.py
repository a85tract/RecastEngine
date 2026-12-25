"""The run engine: walk a recipe's stages and leave Evidence behind.

This is the piece that turns eight passing plugins into one command. A
Recipe declares which plugin fills each slot; this module drives the spine
-- discover, analyze, transform, verify, record -- and owns exactly the
decisions that belong to no plugin:

* Order and fail-fast. Stages run in the recipe's order. A gating Verifier
  that fails stops the Unit there -- no retry, no re-run of earlier stages,
  because a Verdict never flows back into a Transform (see ``Stage.gate``).
* Optionality. A missing optional plugin downgrades the run and says so; a
  missing required one fails before any work starts.
* The oracle cache. ``Oracle.key`` folds in everything that can move the
  reference, so two Units whose facts hash the same share one build.
* Evidence. Every Verdict awarded becomes one Evidence record in the store
  -- the model's rule is that a Candidate without Evidence is a draft, and
  the runner is where that rule gets teeth. Verdicts are recorded whether
  they passed or failed: a gate that failed and was recorded is audit trail,
  a gate that failed and vanished is a rumor.

The runner is deliberately ignorant of what any stage computes. It knows the
contracts, the order, and what to write down.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import sys
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

from recast import OUTPUT_DIRNAME, WORKSPACE_DIRNAME, __version__
from recast.errors import ConfigError, InputProfileError, RecastError, ScannerUnavailable
from recast.model import (
    Candidate,
    Disclosure,
    Evidence,
    Facts,
    Finding,
    OracleRef,
    Severity,
    Unit,
    Verdict,
)
from recast.observe import RunEvent, RunEventAction, RunEventEntity, RunObserver
from recast.plugins.recipe import Recipe, Stage
from recast.plugins.store import FindingStore
from recast.recipes import golden_toolchain
from recast.registry import REGISTRY, Registry
from recast.workspace_resources import resolve_workspace_resources

__all__ = [
    "RecipeRun",
    "RunEvent",
    "RunEventAction",
    "RunEventEntity",
    "RunObserver",
    "RunStatus",
    "UnitRun",
    "missing_tools",
    "run_recipe",
]

NO_ORACLE = OracleRef(unit="", oracle="none", key="", handle=None)
"""What a Verifier receives before any Oracle has materialized. Static
verifiers ignore it; an oracle-backed verifier handed this fails closed on
its own rules, which is the correct outcome for a recipe ordered wrongly."""


class RunStatus(StrEnum):
    """What a run is entitled to claim.

    Three states rather than a boolean, because the two ways of not passing are
    not the same answer and folding them together is how "nothing ran" comes
    out as "nothing wrong". A ``FAILED`` run checked something and did not like
    it. An ``INCOMPLETE`` run did not check.

    ``INCOMPLETE`` is not a pass: ``passed`` is False for it, so anything
    already gating on ``passed`` keeps gating correctly without being told
    about this enum. What the enum buys is the ability to *say which*, in the
    exit status, in the last line of ``recast run``, and in a waiver.

    When a run is both, it reports ``INCOMPLETE``. See ``_SEVERITY``.
    """

    PASSED = "passed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


# Worst wins when a run is summarized from its units, and a unit from its
# stages. Ordered rather than compared by name, so adding a state is a
# deliberate placement rather than an accident of spelling.
#
# INCOMPLETE outranks FAILED, which is the ordering `hpc-devsecops` has been
# running in production with and states in its SECURITY.md: incomplete exits 2,
# findings exit 1, only a completed clean check exits 0. The argument is that a
# run with a check that did not complete has an incomplete findings list, so
# announcing the findings implies a completeness the run does not have -- the
# operator's next move is to make the run complete, not to read a list that may
# be missing the worst entry. Both are non-zero either way; what this decides is
# the headline and which of the two non-zero codes a caller sees.
_SEVERITY = {RunStatus.PASSED: 0, RunStatus.FAILED: 1, RunStatus.INCOMPLETE: 2}


class _RunEventEmitter:
    """Sequence and deliver events without burdening the no-observer path."""

    def __init__(self, recipe: str, observer: RunObserver | None) -> None:
        self.recipe = recipe
        self.observer = observer
        # Do not even manufacture a run identity when nobody asked to observe
        # the run.  Besides avoiding work, this keeps the default path free of
        # new nondeterminism.
        self.run_id = uuid.uuid4().hex if observer is not None else ""
        self.sequence = 0

    @property
    def enabled(self) -> bool:
        return self.observer is not None

    def emit(
        self,
        entity: RunEventEntity,
        action: RunEventAction,
        *,
        status: str,
        reason_code: str,
        reason: str = "",
        unit_id: str | None = None,
        stage_index: int | None = None,
        stage_kind: str | None = None,
        stage_plugin: str | None = None,
        candidate_digest: str | None = None,
        evidence_uri: str | None = None,
        evidence_index: int | None = None,
        verifier: str | None = None,
        confidence: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        if self.observer is None:
            return
        self.sequence += 1
        self.observer.observe(
            RunEvent(
                run_id=self.run_id,
                sequence=self.sequence,
                emitted_at=datetime.now(UTC).isoformat(),
                entity=entity,
                action=action,
                recipe=self.recipe,
                status=status,
                reason_code=reason_code,
                reason=reason,
                unit_id=unit_id,
                stage_index=stage_index,
                stage_kind=stage_kind,
                stage_plugin=stage_plugin,
                candidate_digest=candidate_digest,
                evidence_uri=evidence_uri,
                evidence_index=evidence_index,
                verifier=verifier,
                confidence=confidence,
                metrics=metrics,
            )
        )


@dataclass
class StageOutcome:
    """What one stage did for one unit."""

    kind: str
    plugin: str
    status: str
    """``ok`` | ``failed`` | ``skipped`` | ``incomplete``.

    ``skipped`` and ``incomplete`` are deliberately different words. Skipped is
    a plugin the operator left out of the environment and declared optional;
    incomplete is a plugin that is installed, was asked, and could not answer.
    Reusing one word for both is what let a scanner that never ran look like a
    scanner that found nothing.
    """

    detail: str = ""

    waived: bool = False
    """True when ``incomplete`` was allowed for this plugin by config.

    The outcome still says ``incomplete`` and still prints. A waiver changes
    what the *run* concludes, never what the stage reports -- a waiver that
    edited the record would be indistinguishable from the stage having run.
    """


@dataclass
class ScanReport:
    """What one scanner stage did, in the terms the Cyber gate summary uses.

    ``hpc-devsecops`` (CC-Test, by Chien-Wei Huang) reports each scan as a
    state beside its counts, and its ``summary.json`` is what CC-Test's
    ``make_manifest.py`` reads into an acceptance record's ``security`` block.
    This is the per-stage record that ``RecipeRun.gate_summary`` folds into
    that shape; the vocabulary is the script's, so nothing downstream changes.
    """

    plugin: str
    family: str
    """``secret`` | ``composition`` | ``audit`` | ``dynamic`` -- the summary's plane."""

    state: str
    """``passed`` | ``findings`` | ``unavailable`` | ``error``.

    ``findings`` means at or above the scanner's ``blocks_on`` bar, which is
    the script's reading too: any secret, only a Critical CVE. ``unavailable``
    is the tool not on PATH; ``error`` is every other way the scan did not run.
    """

    findings: int = 0
    critical: int = 0
    high: int = 0
    """``high`` counts findings at or above HIGH, so the audit plane's
    ``high`` matches the script's count of SARIF ``error``-level results."""


@dataclass
class UnitRun:
    """Everything that happened to one Unit."""

    unit: Unit
    facts: Facts | None = field(default=None, kw_only=True)
    """Frontend analysis used for this unit.

    Kept on the in-memory run so a phase boundary can serialize the exact
    facts handed to the Transform.  ``summary()`` deliberately omits them:
    facts may contain source-derived data and are not verification results.
    """

    outcomes: list[StageOutcome] = field(default_factory=list)
    candidate: Candidate | None = None
    verdicts: list[Verdict] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    """What the Scanners found, as the Adjudicator left them.

    Kept beside ``verdicts`` rather than merged into them, because they answer
    different questions and go to different stores under different access
    rules. A run has one or the other in practice: the ``audit`` recipe fills
    this, the modernization recipes fill ``verdicts``.
    """

    scans: list[ScanReport] = field(default_factory=list)
    """One entry per scanner stage that was asked, run or not."""

    evidence: list[str] = field(default_factory=list)
    """Store URIs, one per recorded Verdict."""

    records: list[str] = field(default_factory=list)
    """FindingStore URIs, one per recorded Finding. Separate from
    ``evidence`` because the two stores have different access classes and
    conflating their URIs would lose that."""

    oracle: OracleRef = field(default_factory=lambda: NO_ORACLE)
    """The reference this unit's oracle-backed verifiers compare against."""

    stopped_by: str | None = None
    """The stage that ended this unit's run early, if any."""

    @property
    def status(self) -> RunStatus:
        """Worst of what happened here, by ``_SEVERITY``.

        Collected and ranked rather than returned from the first matching
        branch, so this ordering and the run's are the same one table. Written
        as a chain of ``if``s it was not: flipping ``_SEVERITY`` left this
        answering by declaration order, which is exactly the drift the table
        exists to prevent.
        """
        states = {RunStatus.PASSED}
        if self.stopped_by is not None or any(o.status == "failed" for o in self.outcomes):
            states.add(RunStatus.FAILED)
        if any(o.status == "incomplete" and not o.waived for o in self.outcomes):
            states.add(RunStatus.INCOMPLETE)
        return max(states, key=lambda s: _SEVERITY[s])

    @property
    def passed(self) -> bool:
        return self.status is RunStatus.PASSED


@dataclass
class RecipeRun:
    """One invocation of ``run_recipe``: the units and the shared context."""

    recipe: str
    root: Path
    workspace: Path
    units: list[UnitRun] = field(default_factory=list)
    discovered_units: list[Unit] = field(default_factory=list)
    """Every frontend-discovered unit, before top-level/request filtering.

    The ordinary runner still walks the same selected units.  Retaining the
    discovery set lets an artifact boundary state which nested units (for
    example subprograms) a top-level Candidate is expected to cover.
    """

    scanners: dict[str, str] = field(default_factory=dict)
    """Scanner plugin -> family, for every scanner stage the recipe declared.

    Kept so ``gate_summary`` can tell a plane that was declared and never ran
    (``skipped``) from one the recipe does not have (``not_configured``)."""

    @property
    def status(self) -> RunStatus:
        """The worst of the units, and ``INCOMPLETE`` when there are none.

        A run that discovered nothing to walk used to report the same False as
        a run whose gate failed. It has not checked anything, which is exactly
        what ``INCOMPLETE`` is for -- and the usual cause is a frontend pointed
        at the wrong tree, which is a fact about the invocation rather than
        about the code.
        """
        if not self.units:
            return RunStatus.INCOMPLETE
        return max((u.status for u in self.units), key=lambda s: _SEVERITY[s])

    @property
    def passed(self) -> bool:
        return self.status is RunStatus.PASSED

    def gate_summary(
        self, *, tool: str = "recast audit", range: str | None = None
    ) -> dict[str, Any]:
        """The Cyber gate's summary, in the shape ``hpc-devsecops`` writes.

        CC-Test's ``make_manifest.py`` reads exactly this file
        (``summary.json``) into an acceptance record's ``security`` block, so
        the shape is the script's -- planes ``secrets``, ``cve``, ``ai_audit``,
        a state beside every count, ``status`` PASS / FINDINGS / INCOMPLETE --
        plus one ``schema`` field naming the version. No finding is in here:
        those go to the finding store, and reach Sec-Track only after
        adjudication and a human's disclosure decision.

        Roll-up is the script's: any plane that could not run (``unavailable``
        or ``error``) makes the gate INCOMPLETE, else any plane with findings
        makes it FINDINGS, else PASS. A plane the recipe does not declare is
        ``not_configured`` and, as in the script, does not make the gate
        incomplete; a declared scanner that never ran is ``skipped``.
        """
        reports: dict[str, list[ScanReport]] = {}
        for unit_run in self.units:
            for report in unit_run.scans:
                reports.setdefault(report.family, []).append(report)
        declared = set(self.scanners.values())

        def plane(family: str, clean: str) -> dict[str, Any]:
            found = reports.get(family, [])
            if not found:
                state = "skipped" if family in declared else "not_configured"
            elif any(r.state == "error" for r in found):
                state = "error"
            elif any(r.state == "unavailable" for r in found):
                state = "unavailable"
            elif any(r.state == "findings" for r in found):
                state = "findings"
            else:
                state = clean
            return {
                "state": state,
                "findings": sum(r.findings for r in found),
                "critical": sum(r.critical for r in found),
                "high": sum(r.high for r in found),
            }

        secrets = plane("secret", "passed")
        cve = plane("composition", "passed")
        audit = plane("audit", "reviewed")
        scans: dict[str, Any] = {
            "secrets": {"state": secrets["state"], "findings": secrets["findings"]},
            "cve": {
                "state": cve["state"],
                "critical": cve["critical"],
                "high": cve["high"],
                "scope": "full-repository",
            },
            "ai_audit": {"state": audit["state"], "high": audit["high"]},
        }
        if "dynamic" in declared or "dynamic" in reports:
            dynamic = plane("dynamic", "passed")
            scans["dynamic"] = {"state": dynamic["state"], "findings": dynamic["findings"]}

        states = [p["state"] for p in scans.values()]
        if any(s in ("unavailable", "error") for s in states):
            status = "INCOMPLETE"
        elif "findings" in states:
            status = "FINDINGS"
        else:
            status = "PASS"
        return {
            "schema": 1,
            "tool": tool,
            "status": status,
            "repo": self.root.resolve().name,
            "commit": _git_head(self.root) or "unknown",
            "mode": "range" if range else "repository",
            "base": None,
            "range": range,
            "diff_lines": None,
            "timestamp": datetime.now(UTC).isoformat(),
            "scans": scans,
        }

    def summary(self) -> dict[str, Any]:
        """The run's verification status, as a record worth committing.

        Distinct from the Evidence manifests, and the distinction matters. A
        manifest is one immutable record of one run, content-addressed and
        append-only -- an audit trail, which accumulates a file per attempt
        including the attempts that failed. This is the *current state*: one
        entry per unit and verifier, regenerated rather than appended, so a
        repository can commit it like a lockfile and a diff means something --
        a confidence that dropped, an oracle that moved, a unit that stopped
        being covered.

        Deliberately excludes wall-clock time, paths, and the oracle's cache
        key -- the key folds in the compiler's identity and flags, so two
        machines that verified the same claim would disagree about it. Two runs
        over the same revisions produce the same summary on any machine, which
        is what lets CI regenerate it and fail on a diff; when a number does
        change, the change is the finding rather than the weather.

        The cost of that stability is worth naming. Every confidence in here is
        a claim *relative to an environment* -- a different compiler, libm or
        device can cost a bit-exact verdict without anything about the candidate
        changing -- and this file is the one place that deliberately leaves the
        environment out. So read it as an index of what was claimed, not as the
        claim in full: the conditions are in the Evidence manifest, which
        records them per run and is not diffed against anything.
        """
        return {
            "schema": 1,
            "recipe": self.recipe,
            "units": [
                {
                    "unit": unit_run.unit.uid,
                    "candidate": unit_run.candidate.digest() if unit_run.candidate else None,
                    "transform": unit_run.candidate.transform if unit_run.candidate else None,
                    "deferred": len(unit_run.candidate.deferred) if unit_run.candidate else None,
                    # The oracle's *name*, not its cache key. The key folds in
                    # the compiler's version and flags, so it legitimately
                    # differs between two machines that both verified the same
                    # claim -- which would make this file unstable and its
                    # diffs meaningless. Build-specific provenance belongs to
                    # the run's Evidence manifest, which records all of it.
                    "oracle": unit_run.oracle.oracle if unit_run.oracle.key else None,
                    "stopped_by": unit_run.stopped_by,
                    # A port's companion calls left on the host, by name. The
                    # gate cannot see these: a kernel that calls the NumPy
                    # module for a companion computes the same numbers as one
                    # that inlines its port, and passes. Five of CLUBB's
                    # whole-step companions were such calls dressed as kernels
                    # for months. With them, the kernels the flat rewrite
                    # refused and why, the unit's own and its companions'.
                    # Only where the transform says (a JAX port).
                    **_host_calls(unit_run.candidate),
                    # Findings are deliberately absent, including their count.
                    # This file is written to be committed; a Finding defaults
                    # to Access.EMBARGOED, and SECURITY.md is explicit that
                    # nothing reaches a public store or a CI log before
                    # disclosure completes. A count is still a statement about
                    # embargoed material. The FindingStore holds them, and
                    # holds them at 0700.
                    "verdicts": [
                        {
                            "verifier": verdict.verifier,
                            "confidence": verdict.confidence.value,
                            "passed": verdict.passed,
                            "metrics": {
                                key: value
                                for key, value in sorted(verdict.metrics.items())
                                if isinstance(value, (int, float, str, bool))
                            },
                            "detail": verdict.detail,
                        }
                        for verdict in unit_run.verdicts
                    ],
                }
                for unit_run in sorted(self.units, key=lambda u: u.unit.uid)
            ],
        }


def _host_calls(candidate: Candidate | None) -> dict[str, list[str]]:
    """What a port's gate cannot see, from the transform's notes: the
    companion calls left on the host (``notes["jax"]["host_calls"]``,
    kernel -> calls) and the kernels the flat rewrite refused, the unit's
    own and its companions' (``flat_refused``, ``companion_notes``), each
    with the reason. Empty for a candidate without those notes -- a
    translation -- so its summary keeps its shape."""
    notes = (candidate.notes.get("jax") or {}) if candidate is not None else {}
    out: dict[str, list[str]] = {}
    if "host_calls" in notes:
        calls = notes["host_calls"] or {}
        out["host_calls"] = sorted({str(c) for group in calls.values() for c in group})
    if "flat_refused" in notes:
        refused = {f"{k}: {why}" for k, why in (notes["flat_refused"] or {}).items()}
        companions = (notes.get("companion_notes") or {}).get("flat_refused") or {}
        for module, kernels in companions.items():
            refused |= {f"{module}.{k}: {why}" for k, why in (kernels or {}).items()}
        out["refused"] = sorted(refused)
    return out


def _exception_reason(error: BaseException) -> str:
    """A concise operator reason which still names exceptions with no message."""
    detail = str(error).strip()
    return f"{type(error).__name__}: {detail}" if detail else type(error).__name__


def _unit_finish_reason(unit_run: UnitRun) -> tuple[str, str]:
    if unit_run.status is RunStatus.INCOMPLETE:
        incomplete = [
            item for item in unit_run.outcomes if item.status == "incomplete" and not item.waived
        ]
        primary = incomplete[0]
        more = f"; {len(incomplete) - 1} other incomplete stage(s)" if len(incomplete) > 1 else ""
        stopped = ""
        if unit_run.stopped_by is not None:
            stop_outcome = next(
                (
                    item
                    for item in reversed(unit_run.outcomes)
                    if item.plugin == unit_run.stopped_by and item.status == "failed"
                ),
                None,
            )
            detail = (
                f": {stop_outcome.detail}"
                if stop_outcome is not None and stop_outcome.detail
                else ""
            )
            stopped = f"; additionally stopped by {unit_run.stopped_by!r}{detail}"
        return (
            "unit_incomplete",
            f"{primary.plugin!r}: {primary.detail}{more}{stopped}",
        )
    if unit_run.stopped_by is not None:
        stopped_outcome = next(
            (
                item
                for item in reversed(unit_run.outcomes)
                if item.plugin == unit_run.stopped_by and item.status == "failed"
            ),
            None,
        )
        detail = (
            f": {stopped_outcome.detail}"
            if stopped_outcome is not None and stopped_outcome.detail
            else ""
        )
        return "unit_stopped", f"stopped by {unit_run.stopped_by!r}{detail}"
    if unit_run.status is RunStatus.FAILED:
        outcome = next(item for item in unit_run.outcomes if item.status == "failed")
        detail = f": {outcome.detail}" if outcome.detail else ""
        return "unit_failed", f"{outcome.plugin!r} failed{detail}"
    return "unit_completed", "all required stages completed"


def _emit_unit_finished(events: _RunEventEmitter, unit_run: UnitRun) -> None:
    if not events.enabled:
        return
    reason_code, reason = _unit_finish_reason(unit_run)
    events.emit(
        RunEventEntity.UNIT,
        RunEventAction.FINISHED,
        status=unit_run.status.value,
        reason_code=reason_code,
        reason=reason,
        unit_id=unit_run.unit.uid,
    )


def _run_finish_reason(run: RecipeRun) -> tuple[str, str]:
    if not run.units:
        return "no_units", "no units were selected"
    tally = Counter(unit.status.value for unit in run.units)
    reason = ", ".join(f"{count} {status}" for status, count in sorted(tally.items()))
    return f"run_{run.status.value}", reason


def run_recipe(
    recipe: Recipe,
    root: Path,
    config: dict[str, Any] | None = None,
    *,
    registry: Registry = REGISTRY,
    observer: RunObserver | None = None,
) -> RecipeRun:
    """Walk ``recipe`` over the source tree at ``root``.

    ``config`` carries the operator's tables. Two conventions: top-level keys
    are the run's (``units``, ``workspace``), and ``config["stages"][plugin]``
    is merged over the recipe's own per-stage config -- ranges, dims, setup
    calls, waivers all arrive that way, because they are facts about a target,
    not about the engine.

    When supplied, ``observer`` receives the ordered lifecycle described by
    :mod:`recast.observe`.  It observes decisions but makes none: no observer
    value is read back into a stage.  An observer exception aborts delivery and
    the run, so a durable control plane cannot silently lose part of its audit
    trail.
    """
    config = dict(config or {})
    # Absolute from the start: stages hand paths to jobs that run elsewhere,
    # and a relative path is only meaningful in the directory it was typed in.
    root = Path(root).resolve()
    events = _RunEventEmitter(recipe.name, observer)
    events.emit(
        RunEventEntity.RUN,
        RunEventAction.STARTED,
        status="running",
        reason_code="run_requested",
        reason=f"recipe {recipe.name!r} requested",
    )
    try:
        run = _run_recipe(recipe, root, config, registry=registry, events=events)
    except BaseException as error:
        events.emit(
            RunEventEntity.RUN,
            RunEventAction.FINISHED,
            status="aborted",
            reason_code="run_exception",
            reason=_exception_reason(error),
        )
        raise
    if events.enabled:
        reason_code, reason = _run_finish_reason(run)
        events.emit(
            RunEventEntity.RUN,
            RunEventAction.FINISHED,
            status=run.status.value,
            reason_code=reason_code,
            reason=reason,
        )
    return run


def _run_recipe(
    recipe: Recipe,
    root: Path,
    config: dict[str, Any],
    *,
    registry: Registry,
    events: _RunEventEmitter,
) -> RecipeRun:
    """Implementation behind the public, observed run boundary."""
    problems = recipe.validate(config)
    if problems:
        raise ConfigError(f"recipe {recipe.name!r} config: " + "; ".join(problems))

    stages = recipe.stages(config)
    indexed_stages = list(enumerate(stages))
    _require_walkable(recipe, stages)
    _require_available(stages, registry)
    _require_one_transform(recipe, stages)
    waived = _waived(recipe, stages, config)
    _require_valid_bars(recipe, stages, config)

    output = output_root(root, config)
    workspace = Path(config.get("workspace") or output / recipe.name)
    workspace.mkdir(parents=True, exist_ok=True)
    run = RecipeRun(recipe=recipe.name, root=root, workspace=workspace)
    emitted: list[Path] = []  # each walked unit's candidate directory, in walk order

    def stage_config(stage: Stage) -> dict[str, Any]:
        """The operator's per-stage table over the recipe's own.

        Workspace declarations are resolved here and nowhere earlier: what a
        stage is *told* is a path, what a recipe and a plan *carry* is the
        portable ``{"$workspace": "..."}`` form.
        """
        merged = {
            **stage.config,
            # The run's toolchain (top-level ``fc``/``cc``) reaches the
            # oracles that compile; the stage's own table still wins.
            **golden_toolchain(config, stage.plugin),
            **config.get("stages", {}).get(stage.plugin, {}),
        }
        return cast(dict[str, Any], resolve_workspace_resources(merged, workspace))

    def call_config(stage: Stage) -> dict[str, Any]:
        """Per-call stages also learn where the source tree is; a plugin that
        is *constructed* from config (executor, frontend, store) takes paths
        per call instead, so its constructor sees only its own keys.

        ``range`` rides along the same way: a revision range is a fact about
        the invocation -- this push, these commits -- and a scanner that can
        scope to one reads it, while one that cannot (composition describes
        the whole tree regardless, by design) ignores it."""
        invocation = {"range": config["range"]} if config.get("range") else {}
        # The run's workspace as well: what a stage may share across the
        # units of one run (an oracle's compiled objects) lives there,
        # beside the per-unit workspaces the call is handed.
        return {
            "root": root,
            "output": output,
            "run_workspace": workspace,
            **invocation,
            **stage_config(stage),
        }

    # An executor stage is not a step: it declares the executor every stage
    # that runs something receives as an argument. The requirement is
    # conditional on there being such a stage -- a recipe of frontend and
    # store alone needs none -- and the set of kinds that are handed one is
    # exactly ``_HANDED_AN_EXECUTOR``, which is the contract's list rather
    # than the runner's guess. Scanners and adjudicators joined it the day the
    # in-tree gitleaks wrapper was found calling subprocess because the
    # contract had given it nothing else.
    executor_item = next((item for item in indexed_stages if item[1].kind == "executor"), None)
    handed = sorted({s.kind for s in stages if s.kind in _HANDED_AN_EXECUTOR})
    if executor_item is None and handed:
        raise ConfigError(
            f"recipe {recipe.name!r} declares {handed} stage(s), which are handed an "
            "executor, but declares no executor stage"
        )
    executor = None
    executor_name = ""
    if executor_item is not None:
        executor_index, executor_stage = executor_item
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.STARTED,
            status="running",
            reason_code="executor_initializing",
            reason=f"initializing executor {executor_stage.plugin!r}",
            stage_index=executor_index,
            stage_kind=executor_stage.kind,
            stage_plugin=executor_stage.plugin,
        )
        try:
            executor = registry.get("executor", executor_stage.plugin)(
                **stage_config(executor_stage)
            )
        except BaseException as error:
            events.emit(
                RunEventEntity.STAGE,
                RunEventAction.FINISHED,
                status="aborted",
                reason_code="executor_exception",
                reason=_exception_reason(error),
                stage_index=executor_index,
                stage_kind=executor_stage.kind,
                stage_plugin=executor_stage.plugin,
            )
            raise
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.FINISHED,
            status="ok",
            reason_code="executor_ready",
            reason="executor initialized",
            stage_index=executor_index,
            stage_kind=executor_stage.kind,
            stage_plugin=executor_stage.plugin,
        )
        executor_name = executor_stage.plugin

    frontend_stages = [item for item in indexed_stages if item[1].kind == "frontend"]
    if not frontend_stages:
        raise ConfigError(f"recipe {recipe.name!r} declares no frontend stage")
    repeated = sorted(
        {
            s.plugin
            for _, s in frontend_stages
            if [t.plugin for _, t in frontend_stages].count(s.plugin) > 1
        }
    )
    if repeated:
        raise ConfigError(
            f"recipe {recipe.name!r} declares frontend {repeated} more than once. "
            "Frontends do not chain -- a second declaration of one would read the same "
            "tree again and claim the same units -- so this is either a duplicate or an "
            "attempt at layering, which belongs inside a Frontend of your own."
        )
    frontends: dict[str, Any] = {}
    for frontend_index, frontend_stage in frontend_stages:
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.STARTED,
            status="running",
            reason_code="frontend_initializing",
            reason=f"initializing frontend {frontend_stage.plugin!r}",
            stage_index=frontend_index,
            stage_kind=frontend_stage.kind,
            stage_plugin=frontend_stage.plugin,
        )
        try:
            frontends[frontend_stage.plugin] = registry.get("frontend", frontend_stage.plugin)(
                **stage_config(frontend_stage)
            )
        except BaseException as error:
            events.emit(
                RunEventEntity.STAGE,
                RunEventAction.FINISHED,
                status="aborted",
                reason_code="frontend_initialization_exception",
                reason=_exception_reason(error),
                stage_index=frontend_index,
                stage_kind=frontend_stage.kind,
                stage_plugin=frontend_stage.plugin,
            )
            raise
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.FINISHED,
            status="ok",
            reason_code="frontend_ready",
            reason="frontend initialized",
            stage_index=frontend_index,
            stage_kind=frontend_stage.kind,
            stage_plugin=frontend_stage.plugin,
        )
    frontend_stage_by_name = {stage.plugin: (index, stage) for index, stage in frontend_stages}

    walked = [item for item in indexed_stages if item[1].kind not in _NOT_STEPS]
    oracle_cache: dict[str, OracleRef] = {}

    def invoke(
        stage_index: int,
        stage: Stage,
        unit_run: UnitRun,
        facts: Facts,
        unit_workspace: Path,
    ) -> StageOutcome:
        """Walk one stage bracketed by an observer-visible lifecycle."""
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.STARTED,
            status="running",
            reason_code="stage_scheduled",
            reason=f"{stage.kind} plugin {stage.plugin!r} scheduled",
            unit_id=unit_run.unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
        )
        try:
            outcome = _walk_stage(
                stage,
                call_config(stage),
                registry,
                recipe,
                executor_name,
                unit_run.unit,
                facts,
                unit_run,
                unit_workspace,
                executor,
                oracle_cache,
                waived,
                events,
                stage_index,
                emitted,
            )
        except BaseException as error:
            events.emit(
                RunEventEntity.STAGE,
                RunEventAction.FINISHED,
                status="aborted",
                reason_code="stage_exception",
                reason=_exception_reason(error),
                unit_id=unit_run.unit.uid,
                stage_index=stage_index,
                stage_kind=stage.kind,
                stage_plugin=stage.plugin,
            )
            raise
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.FINISHED,
            status=outcome.status,
            reason_code=f"stage_{outcome.status}",
            reason=outcome.detail,
            unit_id=unit_run.unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
        )
        return outcome

    def not_run(stage_index: int, stage: Stage, unit: Unit, stopped_by: str) -> None:
        """Expose a declared stage suppressed by an upstream stop."""
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.STARTED,
            status="running",
            reason_code="stage_considered",
            reason=f"considering {stage.kind} plugin {stage.plugin!r}",
            unit_id=unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
        )
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.FINISHED,
            status="skipped",
            reason_code="upstream_stop",
            reason=f"not run because {stopped_by!r} stopped the unit",
            unit_id=unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
        )

    def walk(
        unit_run: UnitRun,
        facts: Facts,
        steps: list[tuple[int, Stage]],
        unit_workspace: Path,
    ) -> None:
        for position, (stage_index, stage) in enumerate(steps):
            outcome = invoke(stage_index, stage, unit_run, facts, unit_workspace)
            unit_run.outcomes.append(outcome)
            if stage.kind == "oracle" and outcome.status == "ok":
                unit_run.oracle = oracle_cache[outcome.detail]
            # A failed scanner gate fails the unit but does not stop it. The
            # stop exists so that an hour is not spent verifying a candidate
            # that already failed; scanners are independent checks with nothing
            # downstream that needs a clean one, and hpc-devsecops runs every
            # check before it blocks so the operator gets the whole list rather
            # than the first item of it.
            if outcome.status == "failed" and stage.kind == "scanner":
                continue
            stops = outcome.status == "failed" and (
                stage.gate or stage.kind in ("transform", "oracle")
            )
            # An oracle that does not apply to the unit leaves nothing for
            # the gate to compare against; the unit stays incomplete rather
            # than reaching a verifier with no reference.
            stops = stops or (outcome.status == "incomplete" and stage.kind == "oracle")
            if stops:
                unit_run.stopped_by = stage.plugin
                # Fail fast, but not silently: the store stages still run, so
                # the failing Verdict is recorded. A gate that failed and was
                # recorded is audit trail; one that failed and vanished is a
                # rumor.
                for later_index, later in steps[position + 1 :]:
                    if later.kind == "store":
                        unit_run.outcomes.append(
                            invoke(later_index, later, unit_run, facts, unit_workspace)
                        )
                    else:
                        not_run(later_index, later, unit_run.unit, stage.plugin)
                break

    # Repository scanners first, once, against a Unit that stands for the
    # tree. They get the same adjudicator and store stages as everything else,
    # so a finding about history is adjudicated, stored and counted exactly
    # like a finding about a file -- which is the reason the tree is a Unit
    # here rather than a special case threaded through every later stage.
    # Unit-subject scanners are left out of this walk, and repository ones
    # out of the per-unit walks below; neither is recorded as skipped on the
    # other's subject, because it was not asked.
    repository_scanners = _repository_scanners([stage for _, stage in walked], registry)
    run.scanners = _scanner_families([stage for _, stage in walked], registry)
    if repository_scanners:
        tree = Unit(uid=f"repository:{root.resolve().name}", kind="repository")
        tree_run = UnitRun(unit=tree)
        run.units.append(tree_run)
        events.emit(
            RunEventEntity.UNIT,
            RunEventAction.STARTED,
            status="running",
            reason_code="repository_scan_selected",
            reason="repository-scoped scanners selected this synthetic unit",
            unit_id=tree.uid,
        )
        try:
            tree_workspace = workspace / "repository"
            tree_workspace.mkdir(parents=True, exist_ok=True)
            steps = [
                (index, stage)
                for index, stage in walked
                if (stage.kind == "scanner" and stage.plugin in repository_scanners)
                or stage.kind in ("adjudicator", "store")
            ]
            walk(tree_run, Facts(unit=tree.uid), steps, tree_workspace)
        except BaseException as error:
            events.emit(
                RunEventEntity.UNIT,
                RunEventAction.FINISHED,
                status="aborted",
                reason_code="unit_exception",
                reason=_exception_reason(error),
                unit_id=tree.uid,
            )
            raise
        _emit_unit_finished(events, tree_run)
    unit_steps = [
        (index, stage)
        for index, stage in walked
        if not (stage.kind == "scanner" and stage.plugin in repository_scanners)
    ]

    frontend_positions = {name: index for name, (index, _stage) in frontend_stage_by_name.items()}
    selected = list(
        _selected_units(
            frontends,
            root,
            recipe,
            config,
            events=events,
            frontend_positions=frontend_positions,
            discovered_units=run.discovered_units,
        )
    )
    for unit, owner in _dependencies_first(selected):
        unit_run = UnitRun(unit=unit)
        run.units.append(unit_run)
        events.emit(
            RunEventEntity.UNIT,
            RunEventAction.STARTED,
            status="running",
            reason_code="unit_selected",
            reason=f"frontend {owner!r} selected this unit",
            unit_id=unit.uid,
        )
        try:
            unit_workspace = workspace / unit.uid.replace(":", "_").replace("/", "_")
            unit_workspace.mkdir(parents=True, exist_ok=True)
            frontend_index, frontend_stage = frontend_stage_by_name[owner]
            events.emit(
                RunEventEntity.STAGE,
                RunEventAction.STARTED,
                status="running",
                reason_code="frontend_analysis_started",
                reason=f"frontend {owner!r} analyzing unit",
                unit_id=unit.uid,
                stage_index=frontend_index,
                stage_kind="frontend",
                stage_plugin=owner,
            )
            try:
                facts = frontends[owner].analyze(unit, root)
            except RecastError as error:
                outcome = StageOutcome("frontend", owner, "failed", str(error))
                unit_run.outcomes.append(outcome)
                unit_run.stopped_by = owner
                events.emit(
                    RunEventEntity.STAGE,
                    RunEventAction.FINISHED,
                    status="failed",
                    reason_code="frontend_failed",
                    reason=str(error),
                    unit_id=unit.uid,
                    stage_index=frontend_index,
                    stage_kind="frontend",
                    stage_plugin=owner,
                )
                for stage_index, stage in unit_steps:
                    not_run(stage_index, stage, unit, owner)
            except BaseException as error:
                events.emit(
                    RunEventEntity.STAGE,
                    RunEventAction.FINISHED,
                    status="aborted",
                    reason_code="frontend_exception",
                    reason=_exception_reason(error),
                    unit_id=unit.uid,
                    stage_index=frontend_index,
                    stage_kind="frontend",
                    stage_plugin=owner,
                )
                raise
            else:
                unit_run.facts = facts
                unit_run.outcomes.append(StageOutcome("frontend", owner, "ok"))
                events.emit(
                    RunEventEntity.STAGE,
                    RunEventAction.FINISHED,
                    status="ok",
                    reason_code="frontend_ok",
                    reason="analysis completed",
                    unit_id=unit.uid,
                    stage_index=frontend_index,
                    stage_kind="frontend",
                    stage_plugin=owner,
                )
                walk(unit_run, facts, unit_steps, unit_workspace)
        except BaseException as error:
            events.emit(
                RunEventEntity.UNIT,
                RunEventAction.FINISHED,
                status="aborted",
                reason_code="unit_exception",
                reason=_exception_reason(error),
                unit_id=unit.uid,
            )
            raise
        _emit_unit_finished(events, unit_run)
    return run


def _walk_stage(
    stage: Stage,
    config: dict[str, Any],
    registry: Registry,
    recipe: Recipe,
    executor_name: str,
    unit: Unit,
    facts: Facts,
    unit_run: UnitRun,
    workspace: Path,
    executor: Any,
    oracle_cache: dict[str, OracleRef],
    waived: frozenset[str] = frozenset(),
    events: _RunEventEmitter | None = None,
    stage_index: int | None = None,
    emitted: list[Path] | None = None,
) -> StageOutcome:
    # ``_walk_stage`` is private but its defaults keep direct diagnostic use
    # lightweight.  Production calls always pass the run's one emitter.
    events = events or _RunEventEmitter(recipe.name, None)
    emitted = emitted if emitted is not None else []
    if stage.optional and stage.plugin not in registry.names(stage.kind):
        return StageOutcome(stage.kind, stage.plugin, "skipped", "optional plugin not installed")
    factory = registry.get(stage.kind, stage.plugin)

    if stage.kind == "transform":
        transform = factory()
        # A field the frontend produced may legitimately be empty: a module of
        # parameters alone has no subprograms, so no effects and no call
        # graph, and is still a translation (its constants module).
        nothing_to_analyze = not facts.interface.get("subprograms")
        missing = [
            name
            for name in transform.requires
            if not getattr(facts, name, None) and not (nothing_to_analyze and name != "interface")
        ]
        if missing:
            return StageOutcome(
                stage.kind,
                stage.plugin,
                "failed",
                f"facts missing required fields {missing}; the frontend did not "
                "produce what this transform declared it needs",
            )
        if not transform.applicable(unit, facts):
            return StageOutcome(stage.kind, stage.plugin, "skipped", "not applicable to this unit")
        events.emit(
            RunEventEntity.CANDIDATE,
            RunEventAction.STARTED,
            status="running",
            reason_code="transform_applicable",
            reason=f"transform {stage.plugin!r} accepted the unit",
            unit_id=unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
        )
        try:
            unit_run.candidate = transform.apply(unit, facts, config)
        except RecastError as error:
            events.emit(
                RunEventEntity.CANDIDATE,
                RunEventAction.FINISHED,
                status="failed",
                reason_code="transform_refused",
                reason=str(error),
                unit_id=unit.uid,
                stage_index=stage_index,
                stage_kind=stage.kind,
                stage_plugin=stage.plugin,
            )
            return StageOutcome(stage.kind, stage.plugin, "failed", str(error))
        except Exception as error:
            # A plugin bug is this unit's failure, not the walk's end: one
            # dangling symlink in a corpus used to take every other unit's
            # verdict with it. The reason names the exception so the bug is
            # not mistaken for a refusal.
            reason = f"plugin exception: {_exception_reason(error)}"
            events.emit(
                RunEventEntity.CANDIDATE,
                RunEventAction.FINISHED,
                status="failed",
                reason_code="transform_exception",
                reason=reason,
                unit_id=unit.uid,
                stage_index=stage_index,
                stage_kind=stage.kind,
                stage_plugin=stage.plugin,
            )
            return StageOutcome(stage.kind, stage.plugin, "failed", reason)
        try:
            candidate_digest = unit_run.candidate.digest() if events.enabled else None
        except BaseException as error:
            events.emit(
                RunEventEntity.CANDIDATE,
                RunEventAction.FINISHED,
                status="aborted",
                reason_code="candidate_digest_exception",
                reason=_exception_reason(error),
                unit_id=unit.uid,
                stage_index=stage_index,
                stage_kind=stage.kind,
                stage_plugin=stage.plugin,
            )
            raise
        deferred = len(unit_run.candidate.deferred)
        # On disk beside the run's other candidates, so a later unit whose
        # translation imports this one finds it (``companion_paths``).
        _write_candidate(unit_run.candidate, workspace / "candidate")
        emitted.append(workspace / "candidate")
        events.emit(
            RunEventEntity.CANDIDATE,
            RunEventAction.FINISHED,
            status="ok",
            reason_code="candidate_produced",
            reason=f"{deferred} deferred block(s)" if deferred else "candidate produced",
            unit_id=unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
            candidate_digest=candidate_digest,
        )
        return StageOutcome(
            stage.kind, stage.plugin, "ok", f"{deferred} deferred block(s)" if deferred else ""
        )

    if stage.kind == "oracle":
        oracle = factory()
        if not oracle.applicable(unit, facts):
            # No reference for this unit is not a failed reference: the unit
            # is unverified, and says so, rather than broken or passed.
            return _incomplete(stage, "not applicable to this unit", waived)
        try:
            key = oracle.key(unit, facts, config)
            if key not in oracle_cache:
                oracle_cache[key] = oracle.materialize(unit, facts, workspace, executor, config)
        except RecastError as error:
            return StageOutcome(stage.kind, stage.plugin, "failed", str(error))
        except Exception as error:
            return StageOutcome(
                stage.kind, stage.plugin, "failed", f"plugin exception: {_exception_reason(error)}"
            )
        return StageOutcome(stage.kind, stage.plugin, "ok", key)

    if stage.kind == "verifier":
        if unit_run.candidate is None:
            return StageOutcome(
                stage.kind, stage.plugin, "failed", "no candidate to verify; transform never ran"
            )
        verifier = factory()
        # The candidates emitted before this unit, on disk: a translation that
        # imports a sibling's (``import bspline_kinds_module_numpy``) is
        # importable only beside it, and supplying that is the run's business.
        earlier = [str(p) for p in emitted if p != workspace / "candidate"]
        if earlier:
            config = {**config, "companion_paths": earlier}
        if not verifier.applicable(unit, facts):
            if stage.gate:
                return _incomplete(stage, "not applicable to this unit", waived)
            return StageOutcome(stage.kind, stage.plugin, "skipped", "not applicable to this unit")
        candidate_digest = unit_run.candidate.digest() if events.enabled else None
        events.emit(
            RunEventEntity.VERDICT,
            RunEventAction.STARTED,
            status="running",
            reason_code="verification_started",
            reason=f"verifier {stage.plugin!r} judging candidate",
            unit_id=unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
            candidate_digest=candidate_digest,
            verifier=stage.plugin,
        )
        try:
            verdict = verifier.verify(
                unit, unit_run.candidate, unit_run.oracle, workspace, executor, config
            )
        except InputProfileError:
            # The project's recast_inputs.py shaped a draw the reference
            # refused. That is the profile's fault, not this unit's: handed
            # down as a unit failure it would read as a translation defect
            # and send a repair agent after the engine. The walk ends on it.
            raise
        except Exception as error:
            # Fail closed: a verifier that crashed has not compared anything,
            # and the unit fails on that rather than the walk ending here.
            reason = f"plugin exception: {_exception_reason(error)}"
            events.emit(
                RunEventEntity.VERDICT,
                RunEventAction.FINISHED,
                status="failed",
                reason_code="verification_exception",
                reason=reason,
                unit_id=unit.uid,
                stage_index=stage_index,
                stage_kind=stage.kind,
                stage_plugin=stage.plugin,
                candidate_digest=candidate_digest,
                verifier=stage.plugin,
            )
            return StageOutcome(stage.kind, stage.plugin, "failed", reason)
        unit_run.verdicts.append(verdict)
        status = "ok" if verdict.passed else "failed"
        events.emit(
            RunEventEntity.VERDICT,
            RunEventAction.FINISHED,
            status=status,
            reason_code="verdict_passed" if verdict.passed else "verdict_failed",
            reason=verdict.detail,
            unit_id=unit.uid,
            stage_index=stage_index,
            stage_kind=stage.kind,
            stage_plugin=stage.plugin,
            candidate_digest=verdict.candidate,
            verifier=verdict.verifier,
            confidence=verdict.confidence.value,
            metrics=verdict.metrics,
        )
        return StageOutcome(
            stage.kind, stage.plugin, status, f"{verdict.confidence.value}: {verdict.detail}"
        )

    if stage.kind == "scanner":
        scanner = factory()
        family = getattr(scanner, "family", "audit")
        try:
            # Listed here rather than consumed lazily downstream: ``scan`` may
            # be a generator, and a generator that raises on its third item has
            # not run either. The exception has to surface where the stage's
            # status is decided.
            found = list(scanner.scan(unit, facts, workspace, executor, config))
        except ScannerUnavailable as error:
            unit_run.scans.append(
                ScanReport(
                    stage.plugin,
                    family,
                    "unavailable" if getattr(error, "missing_tool", None) else "error",
                )
            )
            return _incomplete(stage, str(error), waived)
        unit_run.findings.extend(found)
        # A scanner declared as a gate is hpc-devsecops's shape: what it found
        # is the verdict, at the bar the scanner declares for its own tool.
        # The bar also decides the gate summary's ``findings`` state, gate or
        # not, so that a non-gating stage still reports what it saw.
        bar = Severity(config.get("blocks_on", scanner.blocks_on))
        blocking = [f for f in found if _SEVERITY_ORDER[f.severity] >= _SEVERITY_ORDER[bar]]
        unit_run.scans.append(
            ScanReport(
                stage.plugin,
                family,
                "findings" if blocking else "passed",
                findings=len(found),
                critical=sum(f.severity is Severity.CRITICAL for f in found),
                high=sum(
                    _SEVERITY_ORDER[f.severity] >= _SEVERITY_ORDER[Severity.HIGH] for f in found
                ),
            )
        )
        if not stage.gate:
            return StageOutcome(stage.kind, stage.plugin, "ok", f"{len(found)} finding(s)")
        return StageOutcome(
            stage.kind,
            stage.plugin,
            "failed" if blocking else "ok",
            f"{len(found)} finding(s), {len(blocking)} at or above {bar.value}",
        )

    if stage.kind == "adjudicator":
        if not unit_run.findings:
            return StageOutcome(stage.kind, stage.plugin, "skipped", "no findings to adjudicate")
        adjudicator = factory()
        try:
            adjudicated = [
                adjudicator.adjudicate(finding, workspace, executor, config)
                for finding in unit_run.findings
            ]
        except ScannerUnavailable as error:
            # The findings stay as the scanners left them -- PLAUSIBLE, and
            # still on their way to the store. Dropping them because nobody
            # could adjudicate them would lose the only record that there was
            # something to adjudicate.
            return _incomplete(stage, str(error), waived)
        unit_run.findings = adjudicated
        confirmed = [f for f in unit_run.findings if f.disclosure is Disclosure.CONFIRMED]
        tally = Counter(f.disclosure.value for f in unit_run.findings)
        detail = ", ".join(f"{n} {name}" for name, n in sorted(tally.items()))
        # A confirmed finding is a real defect that nobody has fixed, so an
        # adjudicator stage declared as a gate fails on one. That is the same
        # thing hpc-devsecops does when it exits non-zero on findings, and the
        # reason the stage is worth gating on at all: an audit that reports
        # what it found and passes anyway is a report, not a gate.
        return StageOutcome(
            stage.kind,
            stage.plugin,
            "failed" if confirmed else "ok",
            detail,
        )

    if stage.kind == "store":
        store = _build_store(factory, config)
        if isinstance(store, FindingStore):
            # Findings, not Evidence. The two stores hold different things
            # under different access rules -- ``FindingStore.guard`` refuses a
            # record more sensitive than it can hold -- and walking a
            # FindingStore against ``verdicts`` recorded nothing while
            # reporting success.
            for finding in unit_run.findings:
                unit_run.records.append(store.put(finding))
            return StageOutcome(
                stage.kind, stage.plugin, "ok", f"{len(unit_run.findings)} finding(s) recorded"
            )
        for evidence_index, verdict in enumerate(unit_run.verdicts):
            events.emit(
                RunEventEntity.EVIDENCE,
                RunEventAction.STARTED,
                status="running",
                reason_code="evidence_recording",
                reason=f"recording verdict from {verdict.verifier!r}",
                unit_id=unit.uid,
                stage_index=stage_index,
                stage_kind=stage.kind,
                stage_plugin=stage.plugin,
                candidate_digest=verdict.candidate,
                evidence_index=evidence_index,
                verifier=verdict.verifier,
                confidence=verdict.confidence.value,
            )
            try:
                evidence = _evidence(recipe, executor_name, unit, unit_run, verdict)
                uri = store.put(evidence)
            except BaseException as error:
                events.emit(
                    RunEventEntity.EVIDENCE,
                    RunEventAction.FINISHED,
                    status="aborted",
                    reason_code="evidence_exception",
                    reason=f"record {evidence_index}: {_exception_reason(error)}",
                    unit_id=unit.uid,
                    stage_index=stage_index,
                    stage_kind=stage.kind,
                    stage_plugin=stage.plugin,
                    candidate_digest=verdict.candidate,
                    evidence_index=evidence_index,
                    verifier=verdict.verifier,
                    confidence=verdict.confidence.value,
                )
                raise
            unit_run.evidence.append(uri)
            events.emit(
                RunEventEntity.EVIDENCE,
                RunEventAction.FINISHED,
                status="ok",
                reason_code="evidence_recorded",
                reason=f"record {evidence_index} stored",
                unit_id=unit.uid,
                stage_index=stage_index,
                stage_kind=stage.kind,
                stage_plugin=stage.plugin,
                candidate_digest=verdict.candidate,
                evidence_uri=uri,
                evidence_index=evidence_index,
                verifier=verdict.verifier,
                confidence=verdict.confidence.value,
            )
        return StageOutcome(
            stage.kind, stage.plugin, "ok", f"{len(unit_run.verdicts)} verdict(s) recorded"
        )

    # Not reachable from a validated recipe -- ``_require_walkable`` refuses
    # these before any work starts. Kept as a failure rather than a skip
    # because the two are not the same answer, and this branch is what said
    # "skipped" for every scanner and adjudicator stage until now.
    return StageOutcome(
        stage.kind, stage.plugin, "failed", f"the runner does not walk {stage.kind!r} stages"
    )


def _write_candidate(candidate: Candidate, into: Path) -> None:
    """The candidate's files, as the differential gate stages them."""
    for path, content in candidate.files.items():
        target = into / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != content:
            target.write_bytes(content)


def _dependencies_first(selected: list[tuple[Unit, str]]) -> list[tuple[Unit, str]]:
    """The selected units, each after the selected units its frontend says it
    depends on (``attrs["uses"]``, uids), and otherwise in the order given.

    A translation that imports a sibling's translation is importable only
    once the sibling's exists: the kinds module before the module that
    ``use``s it. A dependency outside the selection, or a cycle, changes
    nothing -- the order given is kept where nothing says otherwise.
    """
    by_uid = {unit.uid: (unit, owner) for unit, owner in selected}
    ordered: list[tuple[Unit, str]] = []
    placed: set[str] = set()
    visiting: set[str] = set()

    def place(uid: str) -> None:
        if uid in placed or uid in visiting or uid not in by_uid:
            return
        visiting.add(uid)
        for needed in by_uid[uid][0].attrs.get("uses") or ():
            place(str(needed))
        visiting.discard(uid)
        placed.add(uid)
        ordered.append(by_uid[uid])

    for unit, _owner in selected:
        place(unit.uid)
    return ordered


def _selected_units(
    frontends: dict[str, Any],
    root: Path,
    recipe: Recipe,
    config: dict[str, Any],
    *,
    events: _RunEventEmitter,
    frontend_positions: dict[str, int],
    discovered_units: list[Unit] | None = None,
) -> list[tuple[Unit, str]]:
    """Every frontend's units, unioned, each paired with the one that owns it.

    Frontends are independent of each other: each reads the tree on its own and
    the sets are unioned, which is what lets one project hold more than one
    language. None of them sees another's Facts -- layering a domain's conventions
    onto Fortran analysis, say, happens inside a Frontend, not between two of
    them, which is why ``analyze`` takes no upstream Facts.

    Two frontends claiming one uid is an error rather than a first-wins. The
    Unit would carry one of their Facts and nothing downstream records which,
    so the run would be reproducible only by accident of declaration order.
    """
    discovered: list[tuple[Unit, str]] = []
    claimed: dict[str, str] = {}
    for name, frontend in frontends.items():
        stage_index = frontend_positions[name]
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.STARTED,
            status="running",
            reason_code="frontend_discovery_started",
            reason=f"frontend {name!r} discovering units",
            stage_index=stage_index,
            stage_kind="frontend",
            stage_plugin=name,
        )
        count = 0
        try:
            for unit in frontend.discover(root):
                if unit.uid in claimed:
                    raise ConfigError(
                        f"recipe {recipe.name!r}: frontends {claimed[unit.uid]!r} and "
                        f"{name!r} both discovered {unit.uid!r}. A Unit has one set of "
                        "Facts and no record of which frontend produced them, so one of "
                        "the two has to be narrowed -- by config, or by not declaring both."
                    )
                claimed[unit.uid] = name
                discovered.append((unit, name))
                if discovered_units is not None:
                    discovered_units.append(unit)
                count += 1
        except BaseException as error:
            events.emit(
                RunEventEntity.STAGE,
                RunEventAction.FINISHED,
                status="aborted",
                reason_code="frontend_discovery_exception",
                reason=_exception_reason(error),
                stage_index=stage_index,
                stage_kind="frontend",
                stage_plugin=name,
            )
            raise
        events.emit(
            RunEventEntity.STAGE,
            RunEventAction.FINISHED,
            status="ok",
            reason_code="frontend_discovery_completed",
            reason=f"discovered {count} unit(s)",
            stage_index=stage_index,
            stage_kind="frontend",
            stage_plugin=name,
        )

    wanted = config.get("units")
    if wanted:
        by_uid = {unit.uid: (unit, name) for unit, name in discovered}
        missing = [uid for uid in wanted if uid not in by_uid]
        if missing:
            raise ConfigError(f"units {missing} not found; discovered {sorted(by_uid)}")
        return [by_uid[uid] for uid in wanted]
    # Top-level units by default: a subprogram Unit exists for transforms at
    # that granularity, and analyzing both would do every file's work twice.
    return [(unit, name) for unit, name in discovered if unit.parent is None]


# The steps the runner walks per unit, in the order the recipe lists them.
_STEPS = frozenset({"transform", "oracle", "verifier", "scanner", "adjudicator", "store"})

# Kinds that belong in a recipe without being a step. ``executor`` declares the
# executor the oracles and verifiers receive; ``frontend`` runs once per unit
# before the walk. Both are read before the walk starts, and left out of it.
_NOT_STEPS = frozenset({"executor", "frontend"})

# Registered kinds that are not stages at all, and so are refused rather than
# ignored: an ``agent`` is consulted by a non-deterministic Transform, a
# ``recipe`` is what this *is*, and an ``engine`` is catalog metadata describing
# a recipe plus its artifact boundary. Naming them here rather than letting them
# fall through as unknown kinds is what keeps the three sets a partition of
# ``registry.KINDS``, so a new kind cannot be added without deciding which of
# the three it is.
_NOT_STAGES = frozenset({"agent", "recipe", "engine"})


# Kinds whose plugins take an ``Executor`` argument. A recipe declaring any of
# them declares an executor; ``Stage``'s docstring says the same.
_HANDED_AN_EXECUTOR = frozenset({"oracle", "verifier", "scanner", "adjudicator"})

_SEVERITY_ORDER = {s: i for i, s in enumerate(Severity)}
"""INFO < LOW < MEDIUM < HIGH < CRITICAL, in the order ``Severity`` declares them."""


def _repository_scanners(stages: list[Stage], registry: Registry) -> frozenset[str]:
    """Names of the declared scanners whose ``subject`` is the repository.

    Asks the plugin, because the subject is the scanner's declaration and not
    the recipe's -- a recipe does not know, and should not have to say, that
    gitleaks reads history. An optional scanner that is not installed has no
    subject to ask about and is left to ``_walk_stage`` to report as skipped.
    """
    names = set()
    for stage in stages:
        if stage.kind != "scanner" or stage.plugin not in registry.names("scanner"):
            continue
        if getattr(registry.get("scanner", stage.plugin)(), "subject", "unit") == "repository":
            names.add(stage.plugin)
    return frozenset(names)


def _scanner_families(stages: list[Stage], registry: Registry) -> dict[str, str]:
    """Scanner plugin -> family for the declared, installed scanners.

    Asked of the plugin for the same reason ``_repository_scanners`` asks: the
    family is the scanner's declaration. Used by ``RecipeRun.gate_summary`` to
    name the planes the recipe has, whether or not they got to run.
    """
    families: dict[str, str] = {}
    for stage in stages:
        if stage.kind != "scanner" or stage.plugin not in registry.names("scanner"):
            continue
        families[stage.plugin] = getattr(registry.get("scanner", stage.plugin)(), "family", "audit")
    return families


def _git_head(root: Path) -> str | None:
    """The commit ``root`` is checked out at, read from ``.git`` without a process.

    The gate summary names the commit it describes, as ``hpc-devsecops`` does
    with ``git rev-parse HEAD``. Nothing here may leave the process without an
    Executor, so this reads the files git keeps: ``HEAD``, the ref it points
    at, ``packed-refs``, and for a worktree the ``gitdir`` and ``commondir``
    indirections. ``None`` when ``root`` is not a checkout or the ref cannot be
    resolved; the caller writes ``unknown``, never a guess.
    """
    git = root / ".git"
    try:
        if git.is_file():
            text = git.read_text().strip()
            if not text.startswith("gitdir:"):
                return None
            git = (root / text.split(":", 1)[1].strip()).resolve()
        head = (git / "HEAD").read_text().strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head or None
    ref = head.split(":", 1)[1].strip()
    bases = [git]
    try:
        bases.append((git / (git / "commondir").read_text().strip()).resolve())
    except OSError:
        pass
    for base in bases:
        loose = base / ref
        try:
            if loose.is_file():
                return loose.read_text().strip() or None
            packed = base / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref:
                        return parts[0]
        except OSError:
            continue
    return None


def missing_tools(
    stages: list[Stage], config: dict[str, Any], *, registry: Registry = REGISTRY
) -> dict[str, str]:
    """Stage plugin -> why it cannot run here, for the stages that declare a ``tool``.

    The preflight. A scanner that wraps gitleaks will say so at scan time by
    raising ``ScannerUnavailable``, and the run will be ``incomplete`` -- two
    stages in, after the frontend has read the tree. ``recast plan`` asks this
    first, which is the same preference the rest of this repository states:
    a problem worth reporting in a second rather than later.

    Only for installed plugins of the kinds that wrap tools. A plugin that is
    not registered is a different problem and ``plan`` already reports it.
    """
    out: dict[str, str] = {}
    for stage in stages:
        if stage.kind not in ("scanner", "adjudicator"):
            continue
        if stage.plugin not in registry.names(stage.kind):
            continue
        plugin = registry.get(stage.kind, stage.plugin)()
        declared = getattr(plugin, "tool", None)
        if not declared:
            continue
        tools = (declared,) if isinstance(declared, str) else tuple(declared)
        stage_config = {**stage.config, **config.get("stages", {}).get(stage.plugin, {})}
        absent = [
            stage_config.get(tool, tool)
            for tool in tools
            if shutil.which(stage_config.get(tool, tool)) is None
        ]
        if absent:
            out[stage.plugin] = f"{' and '.join(absent)} not on PATH"
    return out


def _incomplete(stage: Stage, detail: str, waived: frozenset[str]) -> StageOutcome:
    """The stage could not run. Neither a pass nor a failure, and not silent."""
    allowed = stage.plugin in waived
    return StageOutcome(
        stage.kind,
        stage.plugin,
        "incomplete",
        f"{detail} (waived)" if allowed else detail,
        waived=allowed,
    )


def _waived(recipe: Recipe, stages: list[Stage], config: dict[str, Any]) -> frozenset[str]:
    """Plugins whose ``incomplete`` the operator has agreed not to count.

    ``config["allow_incomplete"]`` is a list of plugin names. It exists because
    the alternative to a waiver is worse than either: an operator whose LLM
    audit scanner has no API key on this machine, and whose only way to get a
    green run is to delete the stage from the recipe, has been given a reason
    to make the recipe lie rather than the run.

    Three things it deliberately does not do. It does not silence the outcome
    -- the stage still reports ``incomplete``, and still says ``(waived)``, so
    the difference between a waived run and a clean one is visible in the same
    place it would otherwise be invisible. It does not accept a name no stage
    declares, because a waiver that matches nothing reads as coverage and is
    the failure `docs/disclosure-ledger.md` warns about for hygiene patterns.
    And it does not apply to a gate: waiving a gate's unavailability means the
    gate can be absent from a passing run, which is the same argument that
    makes an optional gate a contradiction.
    """
    names = config.get("allow_incomplete") or []
    if isinstance(names, str):
        raise ConfigError("allow_incomplete is a list of plugin names, not a single string")
    declared = {stage.plugin for stage in stages}
    unknown = sorted(name for name in names if name not in declared)
    if unknown:
        raise ConfigError(
            f"allow_incomplete names {unknown}, which recipe {recipe.name!r} does not declare; "
            "a waiver that matches nothing reads as coverage"
        )
    gates = sorted(s.plugin for s in stages if s.gate and s.plugin in set(names))
    if gates:
        raise ConfigError(
            f"allow_incomplete names gate stage(s) {gates}; a gate that may be absent from a "
            "passing run is not a gate. Drop the gate or drop the waiver -- deliberately, "
            "and in the recipe where a reader can see it."
        )
    return frozenset(names)


def _require_valid_bars(recipe: Recipe, stages: list[Stage], config: dict[str, Any]) -> None:
    """``config["blocks_on"]`` has to name a ``Severity`` -- checked here so a
    typo fails in a second rather than as a ``ValueError`` two scans in."""
    for stage in stages:
        if stage.kind != "scanner":
            continue
        merged = {**stage.config, **config.get("stages", {}).get(stage.plugin, {})}
        if "blocks_on" not in merged:
            continue
        try:
            Severity(merged["blocks_on"])
        except ValueError as error:
            raise ConfigError(
                f"recipe {recipe.name!r}, stage {stage.plugin!r}: blocks_on must be one of "
                f"{[s.value for s in Severity]}, not {merged['blocks_on']!r}"
            ) from error


def _require_walkable(recipe: Recipe, stages: list[Stage]) -> None:
    """Refuse a stage the runner would not walk, before anything runs.

    ``_walk_stage`` used to answer ``skipped`` for a kind it did not handle --
    the same word an uninstalled optional plugin gets -- so a recipe could
    declare a scanner, an adjudicator and a gate, walk none of them, and report
    that every unit passed. Failing here instead is the same reasoning
    ``Recipe.validate`` gives for itself: a problem worth reporting in a second
    rather than three hours in.

    Runs before ``_require_available`` deliberately. A kind the runner has never
    heard of has no registered plugins either, so checking availability first
    would report a missing plugin -- naming the plugin, which is fine, as the
    problem, which it is not.
    """
    unwalkable = sorted({s.kind for s in stages if s.kind not in _STEPS | _NOT_STEPS})
    if unwalkable:
        raise ConfigError(
            f"recipe {recipe.name!r} declares stage kind(s) {unwalkable} that the "
            f"runner does not walk; stages are {sorted(_STEPS | _NOT_STEPS)}"
        )


def _findings_root(root: Path) -> Path:
    """Where embargoed findings go when the operator has not said.

    Deliberately *not* under ``root``. Everything else the engine writes belongs
    beside the source it describes, and the evidence store is meant to be
    committed -- but a ``Finding`` defaults to ``Access.EMBARGOED``, and a
    default that puts one inside the working tree is one ``git add -A`` from
    publishing it. ``FilesystemFindingStore`` refuses such a root outright; this
    is what keeps the shipped ``audit`` recipe from meeting that refusal on
    every run rather than only when someone misconfigures it.

    Per project, because two checkouts' findings are not interchangeable, and
    keyed by the absolute path rather than by the directory name, because two
    clones of one repository are two projects here and would otherwise share a
    directory. ``RECAST_FINDINGS_HOME`` overrides the base for anyone who keeps
    embargoed material somewhere specific -- an encrypted volume, a host that is
    not this one.
    """
    home = os.environ.get("RECAST_FINDINGS_HOME")
    base = Path(home).expanduser() if home else Path.home() / WORKSPACE_DIRNAME / "findings"
    resolved = root.expanduser().resolve()
    key = hashlib.sha256(str(resolved).encode()).hexdigest()[:12]
    return base / f"{resolved.name or 'root'}-{key}"


def output_root(root: Path, config: dict[str, Any]) -> Path:
    """Where this run's candidates and evidence go: ``output/<project>/``.

    Outside the source tree by default, and named after it rather than hidden
    inside it. Two reasons, and the second is the one that bites: generated
    code written into a checkout is one ``git add -A`` from being committed as
    if it were source, and a ``Frontend`` that discovers it on the next pass
    offers to translate the last run's scaffolding.

    The project segment is the tree's own directory name, so
    ``corpus/toy_physics`` and ``corpus/.build/numfor`` land in
    ``output/toy_physics`` and ``output/numfor`` -- readable, and the thing a
    person asking "where did it go" already knows. Two trees whose basenames
    collide share a directory; keying by a path hash instead would be correct
    and unreadable, and readable is what this directory is for. Override when
    that matters.

    Two overrides, and they are not the same thing. ``config["output"]`` names
    this run's directory outright, project segment included.
    ``RECAST_OUTPUT_HOME`` moves only the base that the project segment hangs
    under -- the same shape ``RECAST_FINDINGS_HOME`` has, and what a test
    harness wants: every run in the process lands somewhere disposable
    without any of them naming a path.
    """
    configured = config.get("output")
    if configured:
        return Path(configured).expanduser().resolve()
    home = os.environ.get("RECAST_OUTPUT_HOME")
    base = Path(home).expanduser() if home else Path.cwd() / OUTPUT_DIRNAME
    return (base / (root.name or "root")).resolve()


def _build_store(factory: Any, config: dict[str, Any]) -> Any:
    """Construct a store, rooted where its access class belongs.

    A FindingStore may not share the evidence directory, and may not sit under
    the project root at all -- see ``_findings_root``. The kind is taken from
    the registered class where there is one, and both shipped stores are
    classes. A store supplied as a factory *function* is built with the evidence
    root, which is the safe direction to be wrong in: a FindingStore built there
    refuses to operate rather than quietly writing an embargoed record into the
    checkout.
    """
    findings = isinstance(factory, type) and issubclass(factory, FindingStore)
    root = Path(config.get("root", "."))
    output = Path(config.get("output") or output_root(root, {}))
    default = _findings_root(root) if findings else output / "evidence"
    return factory(**_store_config(config, default))


def _store_config(config: dict[str, Any], default_root: Path) -> dict[str, Any]:
    """What a store's constructor sees: its own keys, and a resolved root.

    A store is the one plugin constructed inside the walk, so the per-call
    facts ``call_config`` adds -- ``root``, ``range`` -- arrive here and have
    to be taken back out. ``range`` was not, and the first pre-push hook
    invocation with a real range was what found it: a constructor given a
    keyword it has no parameter for does not skip the key, it refuses to
    construct.
    """
    prepared = dict(config)
    prepared.pop("range", None)
    prepared.pop("output", None)
    prepared.pop("run_workspace", None)
    root = Path(prepared.pop("root", "."))
    store_root = Path(prepared.pop("store_root", default_root))
    if not store_root.is_absolute():
        store_root = root / store_root
    prepared["root"] = store_root
    return prepared


def _evidence(
    recipe: Recipe, executor_name: str, unit: Unit, unit_run: UnitRun, verdict: Verdict
) -> Evidence:
    candidate = unit_run.candidate
    oracle_ref = unit_run.oracle
    return Evidence(
        unit=unit.uid,
        verdict=verdict,
        recipe=recipe.name,
        executor=executor_name,
        artifact={
            "name": unit.uid,
            "files": sorted(str(p) for p in (candidate.files if candidate else {})),
            "digest": candidate.digest() if candidate else "",
            "transform": candidate.transform if candidate else "",
        },
        reference={"oracle": oracle_ref.oracle, "key": oracle_ref.key},
        environment={
            "engine": f"recast {__version__}",
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        meta={"timestamp": datetime.now(UTC).isoformat()},
    )


def _require_one_transform(recipe: Recipe, stages: list[Stage]) -> None:
    """One Transform produces the Candidate, in one pass.

    Stacking two transform stages does not compose them. The runner keeps one
    Candidate per Unit, so the second stage's would replace the first's -- and
    with it the first's files *and* its ``deferred`` list, which is precisely
    the hand-off anyone stacking them was reaching for. Composition happens
    inside a Transform instead: rules first, an ``AgentProvider`` for the sites
    they refused, one Candidate out. See ``plugins/transform.py``.

    Refusing here rather than at declaration time because a recipe may branch
    on config, so the stage list is only knowable once the config is.
    """
    transforms = [stage.plugin for stage in stages if stage.kind == "transform"]
    if len(transforms) > 1:
        raise ConfigError(
            f"recipe {recipe.name!r} declares {len(transforms)} transform stages "
            f"({', '.join(transforms)}); a Unit has one Candidate, so all but the last "
            "would be discarded along with what they deferred. Compose inside one "
            "Transform."
        )


def _require_available(stages: list[Stage], registry: Registry) -> None:
    missing = [
        f"{stage.kind}:{stage.plugin}"
        for stage in stages
        if not stage.optional and stage.plugin not in registry.names(stage.kind)
    ]
    if missing:
        raise ConfigError(
            f"required plugin(s) not registered: {', '.join(missing)}; "
            "see `recast plan` for the full table"
        )
