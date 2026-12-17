"""``fullmodel.bitwise``: run the carved model and hold it to the pinned run, bit for bit.

The gate a carve-out cannot do without: the whole model, carved, at the
reference's rank count, its output compared with the reference's with no
tolerance at all. Two things make the comparison mean something, and both are
checked here rather than trusted:

**The run is the candidate's.** The project's build produces the carved tree,
and the tree records which patch and file contents went into it (the manifest's
``carved`` section). Before submitting and again after the run, that record must
name exactly the Candidate's patches and files, by content hash, at the pinned
revision. A run of anything else -- a tree prepared from an older patch, a file
edited by hand -- is not evidence about this Candidate, and fails.

**The reference is the oracle's.** The job is told where the reference run is
(``{reference}``, the ``pinned-run`` oracle's directory) instead of finding one
itself.

The comparison is the project's own tool, run inside the job, because reading a
model's output format is domain knowledge the engine does not import. It writes
a JSON verdict the gate reads (``result``, with the boolean at ``result_key``);
the tool and its exit status are recorded beside the answer. Stage config::

    {"job": {...},                                   # see recast.refactor.jobs
     "result": "{workspace}/compare.json", "result_key": "bfb",
     "metrics_keys": ["variables", "differing"]}

Every way of not finishing -- no provenance, a refused or failed job, no result,
a result that contradicts the job's exit status -- is ``FAILED``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recast.model import Candidate, Confidence, OracleRef, Unit, Verdict
from recast.plugins.executor import Executor
from recast.plugins.verifier import Verifier
from recast.refactor import jobs


def provenance_mismatch(candidate: Candidate, root: Path) -> list[str]:
    """Why the carved tree is not this candidate's; empty when it is."""
    carve = candidate.notes.get("carve") or {}
    carved = carve.get("carved")
    if not carved:
        return ["the manifest names no carved tree, so the run cannot be tied to the candidate"]
    record_path = root / carved["path"] / carved["provenance"]
    try:
        record = json.loads(record_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return [f"carved tree record {record_path} unreadable: {error}"]
    problems = []
    for key, notes, what in (
        (carved["patches_key"], carve.get("patches", []), "patch"),
        (carved["files_key"], carve.get("files", []), "file"),
    ):
        recorded = record.get(key)
        if not isinstance(recorded, dict):
            problems.append(f"record has no {key!r} table")
            continue
        expected = {n["source"]: n["sha256"] for n in notes}
        for source in sorted(set(expected) | set(recorded)):
            if source not in recorded:
                problems.append(f"{what} {source} is in the candidate, not in the carved tree")
            elif source not in expected:
                problems.append(f"{what} {source} is in the carved tree, not in the candidate")
            elif recorded[source] != expected[source]:
                problems.append(f"{what} {source} differs from the candidate's")
    revision_key = carved.get("revision_key")
    if revision_key:
        revision = carve.get("upstream", {}).get("revision")
        recorded_revision = record.get(revision_key)
        values = (
            set(recorded_revision.values())
            if isinstance(recorded_revision, dict)
            else {recorded_revision}
        )
        if revision not in values:
            recorded_values = sorted(map(str, values))
            problems.append(f"carved tree records revision(s) {recorded_values}, not {revision}")
    return problems


class FullModelBitwise(Verifier):
    name = "fullmodel.bitwise"
    provides = Confidence.BIT_EXACT

    def applicable(self, unit: Unit, facts: Any) -> bool:
        return unit.kind == "component"

    def verify(
        self,
        unit: Unit,
        candidate: Candidate,
        oracle: OracleRef,
        workspace: Path,
        executor: Executor,
        config: dict[str, Any],
    ) -> Verdict:
        digest = candidate.digest()

        def failed(detail: str, **metrics: Any) -> Verdict:
            return Verdict(
                unit=unit.uid,
                candidate=digest,
                verifier=self.name,
                confidence=Confidence.FAILED,
                metrics=metrics,
                detail=detail,
            )

        root = Path(config["root"])
        handle = oracle.handle if oracle is not None else None
        if not isinstance(handle, dict) or not handle.get("output"):
            return failed("no pinned reference run to compare against")
        if not config.get("job") or not config.get("result"):
            return failed("fullmodel.bitwise needs 'job' and 'result' in its stage config")
        before = provenance_mismatch(candidate, root)
        if before:
            return failed(
                "the carved tree is not the candidate: " + "; ".join(before[:5]), provenance=before
            )
        run_dir = workspace / "fullmodel"
        run_dir.mkdir(parents=True, exist_ok=True)
        values = {
            "root": str(root),
            "workspace": str(run_dir),
            "reference": str(handle["output"]),
            "candidate": digest,
        }
        specs = config["job"] if isinstance(config["job"], list) else [config["job"]]
        label = f"{self.name}:{unit.uid}"
        try:
            built = [
                jobs.build(spec, root, values, label=label if len(specs) == 1 else f"{label}:{i}")
                for i, spec in enumerate(specs)
            ]
            result_path = Path(jobs.fill(str(config["result"]), values))
        except Exception as error:  # a bad config cannot run; fail closed
            return failed(f"job not built: {error}")
        run = built[-1]
        if handle.get("ranks") and "ranks" not in run.resources:
            # The candidate runs at the reference's scale or not at all: the
            # executor refuses a job script that asks for anything else. Jobs
            # before the run (building the image, say) keep their own size.
            run.resources["ranks"] = handle["ranks"]
        for index, job in enumerate(built):
            job.resources.setdefault("log", str(run_dir / f"job-{index}.log"))
        if result_path.exists():
            # A stale answer left by an earlier run must not be read as this one's.
            result_path.unlink()
        metrics: dict[str, Any] = {
            "jobs": [],
            "reference": str(handle["output"]),
            "result": str(result_path),
        }
        for index, job in enumerate(built):
            try:
                submitted = executor.submit(job)
            except Exception as error:
                return failed(f"executor refused job {index}: {error}", **metrics)
            result = executor.wait(submitted, job.timeout_s)
            metrics["jobs"].append(
                {
                    "job": submitted,
                    "returncode": result.returncode,
                    "log": str(result.artifacts.get("log", "")),
                }
            )
            if index < len(built) - 1 and not result.ok:
                tail = (result.stderr or result.stdout)[-1500:]
                return failed(
                    f"job {index} ({submitted}) ended {result.returncode} before the run: {tail}",
                    **metrics,
                )
        metrics.update(job=submitted, returncode=result.returncode)
        try:
            answer = json.loads(result_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            tail = (result.stderr or result.stdout)[-1500:]
            return failed(
                f"no comparison result ({error}); job {submitted} ended "
                f"{result.returncode}: {tail}",
                **metrics,
            )
        key = str(config.get("result_key") or "bfb")
        identical = answer.get(key)
        for name in config.get("metrics_keys") or []:
            if name in answer:
                metrics[name] = answer[name]
        metrics[key] = identical
        after = provenance_mismatch(candidate, root)
        if after:
            return failed(
                "the carved tree changed during the run: " + "; ".join(after[:5]),
                provenance=after,
                **metrics,
            )
        if identical is not True:
            return failed(f"output differs from the reference ({key} = {identical!r})", **metrics)
        if not result.ok:
            return failed(
                f"the comparison says identical but job {submitted} ended "
                f"{result.returncode}; not trusted",
                **metrics,
            )
        return Verdict(
            unit=unit.uid,
            candidate=digest,
            verifier=self.name,
            confidence=Confidence.BIT_EXACT,
            metrics=metrics,
            detail=f"identical to the pinned run at {handle['output']} (job {submitted})",
        )


def factory(**_config: Any) -> FullModelBitwise:
    return FullModelBitwise()
