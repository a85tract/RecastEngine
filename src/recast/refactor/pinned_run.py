"""``pinned-run``: the untouched model, run at its pinned revision and rank count.

The reference a carve-out is judged against is a run of the model it was carved
from, at the revision the manifest pins. Producing one is a batch job, so the
oracle reuses a run that is already there -- the project's own reference run,
typically -- and only submits ``job`` when there is none. It never writes into
a run directory that exists: a reference is overwritten exactly once, by
accident, and every verdict before that point silently loses its meaning.

Stage config::

    {"output": "<the reference run's directory>",
     "expect": ["*.cam.h0.*.nc"],            # what a complete run left there
     "key_files": ["<executable>", "<namelist>"],
     "ranks": 512, "steps": 50,
     "job": {...}}                           # optional; see recast.refactor.jobs

The key folds the pinned revision, ranks, steps, the job description and the
bytes of every ``key_files`` entry -- the executable and namelists are what
move a run's numbers, and a path is not.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from recast.errors import ConfigError, OracleUnavailable
from recast.model import Facts, OracleRef, Unit
from recast.plugins.executor import Executor
from recast.plugins.oracle import Oracle
from recast.refactor import jobs
from recast.refactor.manifest import sha256_file


def _path(value: Any, root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def complete(output: Path, expect: list[str]) -> dict[str, list[str]]:
    """What each expected pattern matched; an empty list is a missing part."""
    return {pattern: sorted(p.name for p in output.glob(pattern)) for pattern in expect}


class PinnedRun(Oracle):
    name = "pinned-run"
    cost = "batch"

    def applicable(self, unit: Unit, facts: Facts) -> bool:
        return unit.kind == "component"

    def key(self, unit: Unit, facts: Facts, config: dict[str, Any]) -> str:
        if not config.get("output"):
            raise ConfigError("pinned-run: 'output', the reference run's directory, is required")
        root = Path(config["root"])
        files = {}
        for entry in config.get("key_files") or []:
            path = _path(entry, root)
            if not path.is_file():
                raise ConfigError(f"pinned-run: key file {entry!r} is missing")
            files[str(entry)] = sha256_file(path)
        material = {
            "oracle": self.name,
            "unit": unit.uid,
            "revision": facts.provenance.get("upstream_revision"),
            "ranks": config.get("ranks"),
            "steps": config.get("steps"),
            "expect": sorted(config.get("expect") or []),
            "job": jobs.describe(config.get("job")),
            "key_files": files,
        }
        return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()

    def materialize(
        self,
        unit: Unit,
        facts: Facts,
        workspace: Path,
        executor: Executor,
        config: dict[str, Any],
    ) -> OracleRef:
        root = Path(config["root"])
        output = _path(config["output"], root)
        expect = list(config.get("expect") or [])
        if not expect:
            raise ConfigError("pinned-run: 'expect' must name what a complete run leaves")
        handle: dict[str, Any] = {
            "output": str(output),
            "reused": True,
            "ranks": config.get("ranks"),
        }
        if output.exists():
            found = complete(output, expect)
            missing = [p for p, names in found.items() if not names]
            if missing:
                raise OracleUnavailable(
                    f"reference run at {output} exists but lacks {', '.join(missing)}; "
                    "it is not overwritten -- complete it or point 'output' elsewhere"
                )
        elif not config.get("job"):
            raise OracleUnavailable(f"no reference run at {output} and no 'job' to produce one")
        else:
            job = jobs.build(
                config["job"],
                root,
                {
                    "root": str(root),
                    "workspace": str(workspace),
                    "reference": str(output),
                    "candidate": "",
                },
                label=f"{self.name}:{unit.uid}",
            )
            if config.get("ranks") and "ranks" not in job.resources:
                job.resources["ranks"] = config["ranks"]
            job.resources.setdefault("log", str(workspace / "pinned-run.log"))
            submitted = executor.submit(job)
            result = executor.wait(submitted, job.timeout_s)
            handle.update({"reused": False, "job": submitted, "returncode": result.returncode})
            if not result.ok:
                tail = (result.stderr or result.stdout)[-2000:]
                raise OracleUnavailable(
                    f"reference job {submitted} ended with {result.returncode}: {tail}"
                )
            found = complete(output, expect)
            missing = [p for p, names in found.items() if not names]
            if missing:
                raise OracleUnavailable(
                    f"reference job {submitted} finished but {output} lacks {', '.join(missing)}"
                )
        handle["files"] = found
        return OracleRef(
            unit=unit.uid,
            oracle=self.name,
            key=self.key(unit, facts, config),
            handle=handle,
            cost=self.cost,
        )


def factory(**_config: Any) -> PinnedRun:
    return PinnedRun()
