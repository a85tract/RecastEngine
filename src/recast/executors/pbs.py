"""The PBS executor: a Job is a job script handed to ``qsub``, waited for through ``qstat``.

A batch gate's Job names a job script (``argv == [script]``) whose ``#PBS``
directives already say what the run needs; this executor submits it, adds the
account, queue and environment it was configured with, and waits for the
scheduler to report it finished. Which account and queue is site knowledge, so
both arrive as configuration and nothing here names a machine.

It refuses rather than shrinks. A Job asking for ``ranks``/``nodes`` that the
script's ``select`` does not provide is declined at submission -- a 512-rank
gate run on whatever the script happened to ask for would produce a verdict
about a different run.

Stage config::

    {"account": "<allocation>", "queue": "main", "poll_seconds": 30,
     "log_dir": "<where logs go when a Job names none>"}
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from recast.plugins.executor import Executor, Job, JobResult

Runner = Callable[[Sequence[str], Path | None], tuple[int, str, str]]

_SELECT = re.compile(r"^#PBS\s+-l\s+(?:.*[,\s])?select=([^\s,]+)", re.MULTILINE)


def _run(argv: Sequence[str], cwd: Path | None) -> tuple[int, str, str]:
    proc = subprocess.run(  # noqa: S603
        list(argv), cwd=cwd, capture_output=True, text=True, check=False
    )
    return proc.returncode, proc.stdout, proc.stderr


def requested(script: str) -> dict[str, int]:
    """Nodes, ranks and GPUs a job script's ``select`` asks for (summed over chunks)."""
    totals = {"nodes": 0, "ranks": 0, "gpus": 0}
    for select in _SELECT.findall(script):
        for chunk in select.split("+"):
            fields = chunk.split(":")
            count = int(fields[0]) if fields[0].isdigit() else 1
            spec: dict[str, str] = dict(f.split("=", 1) for f in fields if "=" in f)
            totals["nodes"] += count
            totals["ranks"] += count * int(spec.get("mpiprocs") or spec.get("ncpus") or "1")
            totals["gpus"] += count * int(spec.get("ngpus") or "0")
    return totals


@dataclass
class PBSExecutor(Executor):
    name: str = "pbs"
    supports_batch: bool = True
    account: str = ""
    queue: str = ""
    poll_seconds: float = 30.0
    log_dir: str = ""
    runner: Runner = _run
    sleep: Callable[[float], None] = time.sleep
    _logs: dict[str, Path] = field(default_factory=dict)

    def submit(self, job: Job) -> str:
        if len(job.argv) != 1:
            raise RuntimeError(
                f"pbs executor submits one job script; {job.label!r} gave {list(job.argv)} "
                "-- pass arguments through the Job's env"
            )
        script = Path(job.argv[0])
        if not script.is_absolute():
            script = Path(job.cwd) / script
        if not script.is_file():
            raise RuntimeError(f"no job script at {script}")
        asks = requested(script.read_text(errors="replace"))
        for key in ("ranks", "nodes", "gpus"):
            want: Any = job.resources.get(key)
            if want is not None and int(want) != asks[key]:
                raise RuntimeError(
                    f"{job.label!r} needs {key}={want} but {script.name} asks the scheduler "
                    f"for {key}={asks[key]}; refusing rather than running a different job"
                )
        bad = [k for k, v in job.env.items() if "," in v or "," in k]
        if bad:
            raise RuntimeError(f"qsub -v cannot carry a comma; offending variables: {bad}")
        stem = (job.label or "job").replace(":", "-").replace("/", "-")
        default_dir = Path(self.log_dir) if self.log_dir else Path(job.cwd) / ".recast-pbs"
        log = Path(job.resources.get("log") or default_dir / f"{stem}-{uuid.uuid4().hex[:8]}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        argv = ["qsub"]
        if self.account:
            argv += ["-A", self.account]
        if self.queue:
            argv += ["-q", self.queue]
        argv += ["-j", "oe", "-o", str(log)]
        if job.env:
            argv += ["-v", ",".join(f"{k}={v}" for k, v in sorted(job.env.items()))]
        argv.append(str(script))
        code, out, err = self.runner(argv, Path(job.cwd))
        handle = out.strip().splitlines()[-1].strip() if out.strip() else ""
        if code != 0 or not handle:
            raise RuntimeError(f"qsub refused {script.name}: {err.strip() or out.strip()}")
        self._logs[handle] = log
        return handle

    def _state(self, handle: str) -> tuple[str, int | None]:
        code, out, _ = self.runner(["qstat", "-x", "-f", "-F", "json", handle], None)
        if code != 0:
            return "?", None
        try:
            info = json.loads(out)["Jobs"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return "?", None
        record: dict[str, Any] = info.get(handle) or next(iter(info.values()), {})
        status = record.get("Exit_status")
        return str(record.get("job_state", "?")), int(status) if status is not None else None

    def wait(self, handle: str, timeout_s: float | None = None) -> JobResult:
        log = self._logs.get(handle)
        started = time.monotonic()
        unknown = 0
        while True:
            state, status = self._state(handle)
            if state == "F":
                break
            unknown = unknown + 1 if state == "?" else 0
            if unknown >= 10:
                return JobResult(127, self._read(log), f"qstat lost job {handle}", self._art(log))
            if timeout_s is not None and time.monotonic() - started > timeout_s:
                self.cancel(handle)
                return JobResult(
                    124, self._read(log), f"timeout after {timeout_s}s; job deleted", self._art(log)
                )
            self.sleep(self.poll_seconds)
        # The log is staged out as the job ends; give it a moment to land.
        for _ in range(12):
            if log is None or log.exists():
                break
            self.sleep(min(self.poll_seconds, 5.0))
        code = status if status is not None else 1
        return JobResult(
            code, self._read(log), "" if code == 0 else f"exit status {code}", self._art(log)
        )

    def cancel(self, handle: str) -> None:
        self.runner(["qdel", handle], None)

    @staticmethod
    def _read(log: Path | None) -> str:
        if log is None or not log.exists():
            return ""
        return log.read_text(errors="replace")

    @staticmethod
    def _art(log: Path | None) -> dict[str, Path]:
        return {"log": log} if log is not None else {}


def factory(**config: Any) -> PBSExecutor:
    return PBSExecutor(
        account=str(config.get("account") or ""),
        queue=str(config.get("queue") or ""),
        poll_seconds=float(config.get("poll_seconds") or 30.0),
        log_dir=str(config.get("log_dir") or ""),
    )
