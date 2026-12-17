"""The PBS executor against a scripted qsub/qstat: what it submits, refuses and reports."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from recast.executors import pbs
from recast.plugins.executor import Job

SCRIPT = """#!/bin/bash
#PBS -N gate
#PBS -q develop
#PBS -l select=4:ncpus=64:mpiprocs=128:ompthreads=1:mem=110GB
#PBS -l walltime=00:30:00
echo run
"""


class _Scheduler:
    """qsub hands out an id; qstat reports the states it is given, then the exit."""

    def __init__(self, states: Sequence[str] = ("Q", "R", "F"), exit_status: int = 0) -> None:
        self.states = list(states)
        self.exit_status = exit_status
        self.calls: list[list[str]] = []
        self.log: Path | None = None

    def __call__(self, argv: Sequence[str], cwd: Path | None) -> tuple[int, str, str]:
        argv = list(argv)
        self.calls.append(argv)
        if argv[0] == "qsub":
            self.log = Path(argv[argv.index("-o") + 1])
            return 0, "4242.server\n", ""
        if argv[0] == "qstat":
            state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            record = {"job_state": state}
            if state == "F":
                record["Exit_status"] = self.exit_status
                assert self.log is not None
                self.log.write_text("model ran\n")
            return 0, json.dumps({"Jobs": {"4242.server": record}}), ""
        return 0, "", ""


def _executor(scheduler: _Scheduler, **kwargs: object) -> pbs.PBSExecutor:
    return pbs.PBSExecutor(runner=scheduler, sleep=lambda _s: None, **kwargs)  # type: ignore[arg-type]


def _job(tmp_path: Path, **resources: object) -> Job:
    (tmp_path / "gate.pbs").write_text(SCRIPT)
    return Job(
        argv=["gate.pbs"],
        cwd=tmp_path,
        env={"REFERENCE": "/runs/reference"},
        resources={"log": str(tmp_path / "logs/gate.log"), **resources},
        label="fullmodel.bitwise:component:toy",
    )


def test_the_scripts_select_says_how_many_nodes_ranks_and_gpus() -> None:
    assert pbs.requested(SCRIPT) == {"nodes": 4, "ranks": 512, "gpus": 0}
    gpu = "#PBS -l select=4:ncpus=64:mpiprocs=128:ngpus=4:gpu_type=a100\n"
    assert pbs.requested(gpu) == {"nodes": 4, "ranks": 512, "gpus": 16}
    assert pbs.requested("#PBS -l select=1:ncpus=8+2:ncpus=4:mpiprocs=2\n")["ranks"] == 12


def test_a_job_is_submitted_with_the_configured_account_queue_and_environment(
    tmp_path: Path,
) -> None:
    scheduler = _Scheduler()
    executor = _executor(scheduler, account="ACCT", queue="main")
    result = executor.run(_job(tmp_path, ranks=512, nodes=4))
    qsub = scheduler.calls[0]
    assert qsub[:5] == ["qsub", "-A", "ACCT", "-q", "main"]
    assert qsub[qsub.index("-v") + 1] == "REFERENCE=/runs/reference"
    assert qsub[-1] == str(tmp_path / "gate.pbs")
    assert result.ok and result.stdout == "model ran\n"
    assert result.artifacts["log"] == tmp_path / "logs/gate.log"


def test_a_run_at_a_different_scale_is_refused_not_shrunk(tmp_path: Path) -> None:
    scheduler = _Scheduler()
    with pytest.raises(RuntimeError, match="ranks=256"):
        _executor(scheduler).submit(_job(tmp_path, ranks=256))
    with pytest.raises(RuntimeError, match="gpus=4"):
        _executor(scheduler).submit(_job(tmp_path, gpus=4))
    assert not scheduler.calls


def test_arguments_and_commas_cannot_reach_qsub(tmp_path: Path) -> None:
    job = _job(tmp_path)
    with pytest.raises(RuntimeError, match="one job script"):
        _executor(_Scheduler()).submit(Job(argv=["gate.pbs", "--steps", "50"], cwd=tmp_path))
    job.env["LIST"] = "a,b"
    with pytest.raises(RuntimeError, match="comma"):
        _executor(_Scheduler()).submit(job)


def test_a_nonzero_exit_status_is_the_jobs_return_code(tmp_path: Path) -> None:
    result = _executor(_Scheduler(exit_status=2)).run(_job(tmp_path))
    assert result.returncode == 2 and not result.ok


def test_a_job_past_its_timeout_is_deleted(tmp_path: Path) -> None:
    scheduler = _Scheduler(states=("R",))
    executor = _executor(scheduler)
    handle = executor.submit(_job(tmp_path))
    result = executor.wait(handle, timeout_s=-1)
    assert result.returncode == 124
    assert ["qdel", "4242.server"] in scheduler.calls


def test_a_job_the_scheduler_forgets_is_not_a_pass(tmp_path: Path) -> None:
    scheduler = _Scheduler()
    executor = _executor(scheduler)
    handle = executor.submit(_job(tmp_path))
    scheduler.calls.clear()
    executor.runner = lambda argv, cwd: (153, "", "Unknown Job Id")  # type: ignore[assignment]
    result = executor.wait(handle)
    assert result.returncode == 127 and not result.ok
