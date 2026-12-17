"""A model run, described by the project and handed to whichever executor the run has.

The refactor gates run a whole model, and what that takes -- a job script, its
environment, how many ranks -- is the project's knowledge, so it arrives as
configuration::

    {"argv": ["jobs/run_50_steps.pbs"], "cwd": ".",
     "env": {"REFERENCE_RUN": "{reference}", "RECORD_DIR": "{workspace}"},
     "resources": {"nodes": 4, "ranks": 512}, "timeout_s": 7200}

``cwd`` is relative to the run's root. Values may name ``{root}``,
``{workspace}``, ``{reference}`` and ``{candidate}`` (the candidate's digest);
anything else in braces is an error rather than a literal, so a misspelt
placeholder cannot reach a job as text.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from recast.errors import ConfigError
from recast.plugins.executor import Job

_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def fill(value: str, values: dict[str, str]) -> str:
    def one(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            raise ConfigError(f"unknown placeholder {{{name}}}; known: {', '.join(sorted(values))}")
        return values[name]

    return _PLACEHOLDER.sub(one, value)


def build(spec: Any, root: Path, values: dict[str, str], *, label: str) -> Job:
    if not isinstance(spec, dict) or not spec.get("argv"):
        raise ConfigError(f"{label}: a job needs at least 'argv'")
    argv = [fill(str(a), values) for a in spec["argv"]]
    cwd = Path(fill(str(spec.get("cwd") or "."), values))
    if not cwd.is_absolute():
        cwd = root / cwd
    env = {str(k): fill(str(v), values) for k, v in (spec.get("env") or {}).items()}
    resources = dict(spec.get("resources") or {})
    timeout = spec.get("timeout_s")
    return Job(
        argv=argv,
        cwd=cwd,
        env=env,
        timeout_s=float(timeout) if timeout else None,
        resources=resources,
        label=label,
    )


def describe(spec: Any) -> str:
    """A stable digest of a job description, before any placeholder is filled."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()
