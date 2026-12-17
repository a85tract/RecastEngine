"""``recast.carve.v1``: a control-plane carve-out, described by the project that owns it.

The manifest is the whole of what the refactor plugins know about a model::

    {
      "schema": "recast.carve.v1",
      "component": "pi-cam",
      "upstream": {"path": "external/model", "revision": "<commit>", "base": "components/atm"},
      "patches": ["patches/0001-control.patch", "..."],
      "files": [{"source": "support/hooks.F90", "target": "src/hooks.F90"}],
      "carved": {"path": "build/model-carved", "provenance": "provenance.json",
                 "patches_key": "applied_patches", "files_key": "installed_files",
                 "revision_key": "revisions"},
      "numerics": {"declared": [{"file": "src/hooks.F90", "statement": "...", "reason": "..."}]}
    }

Paths are relative to the run's root (the project checkout); ``base`` and every
``target`` are relative to the upstream tree, and are where the patches apply
and the files land. ``patches`` is in application order -- the order is part of
the carve-out, the way a commit series is. ``carved`` is optional: it names the
tree the project's own build produced, and the JSON record in it that says
which patch and file contents went in, keyed by their ``source`` paths. The
full-model gate holds a run to the candidate through that record; without it
the gate cannot say what it ran and fails closed. ``numerics.declared`` is the
project's list of arithmetic statements its added code is allowed to carry
that are not copies of upstream statements, each with the reason a reviewer
accepted it (see :mod:`recast.refactor.numerics`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from recast.errors import ConfigError

SCHEMA = "recast.carve.v1"
DEFAULT_MANIFEST = "recast/carve.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class CarvedFile:
    """An added source file: where it comes from in the project, where it lands."""

    source: str
    """Relative to the root."""

    target: str
    """Relative to the upstream ``base``."""


@dataclass(frozen=True)
class Provenance:
    """The carved tree's own record of what went into it."""

    tree: str
    """The carved tree, relative to the root."""

    record: str
    """The JSON record, relative to the carved tree."""

    patches_key: str
    files_key: str
    revision_key: str | None = None


@dataclass(frozen=True)
class CarveManifest:
    root: Path
    path: str
    component: str
    upstream: str
    revision: str
    base: str
    patches: tuple[str, ...]
    files: tuple[CarvedFile, ...]
    provenance: Provenance | None
    declared: tuple[dict[str, str], ...]

    def resolve(self, relative: str) -> Path:
        return self.root / relative

    @property
    def upstream_root(self) -> Path:
        return self.root / self.upstream

    @property
    def base_root(self) -> Path:
        return self.upstream_root / self.base if self.base else self.upstream_root

    def target(self, relative_to_base: str) -> Path:
        """A path relative to the upstream tree, as a Candidate names it."""
        return Path(self.base, relative_to_base) if self.base else Path(relative_to_base)

    def to_data(self) -> dict[str, Any]:
        """Portable: relative paths only, so it can ride in Facts and Candidate notes."""
        data: dict[str, Any] = {
            "schema": SCHEMA,
            "path": self.path,
            "component": self.component,
            "upstream": {"path": self.upstream, "revision": self.revision, "base": self.base},
            "patches": list(self.patches),
            "files": [{"source": f.source, "target": f.target} for f in self.files],
            "numerics": {"declared": [dict(d) for d in self.declared]},
        }
        if self.provenance is not None:
            data["carved"] = {
                "path": self.provenance.tree,
                "provenance": self.provenance.record,
                "patches_key": self.provenance.patches_key,
                "files_key": self.provenance.files_key,
                "revision_key": self.provenance.revision_key,
            }
        return data


def _relative(value: Any, where: str, problems: list[str]) -> str:
    if not isinstance(value, str) or not value:
        problems.append(f"{where}: a relative path is required")
        return ""
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        # A manifest that reaches outside the checkout is one that only works
        # on the machine it was written on.
        problems.append(f"{where}: {value!r} must be relative and stay inside the tree")
    return str(path)


def load(root: Path, relative: str = DEFAULT_MANIFEST) -> CarveManifest:
    """Read and check a manifest. Every problem is reported at once, as one ConfigError."""
    root = Path(root).resolve()
    path = root / relative
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"no carve manifest at {relative!r} under the root") from None
    except json.JSONDecodeError as error:
        raise ConfigError(f"carve manifest {relative!r} is not JSON: {error}") from None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ConfigError(f"carve manifest {relative!r}: schema must be {SCHEMA!r}")
    problems: list[str] = []
    component = data.get("component")
    if not isinstance(component, str) or not component.strip():
        problems.append("component: a name is required")
        component = ""
    upstream = data.get("upstream") or {}
    upstream_path = _relative(upstream.get("path"), "upstream.path", problems)
    revision = upstream.get("revision")
    if not isinstance(revision, str) or not revision.strip():
        problems.append("upstream.revision: the pinned revision is required")
        revision = ""
    base = upstream.get("base") or ""
    if base:
        base = _relative(base, "upstream.base", problems)
    patches = tuple(
        _relative(p, f"patches[{i}]", problems) for i, p in enumerate(data.get("patches") or [])
    )
    files = []
    for i, entry in enumerate(data.get("files") or []):
        if not isinstance(entry, dict):
            problems.append(f"files[{i}]: an object with source and target is required")
            continue
        files.append(
            CarvedFile(
                source=_relative(entry.get("source"), f"files[{i}].source", problems),
                target=_relative(entry.get("target"), f"files[{i}].target", problems),
            )
        )
    if not patches and not files:
        problems.append("a carve-out with no patches and no files changes nothing")
    targets = [f.target for f in files]
    if len(set(targets)) != len(targets):
        problems.append("files: two files land on the same target")
    provenance = None
    carved = data.get("carved")
    if carved is not None:
        if not isinstance(carved, dict):
            problems.append("carved: an object is required")
        else:
            missing = [k for k in ("patches_key", "files_key") if not carved.get(k)]
            if missing:
                problems.append(f"carved: {', '.join(missing)} required")
            provenance = Provenance(
                tree=_relative(carved.get("path"), "carved.path", problems),
                record=_relative(carved.get("provenance"), "carved.provenance", problems),
                patches_key=str(carved.get("patches_key") or ""),
                files_key=str(carved.get("files_key") or ""),
                revision_key=carved.get("revision_key") or None,
            )
    declared = []
    for i, entry in enumerate((data.get("numerics") or {}).get("declared") or []):
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(k), str) and entry.get(k) for k in ("file", "statement", "reason")
        ):
            # A declaration without a reason is a waiver nobody can review.
            problems.append(f"numerics.declared[{i}]: file, statement and reason are required")
            continue
        declared.append({k: entry[k] for k in ("file", "statement", "reason")})
    manifest = CarveManifest(
        root=root,
        path=relative,
        component=component,
        upstream=upstream_path,
        revision=revision,
        base=base,
        patches=patches,
        files=tuple(files),
        provenance=provenance,
        declared=tuple(declared),
    )
    if not problems:
        if not manifest.upstream_root.is_dir():
            problems.append(f"upstream.path: no tree at {upstream_path!r}")
        elif base and not manifest.base_root.is_dir():
            problems.append(f"upstream.base: no directory {base!r} in the upstream tree")
        problems += [f"patches: {p!r} is missing" for p in patches if not (root / p).is_file()]
        problems += [
            f"files: {f.source!r} is missing" for f in files if not (root / f.source).is_file()
        ]
    if problems:
        raise ConfigError(f"carve manifest {relative!r}: " + "; ".join(problems))
    return manifest


def split_patch(text: str) -> list[tuple[str, str]]:
    """One unified diff into its per-file sections, each with the path it edits.

    The path is the one after ``+++ b/`` (``--- a/`` for a deletion), with the
    one-component prefix ``git diff`` writes removed. Text before the first
    file header (a mail header, a description) belongs to no file and is kept
    with the first section so the bytes of the patch are all accounted for.
    """
    lines = text.splitlines(keepends=True)
    starts = [
        i
        for i, line in enumerate(lines)
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")
    ]
    if not starts:
        return []
    # A ``diff --git`` / ``index`` preamble belongs to the file after it.
    begins = [0]
    for n in range(1, len(starts)):
        begin, floor = starts[n], starts[n - 1] + 2
        while begin > floor and lines[begin - 1].startswith(_PREAMBLE):
            begin -= 1
        begins.append(begin)
    sections = []
    for n, start in enumerate(starts):
        end = begins[n + 1] if n + 1 < len(starts) else len(lines)
        old = lines[start][4:].split("\t")[0].strip()
        new = lines[start + 1][4:].split("\t")[0].strip()
        path = old if new == "/dev/null" else new
        if path.startswith(("a/", "b/")):
            path = path[2:]
        sections.append((path, "".join(lines[begins[n] : end])))
    return sections


_PREAMBLE = (
    "diff ",
    "index ",
    "new file mode",
    "deleted file mode",
    "old mode",
    "new mode",
    "similarity",
    "rename ",
)
