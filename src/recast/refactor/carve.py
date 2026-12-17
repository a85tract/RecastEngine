"""``refactor.carve``: a carve-out manifest, as a Candidate.

The carve-out itself -- the adapters, the ordered patches -- is written by the
project, by its generators and its people; this transform does not write it. It
reads what the manifest names and hands it to the gates as one Candidate: each
patch split into one ``Patch`` per file it edits, in the manifest's order, and
each added file as a file at its target. That is the whole artifact, and its
digest is what every Verdict about the carve-out is a verdict about.

Deterministic: the same manifest over the same bytes gives the same digest. The
one integrity rule is that the bytes on disk are still the bytes the frontend
hashed -- a patch edited between analysis and transform would otherwise be
gated under a hash it does not have.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from recast.errors import ConfigError
from recast.model import Candidate, Facts, Patch, Unit
from recast.plugins.transform import Transform
from recast.refactor.manifest import split_patch


class CarveTransform(Transform):
    name = "refactor.carve"
    deterministic = True

    def applicable(self, unit: Unit, facts: Facts) -> bool:
        return unit.kind == "component" and "carve" in facts.extra

    def apply(self, unit: Unit, facts: Facts, config: dict[str, Any]) -> Candidate:
        data = facts.extra["carve"]
        root = Path(config["root"])
        hashed: dict[str, str] = facts.provenance.get("inputs_sha256", {})
        base = data["upstream"].get("base") or ""

        def read(relative: str) -> bytes:
            content = (root / relative).read_bytes()
            if hashlib.sha256(content).hexdigest() != hashed.get(relative):
                raise ConfigError(
                    f"{relative!r} changed after the frontend read it; rerun from the frontend"
                )
            return content

        def target(relative: str) -> Path:
            return Path(base, relative) if base else Path(relative)

        candidate = Candidate(unit=unit.uid, transform=self.name)
        patches_note = []
        for order, relative in enumerate(data["patches"]):
            text = read(relative).decode()
            sections = split_patch(text)
            if not sections:
                candidate.deferred.append(f"{relative}: no file header; not a unified diff")
                continue
            for index, (path, diff) in enumerate(sections):
                candidate.patches.append(
                    Patch(target=target(path), diff=diff, order=order * 1000 + index)
                )
            patches_note.append(
                {
                    "source": relative,
                    "sha256": hashed[relative],
                    "targets": [str(target(path)) for path, _ in sections],
                }
            )
        files_note = []
        for entry in data["files"]:
            candidate.files[target(entry["target"])] = read(entry["source"])
            files_note.append(
                {
                    "source": entry["source"],
                    "sha256": hashed[entry["source"]],
                    "target": str(target(entry["target"])),
                }
            )
        candidate.notes["carve"] = {
            "manifest": data["path"],
            "upstream": dict(data["upstream"]),
            "patches": patches_note,
            "files": files_note,
            "carved": data.get("carved"),
            "numerics": data.get("numerics") or {"declared": []},
        }
        return candidate


def factory(**_config: Any) -> CarveTransform:
    return CarveTransform()
