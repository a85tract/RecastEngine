"""``carve``: a carve-out manifest, read as one Unit.

A control-plane carve-out is one change to one component -- the patches only
make sense together, in order -- so the manifest yields exactly one Unit,
``component:<name>``. Its Facts carry the manifest itself and the content hash
of every input it names; the transform reads both, and nothing else, so two
runs over the same bytes produce the same Candidate.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from recast.model import Facts, Unit
from recast.plugins.frontend import Frontend
from recast.refactor import manifest as carve_manifest


class CarveFrontend(Frontend):
    name = "carve"
    languages = ()

    def __init__(self, manifest: str = carve_manifest.DEFAULT_MANIFEST) -> None:
        self.manifest = manifest

    def discover(self, root: Path) -> Iterable[Unit]:
        loaded = carve_manifest.load(root, self.manifest)
        sources = (
            Path(loaded.path),
            *(Path(p) for p in loaded.patches),
            *(Path(f.source) for f in loaded.files),
        )
        yield Unit(
            uid=f"component:{loaded.component}",
            kind="component",
            sources=sources,
            attrs={"manifest": loaded.path},
        )

    def analyze(self, unit: Unit, root: Path) -> Facts:
        loaded = carve_manifest.load(root, unit.attrs.get("manifest", self.manifest))
        inputs = {
            relative: carve_manifest.sha256_file(loaded.resolve(relative))
            for relative in (*loaded.patches, *(f.source for f in loaded.files))
        }
        return Facts(
            unit=unit.uid,
            provenance={
                "manifest": loaded.path,
                "manifest_sha256": carve_manifest.sha256_file(loaded.resolve(loaded.path)),
                "upstream_revision": loaded.revision,
                "inputs_sha256": inputs,
            },
            extra={"carve": loaded.to_data()},
        )


def factory(**config: Any) -> CarveFrontend:
    return CarveFrontend(manifest=config.get("manifest") or carve_manifest.DEFAULT_MANIFEST)
