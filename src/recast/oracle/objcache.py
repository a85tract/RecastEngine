"""The reference object cache: a shared closure file is compiled once per run.

Every f2py reference is built from the unit's own source *and* its ``use``
closure -- the kinds module, the storage modules, the setup routine's
module, an operator's ``extra_sources`` -- and a tree's units share most of
that closure. The plain oracle compiles the closure into each unit's stage,
the flat oracle into each unit's static library, so a file every unit
reaches was compiled once per unit: with the module-state mirror bringing a
76 000-line table file into every RRTMG reference, that was the whole cost
of the run.

An object file is a function of the compiler, the flags, the source's own
bytes and the ``.mod`` files it reads -- which are themselves functions of
the sources that define those modules, transitively. ``object_keys`` folds
exactly that in, per source, so two units whose closures share a file agree
on its key whatever else each compiles, and the cached object is the one
the compiler would have produced. An entry holds the object and the ``.mod``
/ ``.smod`` files the compile wrote; restoring it puts both back where the
next source's ``use`` looks.

Where the cache lives is the run's business: ``config["object_cache"]``
names a directory, an explicitly false value turns the cache off, and
without either the run's own workspace (``config["run_workspace"]``, which
the runner hands every stage beside ``root`` and ``output``) holds it under
``object-cache``. An oracle called with neither compiles as it always did.
Nothing here judges what it caches: a key is content, and a miss compiles.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from recast.fortran.tree import MODULE_DEFINITION

__all__ = ["cache_dir", "module_files", "object_keys", "restore", "store"]

USE = re.compile(r"^\s*use\b\s*(?:,\s*\w+\s*)?(?:::)?\s*(\w+)", re.IGNORECASE | re.MULTILINE)
"""A USE statement as the text scan reads it: the module name alone."""

MODULE_SUFFIXES = (".mod", ".smod")
"""What a Fortran compile leaves beside the object for a later ``use``."""

OBJECT = "object.o"
MODS = "mods"


def cache_dir(config: dict[str, Any], workspace: Path | None = None) -> Path | None:
    """The directory the reference objects are cached in, or ``None``.

    ``config["object_cache"]`` names it; a false value there is the operator
    saying no. Otherwise the run's workspace holds it -- and ``workspace``,
    when a caller passes one, stands in for a config without one.
    """
    if "object_cache" in config:
        asked = config["object_cache"]
        return Path(str(asked)) if asked else None
    run_workspace = config.get("run_workspace") or workspace
    if not run_workspace:
        return None
    return Path(str(run_workspace)) / "object-cache"


def object_keys(sources: list[Path], *, compiler: str, flags: str) -> list[str]:
    """One key per source: the compiler's identity, the flags, the source's
    bytes and the bytes of every source in ``sources`` that defines a module
    it uses, transitively.

    The closure is read off the text, the way the build orders the files:
    a ``use`` of a module no source here defines (an intrinsic one, one from
    an include directory) is outside the key, as it is outside the build.
    A file is keyed by content alone, never by its position in the list, so
    two units' libraries agree on the key of a file they share.
    """
    texts = [path.read_bytes() for path in sources]
    digests = [hashlib.sha256(text).hexdigest() for text in texts]
    decoded = [text.decode(errors="replace") for text in texts]
    defined: dict[str, int] = {}
    for index, text in enumerate(decoded):
        for match in MODULE_DEFINITION.finditer(text):
            defined.setdefault(match.group(1).lower(), index)
    uses = [{name.lower() for name in USE.findall(text)} for text in decoded]
    keys: list[str] = []
    for index in range(len(sources)):
        closure: set[int] = set()
        stack = [defined[name] for name in uses[index] if name in defined]
        while stack:
            other = stack.pop()
            if other == index or other in closure:
                continue
            closure.add(other)
            stack.extend(defined[name] for name in uses[other] if name in defined)
        digest = hashlib.sha256()
        digest.update(compiler.encode())
        digest.update(b"\0")
        digest.update(flags.encode())
        digest.update(b"\0")
        digest.update(digests[index].encode())
        for other in sorted(closure, key=lambda i: digests[i]):
            digest.update(b"\0")
            digest.update(digests[other].encode())
        keys.append(digest.hexdigest()[:32])
    return keys


def module_files(directory: Path) -> set[str]:
    """The ``.mod``/``.smod`` names in ``directory`` right now."""
    if not directory.is_dir():
        return set()
    return {entry.name for entry in directory.iterdir() if entry.name.endswith(MODULE_SUFFIXES)}


def restore(cache: Path, key: str, obj: Path, mod_dir: Path) -> bool:
    """Put the cached object at ``obj`` and its module files under
    ``mod_dir``; ``False`` when there is no entry for ``key``."""
    entry = cache / key
    if not (entry / OBJECT).is_file():
        return False
    shutil.copyfile(entry / OBJECT, obj)
    mods = entry / MODS
    if mods.is_dir():
        mod_dir.mkdir(parents=True, exist_ok=True)
        for item in mods.iterdir():
            shutil.copyfile(item, mod_dir / item.name)
    return True


def store(cache: Path, key: str, obj: Path, mod_dir: Path, produced: set[str]) -> None:
    """File the object at ``obj`` and the named module files under ``key``.

    Written whole into a scratch directory and renamed into place, so a
    reader never sees half an entry; an entry already there is left alone
    (the same key is the same content).
    """
    entry = cache / key
    if entry.exists():
        return
    cache.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"{key}.", dir=cache))
    try:
        shutil.copyfile(obj, scratch / OBJECT)
        (scratch / MODS).mkdir()
        for name in sorted(produced):
            source = mod_dir / name
            if source.is_file():
                shutil.copyfile(source, scratch / MODS / name)
        os.rename(scratch, entry)
    except OSError:
        shutil.rmtree(scratch, ignore_errors=True)
        if not (entry / OBJECT).is_file():
            raise
