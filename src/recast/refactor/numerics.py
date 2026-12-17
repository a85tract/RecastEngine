"""``static.no-numerics-moved``: a carve-out alters no arithmetic and invents none.

A control-plane carve-out may add calls, branches, declarations, copies and
conversions around the model's arithmetic; it may not change it. This gate
reads the Candidate's Fortran -- the patches' removed and added lines, and the
added files -- and sorts every line that does arithmetic:

``altered``      a patch removes an arithmetic line of the upstream file and does
                 not put it back unchanged. Always a failure: the upstream
                 arithmetic moved. (A line an earlier patch added and a later
                 one rewrites is counted as ``rewritten``; it was never the
                 model's.)
``verbatim``     an added line that is, after whitespace and case, a line of the
                 upstream tree. Code copied out of the model to run it in
                 pieces; it computes what the model computed.
``conversion``   an added line that only converts a value's kind
                 (``s = real(n, c_double)``): the boundary's job.
``declared``     an added line the manifest lists, with the reason a reviewer
                 accepted it.
``undeclared``   an added line with floating-point arithmetic -- a real literal,
                 a floating intrinsic, a power -- that is none of the above.
                 A failure: arithmetic the upstream model does not contain.
``plain``        an added line with arithmetic and no floating-point marker.
                 Counted, not failed: without types, ``k = k + 1`` and a real
                 sum of two real variables read the same, and failing every
                 index computation would make the gate unusable.

It works line by line, on what it can see without a compiler: it knows no
types and joins no continuation lines. A ``StaticVerifier`` can award no more
than ``SAMPLED``, and this one earns that ceiling honestly -- it makes every
moved and every invented arithmetic statement visible and named, and the
full-model gate is what proves the numbers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from recast.model import Candidate, Confidence, Unit, Verdict
from recast.plugins.executor import Executor
from recast.plugins.verifier import StaticVerifier

FORTRAN_SUFFIXES = frozenset({".f", ".f90", ".f95", ".f03", ".f08", ".for", ".ftn"})

_FLOAT_INTRINSIC = re.compile(
    r"\b(exp|log|log10|sqrt|sin|cos|tan|tanh|sinh|cosh|asin|acos|atan|atan2|erf|erfc|"
    r"gamma|real|dble|aint|anint|epsilon|huge|tiny)\s*\(",
    re.IGNORECASE,
)
_REAL_LITERAL = re.compile(
    r"(?<![\w.])(\d+\.\d*|\.\d+)([ed][+-]?\d+)?(_\w+)?|\b\d+[ed][+-]?\d+", re.IGNORECASE
)
_OPERATOR = re.compile(r"[\w\)\]]\s*(\*\*|\*|(?<!\()/(?![=)])|\+|-)\s*[\w\(\.]")
_ARRAY_CONSTRUCTOR = re.compile(r"\(/.*?/\)")
_CONVERSION = re.compile(
    r"^[\w%(),:\s]+=\s*(real|dble|int)\s*\(\s*[\w%().,\s:]*?\s*(,\s*\w+\s*)?\)$", re.IGNORECASE
)
_DECLARATION = re.compile(
    r"^(integer|real|double|logical|character|complex|type\s*\(|class\s*\(|use\b|implicit\b|"
    r"procedure\b|interface\b|module\b|end\b|contains\b|private\b|public\b)",
    re.IGNORECASE,
)


def code(line: str) -> str:
    """The statement part of a Fortran line: comment removed, strings kept."""
    out, quote = [], None
    for ch in line:
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "!":
            break
        out.append(ch)
    return "".join(out).strip()


def normalize(line: str) -> str:
    return re.sub(r"\s+", "", code(line)).lower()


def _strings_blanked(text: str) -> str:
    return re.sub(r"'[^']*'|\"[^\"]*\"", "''", text)


def arithmetic(line: str) -> str | None:
    """``"float"``, ``"plain"``, or None when the line does no arithmetic."""
    statement = code(line)
    if not statement or statement.startswith("#"):
        return None
    if _DECLARATION.match(statement) and "parameter" not in statement.lower():
        return None
    text = _ARRAY_CONSTRUCTOR.sub("", _strings_blanked(statement))
    has_intrinsic = bool(_FLOAT_INTRINSIC.search(text))
    if not _OPERATOR.search(text) and not has_intrinsic:
        return None
    if _REAL_LITERAL.search(text) or has_intrinsic or "**" in text:
        return "float"
    return "plain"


def conversion(line: str) -> bool:
    """Every statement on the line only converts a value's kind."""
    parts = [p.strip() for p in code(line).split(";") if p.strip()]
    for part in parts:
        if not _CONVERSION.match(part):
            return False
        value = part.split("=", 1)[1]
        if re.search(r"[*/+]|(?<![\w(,])-", value):
            return False
    return bool(parts)


def is_fortran(path: Path) -> bool:
    return path.suffix.lower() in FORTRAN_SUFFIXES


def upstream_statements(tree: Path) -> set[str]:
    """Every normalized line of every Fortran file under ``tree``."""
    statements: set[str] = set()
    for path in sorted(tree.rglob("*")):
        if path.is_file() and is_fortran(path):
            for line in path.read_text(errors="replace").splitlines():
                normal = normalize(line)
                if normal:
                    statements.add(normal)
    return statements


def _patch_lines(diff: str) -> tuple[list[str], list[str]]:
    removed, added = [], []
    for line in diff.splitlines():
        if line.startswith(("--- ", "+++ ")):
            continue
        if line.startswith("-"):
            removed.append(line[1:])
        elif line.startswith("+"):
            added.append(line[1:])
    return removed, added


class NoNumericsMoved(StaticVerifier):
    name = "static.no-numerics-moved"
    provides = Confidence.SAMPLED

    def __init__(self) -> None:
        self._index: dict[Path, set[str]] = {}

    def applicable(self, unit: Unit, facts: Any) -> bool:
        return unit.kind == "component"

    @staticmethod
    def _file_statements(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        return {
            n
            for n in (normalize(line) for line in path.read_text(errors="replace").splitlines())
            if n
        }

    def _statements(self, tree: Path) -> set[str]:
        if tree not in self._index:
            self._index[tree] = upstream_statements(tree)
        return self._index[tree]

    def check(
        self,
        unit: Unit,
        candidate: Candidate,
        workspace: Path,
        executor: Executor,
        config: dict[str, Any],
    ) -> Verdict:
        carve = candidate.notes.get("carve")
        if not carve:
            return self._failed(unit, candidate, "the candidate carries no carve notes")
        upstream = carve["upstream"]
        tree = Path(config["root"]) / upstream["path"]
        scan = tree / upstream["base"] if upstream.get("base") else tree
        if not scan.is_dir():
            return self._failed(unit, candidate, f"no upstream tree to compare against at {scan}")
        known = self._statements(scan)
        base = upstream.get("base") or ""
        declared: dict[tuple[str, str], str] = {
            (str(Path(base, d["file"]) if base else Path(d["file"])), normalize(d["statement"])): d[
                "reason"
            ]
            for d in carve.get("numerics", {}).get("declared", [])
        }
        used: set[tuple[str, str]] = set()
        kinds = (
            "altered",
            "rewritten",
            "verbatim",
            "conversion",
            "declared",
            "undeclared",
            "plain",
        )
        counts = dict.fromkeys(kinds, 0)
        offenders: dict[str, list[str]] = {"altered": [], "undeclared": []}

        def judge(path: str, line: str) -> None:
            kind = arithmetic(line)
            if kind is None:
                return
            normal = normalize(line)
            if normal in known:
                counts["verbatim"] += 1
            elif conversion(line):
                counts["conversion"] += 1
            elif (path, normal) in declared:
                counts["declared"] += 1
                used.add((path, normal))
            elif kind == "float":
                counts["undeclared"] += 1
                offenders["undeclared"].append(f"{path}: {code(line)}")
            else:
                counts["plain"] += 1

        patched = 0
        for patch in candidate.patches:
            if not is_fortran(patch.target):
                continue
            patched += 1
            removed, added = _patch_lines(patch.diff)
            kept = {normalize(line) for line in added}
            # Only the upstream file's own lines can be altered: a patch later
            # in the series may rewrite a line an earlier one added, and that
            # line was never the model's arithmetic.
            own = self._file_statements(tree / patch.target)
            for line in removed:
                if arithmetic(line) is None or normalize(line) in kept:
                    continue
                if normalize(line) in own:
                    counts["altered"] += 1
                    offenders["altered"].append(f"{patch.target}: {code(line)}")
                else:
                    counts["rewritten"] += 1
            gone = {normalize(line) for line in removed}
            for line in added:
                if normalize(line) not in gone:
                    judge(str(patch.target), line)
        added_files = 0
        for path, content in sorted(candidate.files.items()):
            if not is_fortran(path):
                continue
            added_files += 1
            for line in content.decode(errors="replace").splitlines():
                judge(str(path), line)
        unused = sorted(f"{p}: {s}" for (p, s) in set(declared) - used)
        metrics: dict[str, Any] = {
            **counts,
            "patches_checked": patched,
            "files_checked": added_files,
            "upstream_statements": len(known),
            "declarations": len(declared),
            "declarations_unused": unused,
            "altered_examples": offenders["altered"][:20],
            "undeclared_examples": offenders["undeclared"][:20],
        }
        problems = []
        if counts["altered"]:
            problems.append(f"{counts['altered']} upstream arithmetic line(s) altered or removed")
        if counts["undeclared"]:
            problems.append(f"{counts['undeclared']} undeclared floating-point line(s) added")
        return Verdict(
            unit=unit.uid,
            candidate=candidate.digest(),
            verifier=self.name,
            confidence=Confidence.FAILED if problems else Confidence.SAMPLED,
            metrics=metrics,
            detail="; ".join(problems)
            or (
                f"no upstream arithmetic altered; {counts['verbatim']} copied, "
                f"{counts['conversion']} conversions, {counts['declared']} declared, "
                f"{counts['plain']} without a floating-point marker"
            ),
        )

    def _failed(self, unit: Unit, candidate: Candidate, detail: str) -> Verdict:
        return Verdict(
            unit=unit.uid,
            candidate=candidate.digest(),
            verifier=self.name,
            confidence=Confidence.FAILED,
            detail=detail,
        )


def factory(**_config: Any) -> NoNumericsMoved:
    return NoNumericsMoved()
