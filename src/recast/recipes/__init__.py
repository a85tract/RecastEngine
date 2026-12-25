"""The shipped recipes.

Each one names the real project it was abstracted from. They are stage
declarations only -- the plugins they name arrive from ``recast-fortran``
(in-tree, P2) or a domain extension (P4).

Read these four side by side and the claim that the engine is domain-independent
becomes checkable: they differ only in which plugin fills each slot.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from recast.plugins.recipe import Recipe, Stage
from recast.transform.profiles import PROFILES

GOLDEN_ORACLES = ("f2py-golden", "f2py-golden-flat")
"""The shipped oracles that compile the reference with ``config["fc"]``."""

GOLDEN_DEFAULT_FC = "gfortran"
"""The compiler those oracles build with when ``fc`` is not configured; the
oracle's own default, repeated here because the recipe has to know which
compiler its transform is matching before either plugin is instantiated."""

TOOLCHAIN_KEYS = ("fc", "cc")
"""The top-level keys that name the reference's toolchain: the Fortran
compiler and the C compiler f2py links the extension with."""


def golden_toolchain(config: Mapping[str, Any], plugin: str) -> dict[str, Any]:
    """The top-level ``fc``/``cc`` as one of the golden oracles receives them.

    The compiler is a fact about the run, not about one stage: a tree built
    with a conda gfortran names it once, at the top, and every build in the
    run -- the reference, the flat oracle's library, the extension f2py
    links -- has to use it. Read only by the oracle stages that compile,
    and under the stage's own table, so ``stages.f2py-golden.fc`` still
    wins where an operator wrote both. Left where it was, CISM's reference
    silently compiled with the system gfortran while its config named
    another (survey, blocker 3).
    """
    if plugin not in GOLDEN_ORACLES:
        return {}
    return {key: config[key] for key in TOOLCHAIN_KEYS if config.get(key) is not None}


def golden_fc(config: Mapping[str, Any], oracle: str) -> Any:
    """The Fortran compiler the golden oracle ``oracle`` builds with under
    ``config``: the stage's own ``fc``, else the top-level one, else the
    oracle's default."""
    stages = config.get("stages")
    oracle_config = stages.get(oracle) if isinstance(stages, Mapping) else None
    fc = oracle_config.get("fc") if isinstance(oracle_config, Mapping) else None
    if fc is None:
        fc = config.get("fc")
    return fc if fc is not None else GOLDEN_DEFAULT_FC


class TranslateRecipe(Recipe):
    """Rule-driven language translation, gated on a compiled oracle.

    Abstracted from the source pipeline: Fortran to NumPy, then optionally
    to Numba or CUDA, with the untouched Fortran compiled through f2py as the
    reference and bit-exactness as the acceptance bar.

    The source language is a slot, not a property of the recipe: frontend and
    oracle default to Fortran and f2py because that is the one language this
    repository ships, and ``config["frontend"]`` and ``config["oracle"]``
    move both together. They have to move together -- the oracle compiles the
    same source the frontend read, so a frontend for a second language brings
    its own oracle with it.

    ``target: tree`` is the NumPy translation for a unit that ``use``s its
    siblings. ``translate.numpy`` emits the import of a sibling's translation
    and carries only its own files; the run walks the sibling first and
    names its candidate's directory to the gate (``companion_paths``), so
    the import resolves when the sibling is a unit of the same run.
    ``translate.tree`` bundles the siblings' translations into the candidate
    instead, and needs no extension tables for a tree of plain modules; the
    tables are for constants modules and framework stubs, which such a tree
    does not have.
    """

    name = "translate"
    summary = "Translate a source language to a target language, gated bit-exact."
    engine_id = "recast.fortran-python.numpy"

    def resolved_engine_id(self, config: dict[str, Any]) -> str | None:
        # The legacy recipe also exposes direct Fortran -> Numba/CUDA variants.
        # Those are not the future Python -> Numba/JAX engines and therefore do
        # not borrow the NumPy engine's identity.
        is_builtin = (
            config.get("target", "numpy") == "numpy"
            and config.get("frontend", "fortran") == "fortran"
        )
        return self.engine_id if is_builtin else None

    def stages(self, config: dict[str, Any]) -> list[Stage]:
        target = config.get("target", "numpy")
        oracle = config.get("oracle", "f2py-golden")
        return [
            Stage("executor", config.get("executor", "local")),
            Stage(
                "frontend",
                config.get("frontend", "fortran"),
                config=_storage_convention_of(config, oracle),
            ),
            Stage("transform", f"translate.{target}", config=_lowering_of(config, oracle)),
            Stage("verifier", "static.rwset", gate=True),
            Stage("oracle", oracle),
            Stage("verifier", "differential.bitexact", gate=True),
            Stage("verifier", "symbolic.notary", optional=True),
            Stage("store", "fs-evidence"),
        ]

    def validate(self, config: dict[str, Any]) -> list[str]:
        target = config.get("target", "numpy")
        known = {"numpy", "numba", "cuda", "tree"}
        return [] if target in known else [f"unknown target {target!r}; expected {sorted(known)}"]


def _lowering_of(config: dict[str, Any], oracle: str) -> dict[str, Any]:
    """The transform's compiler profile, when the operator has not chosen one.

    The gate compares the translation with a binary the oracle compiles, and
    the profile says how that compiler lowers what it lowers observably --
    ``x**2`` as ``x*x`` under gfortran, a ``pow`` call under the transform's
    own default. Left to the two plugins' separate defaults the recipe
    compared an ``ifx`` lowering against a gfortran build, and a squared real
    was one to two ULP from bit-exact with nothing in the source to blame.
    So the recipe binds them: the oracle's ``fc`` (the top-level one when the
    stage names none, its default when neither does), when it names a known
    profile. An operator's word wins either way --
    ``compiler_semantics`` binds both stages itself and must not meet a
    second, contradicting declaration here, and an explicit
    ``stages.<transform>.profile`` is merged over this declaration by the
    runner. An oracle that is not one of the golden pair compiles with
    something this recipe cannot see, and the transform keeps its default.
    """
    if config.get("compiler_semantics") is not None or oracle not in GOLDEN_ORACLES:
        return {}
    compiler = golden_fc(config, oracle)
    return {"profile": compiler} if compiler in PROFILES else {}


REPLAY_ORACLE = "dump-replay"
"""The oracle that is *read*: a recording of the source's own run."""


def _storage_convention_of(config: dict[str, Any], oracle: str) -> dict[str, Any]:
    """The frontend's ``intent(out)`` array convention, when the operator has
    not chosen one and the reference is a recording.

    Fortran passes array storage: an explicit-shape ``intent(out)`` dummy is
    the caller's array, and a callee that defines only part of it -- one
    slice ``dq(:, n, :)`` per call, the rows ``1:ngrid`` of a vector of
    ``nvector`` -- leaves the rest holding whatever the caller's storage
    held. The frontend's default convention (``buffer_out_arrays=
    "unsizable"``) has the translation allocate a sizable OUT array afresh
    and return it whole, which is right wherever the callee defines every
    element and is what the engine's corpus was differenced under; where
    the callee does not, the fresh zeros replace the caller's values and
    every consumer downstream reads different bytes (RAMSES's ``uslope``,
    whose per-variable slope calls each returned a zero-filled ``dq``).

    A recording holds what the caller's storage held before the call: the
    probes write every array dummy as ``# INPUT`` before and the written
    ones as ``# OUTPUT`` after. So under the replay oracle the faithful
    convention costs nothing and buys the caller's bytes, and the recipe
    binds them: ``buffer_out_arrays="all"`` for the Fortran frontend, the
    gate handing each candidate the recorded pre-call buffer. An operator's
    ``stages.fortran.buffer_out_arrays`` is merged over this by the runner
    and wins. A compiled oracle keeps the frontend's own default: the f2py
    wrapper sizes and returns an explicit-shape OUT array itself, so there
    is no caller's buffer on that side to agree with.
    """
    if oracle != REPLAY_ORACLE or config.get("frontend", "fortran") != "fortran":
        return {}
    return {"buffer_out_arrays": "all"}


class RefactorRecipe(Recipe):
    """Architectural refactoring of a monolith, gated on a pinned full-model run.

    Abstracted from a control-plane port: generate C-interoperable adapters and an ordered
    series of source patches that carve a Python control plane into a coupled model,
    leaving the numerical routines untouched, then prove the result still
    reproduces the pinned reference bit-for-bit at production rank count.

    Note the gate is a ``batch`` oracle. This recipe cannot complete on the local
    executor, and that is a property of the work, not a limitation to route
    around.

    The four workload slots -- ``refactor.carve``, ``static.no-numerics-moved``,
    ``pinned-run``, ``fullmodel.bitwise`` -- and the ``carve`` frontend read a
    carve-out manifest the project writes; where those plugins are not
    installed, ``recast plan`` shows the slots unfilled. The ``-todo`` suffix
    stays until every installation carries them.
    """

    name = "refactor-todo"
    summary = "Restructure architecture without touching numerics; gate on a full run."

    def stages(self, config: dict[str, Any]) -> list[Stage]:
        return [
            Stage("executor", config.get("executor", "local")),
            Stage("frontend", config.get("frontend", "carve")),
            # One transform, one Candidate: the adapters and the ordered
            # patches are halves of a single carve-out, and a Candidate carries
            # both -- ``files`` for what is generated, ``patches`` for what is
            # edited. Splitting them across two stages would have thrown the
            # first half away, since a Unit has one Candidate.
            Stage("transform", "refactor.carve"),
            Stage("verifier", "static.no-numerics-moved", gate=True),
            Stage("oracle", "pinned-run", config={"ranks": config.get("ranks", 512)}),
            Stage("verifier", "fullmodel.bitwise", gate=True),
            Stage("store", "fs-evidence"),
        ]

    def validate(self, config: dict[str, Any]) -> list[str]:
        problems = []
        if not config.get("reference_commit"):
            problems.append(
                "refactor-todo requires 'reference_commit': the pinned upstream revision"
            )
        # The gate is a batch oracle, so the default executor cannot finish this
        # run. Saying so here costs a second; finding out costs the build.
        if config.get("executor", "local") == "local":
            problems.append(
                "refactor-todo gates on a pinned multi-rank run; set 'executor' to a batch executor"
            )
        return problems


class AuditRecipe(Recipe):
    """The cyber half of CC-Test, in CC-Test's shape. Findings, not Candidates.

    Runs against any git repository -- ported or legacy, in this domain or not. Findings
    route to a FindingStore under embargo; nothing here writes to the public
    evidence store.

    The gates are the scanners themselves. ``hpc-devsecops`` has no
    adjudication step: a check that found something is the verdict, each at
    its own bar -- any secret, a Critical CVE -- and every check runs before
    anything blocks, so the operator gets the whole list. Everything else
    CC-Test does is the domain extension's, and it carries its own recipe for
    it the way it carries ``translate-cam``: the adversarial adjudicator this
    recipe used to gate on (Sec-Track's discovery-loop step), the LLM source
    audit, and the sanitizer build. The engine keeps the ``Adjudicator``
    contract and ships no implementation of it. This recipe declares exactly
    what this repository ships, and nothing it does not -- a public recipe
    naming even an optional slot for the extension's stages would be
    advertising a capability this repository does not have, because the
    maintainer's rule is that the LLM audit stays out of the public
    repository, and a stage name is part of the repository.

    ``config["range"]`` scopes the history scanner to a revision range, which
    is what the pre-push hook in ``tools/`` passes.
    """

    name = "audit"
    summary = "Secret scan and SBOM/CVE/VEX, gating the way hpc-devsecops does."

    def stages(self, config: dict[str, Any]) -> list[Stage]:
        return [
            Stage("executor", config.get("executor", "local")),
            Stage("frontend", config.get("frontend", "fortran")),
            Stage("scanner", "secret", gate=True),
            Stage("scanner", "composition", gate=True),
            Stage("store", "fs-findings"),
        ]


BUILTIN: dict[str, type[Recipe]] = {
    "translate": TranslateRecipe,
    "refactor-todo": RefactorRecipe,
    "audit": AuditRecipe,
}

# Further recipes -- the accelerator port and the two Python-accelerator
# recipes -- are declared in ``recast.recipes.optional`` and merged in when
# that module is installed; an installation without it has these three.
try:
    from recast.recipes.optional import BUILTIN as _OPTIONAL
    from recast.recipes.optional import (  # noqa: F401 -- re-exported for their tests
        FortranToJaxRecipe,
        PortRecipe,
        PythonToJaxRecipe,
        PythonToNumbaRecipe,
    )
except ImportError:
    _OPTIONAL = {}
BUILTIN.update(_OPTIONAL)
