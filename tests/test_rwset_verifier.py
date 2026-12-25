"""Tests for ``static.rwset``, the translate recipe's first gate.

The verifier knows no Fortran: the source's read and write sets arrive already
reduced to names, and everything else it needs -- which output lines a block
became, what was renamed -- the Transform has to say. These tests exercise it
the way a Transform would, with a hand-built Candidate, so nothing here depends
on a Transform existing yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from recast.executors.local import LocalExecutor
from recast.model import Candidate, Confidence, Unit
from recast.plugins.verifier import StaticVerifier
from recast.verify.rwset import Protocol, ReadWriteSetVerifier, factory, span_rwset

EMITTED = '''\
def fill(out, n, flag, want_gam=False):
    """A stand-in for what a Transform emits."""
    acc = 0.0
    for i in range(1, n + 1):
        acc = acc + POOL[i]
        if flag:
            out[i] = acc
    gam = 0.0
    if want_gam:
        gam = acc * CPAIR
    return out, gam
'''

# Line numbers in EMITTED, 1-based, as a Transform would record them.
SPANS = {"B001": [3, 3], "B002": [4, 7], "B003": [9, 11]}


def _candidate(blocks: list[dict[str, Any]], **protocol: Any) -> Candidate:
    return Candidate(
        unit="fortran:demo/fill",
        transform="translate.numpy",
        files={Path("demo_numpy.py"): EMITTED.encode()},
        notes={
            "rwset": {
                "file": "demo_numpy.py",
                "blocks": blocks,
                "names": {"POOL": "pool", "CPAIR": "cpair"},
                "procedures": ["fill"],
                # A NumPy backend emits `range`; declaring it is how a backend
                # says "this name is mine", rather than the verifier guessing.
                "scaffolding": ["range"],
                **protocol,
            }
        },
    )


def _block(bid: str, reads: list[str], writes: list[str]) -> dict[str, Any]:
    return {
        "subprogram": "fill",
        "block": bid,
        "reads": reads,
        "writes": writes,
        "lines": SPANS[bid],
    }


AGREEING = [
    _block("B001", [], ["acc"]),
    _block("B002", ["acc", "flag", "i", "n", "pool"], ["acc", "i", "out"]),
    _block("B003", ["acc", "cpair", "gam"], ["gam"]),
]


@pytest.fixture
def verify(tmp_path):
    verifier = factory()

    def run(candidate: Candidate, **config: Any):
        return verifier.check(
            Unit(uid=candidate.unit, kind="subprogram"),
            candidate,
            tmp_path,
            LocalExecutor(),
            config,
        )

    return run


def test_it_is_a_static_verifier(verify) -> None:
    assert isinstance(factory(), StaticVerifier)
    assert factory().name == "static.rwset"
    assert factory().provides is Confidence.SAMPLED


def test_matching_sets_pass(verify) -> None:
    verdict = verify(_candidate(AGREEING))
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail
    assert verdict.metrics["blocks_checked"] == 3
    assert verdict.metrics["blocks_matched"] == 3


def test_an_extra_read_on_the_target_side_fails(verify) -> None:
    """As much a failure as a missing one: the translation depends on something
    the source does not, which is how a supposedly pure kernel picks up a
    dependency on state nobody intended it to see."""
    blocks = [
        _block("B001", [], ["acc"]),
        _block("B002", ["acc", "flag", "i", "n"], ["acc", "i", "out"]),
    ]
    verdict = verify(_candidate(blocks))
    assert verdict.confidence is Confidence.FAILED
    failure = verdict.metrics["failures"][0]
    assert failure["block"] == "fill/B002"
    assert failure["reads_target_only"] == ["pool"]


def test_a_missing_write_fails_and_names_the_block(verify) -> None:
    blocks = [_block("B001", [], ["acc", "ghost"])]
    verdict = verify(_candidate(blocks))
    assert verdict.confidence is Confidence.FAILED
    assert "fill/B001" in verdict.detail
    assert verdict.metrics["failures"][0]["writes_source_only"] == ["ghost"]


def test_metrics_carry_the_numbers_not_just_the_conclusion(verify) -> None:
    verdict = verify(_candidate(AGREEING))
    assert set(verdict.metrics) >= {"blocks_checked", "blocks_matched", "blocks_deferred"}


# --- what it will not wave through -------------------------------------------


def test_a_candidate_with_no_protocol_fails_closed(verify) -> None:
    """A Transform that records nothing is not one that passed; it is one this
    gate could not read."""
    bare = Candidate(
        unit="fortran:demo/fill", transform="mystery", files={Path("x.py"): b"a = 1\n"}
    )
    verdict = verify(bare)
    assert verdict.confidence is Confidence.FAILED
    assert "mystery" in verdict.detail


def test_emitted_code_that_does_not_parse_fails(verify) -> None:
    candidate = _candidate(AGREEING)
    candidate.files[Path("demo_numpy.py")] = b"def broken(:\n"
    assert verify(candidate).confidence is Confidence.FAILED


def test_a_deferred_block_is_not_compared(verify) -> None:
    """Nothing was translated mechanically, so there is nothing to compare --
    the block is already on the agent queue."""
    candidate = _candidate([_block("B001", ["nonsense"], [])])
    candidate.deferred = ["fill/B001"]
    verdict = verify(candidate)
    assert verdict.confidence is Confidence.SAMPLED
    assert verdict.metrics["blocks_checked"] == 0


def test_a_waived_block_is_named_in_the_verdict(verify) -> None:
    """A gate that passed because something was skipped has to say what."""
    verdict = verify(
        _candidate([_block("B001", ["nonsense"], [])]),
        waivers={"fill/B001": "external I/O, no comparable dataflow"},
    )
    assert verdict.confidence is Confidence.SAMPLED
    assert "external I/O" in verdict.detail
    assert verdict.metrics["blocks_waived"] == 1


def test_a_waiver_keyed_by_source_lines_outlives_a_renumbering(verify) -> None:
    """Block ids are the transform's chunking: a rule that starts splitting
    or merging blocks differently renumbers everything after it, and a
    survey's waivers keyed under one engine missed every block under the
    next (NJOY's ``covcal/B065`` became ``covcal/B066``). The source lines
    the block came from do not move, so ``fill/L12-L14`` names the block
    whatever its number is -- and the verdict names it both ways."""
    block = {**_block("B001", ["nonsense"], []), "source": [12, 14]}
    verdict = verify(
        _candidate([block]),
        waivers={"fill/L12-L14": "external I/O, no comparable dataflow"},
    )
    assert verdict.confidence is Confidence.SAMPLED
    assert "fill/B001 (fill/L12-L14): external I/O" in verdict.detail
    assert verdict.metrics["blocks_waived"] == 1
    # The block's own id still works, and is named with its stable key.
    verdict = verify(_candidate([block]), waivers={"fill/B001": "by id"})
    assert verdict.confidence is Confidence.SAMPLED
    assert "fill/B001 (fill/L12-L14): by id" in verdict.detail


def test_a_disagreeing_block_is_named_with_the_key_a_waiver_can_use(verify) -> None:
    """What the operator reads off the failure is what they write into a
    waiver: the stable key beside the id, and on the failure record."""
    block = {**_block("B001", ["nonsense"], []), "source": [12, 14]}
    verdict = verify(_candidate([block]))
    assert verdict.confidence is Confidence.FAILED
    assert "fill/B001 (fill/L12-L14)" in verdict.detail
    assert verdict.metrics["failures"][0]["source"] == "fill/L12-L14"
    # A protocol that recorded no source span matches by id alone, and says
    # nothing it does not know.
    verdict = verify(_candidate([_block("B001", ["nonsense"], [])]))
    assert verdict.confidence is Confidence.FAILED
    assert "fill/B001" in verdict.detail and "(fill/L" not in verdict.detail
    assert "source" not in verdict.metrics["failures"][0]


# --- name resolution ---------------------------------------------------------


def test_an_optional_output_sentinel_is_a_read_of_its_variable(verify) -> None:
    """``want_gam`` on the target side is ``present(gam)`` on the source side.

    The pipeline this came from skipped any ``if`` whose test mentioned its
    goto-region label, matched as the substring ``_g`` -- which also matches
    ``want_gam``. Every optional-output block for a variable whose name made
    that substring appear was dropped from verification silently.
    """
    reads, writes = span_rwset(
        __import__("ast").parse(EMITTED),
        *SPANS["B003"],
        Protocol(names={"CPAIR": "cpair"}, procedures=frozenset({"fill"})),
    )
    assert "gam" in reads and "gam" in writes


def test_a_builtin_name_is_still_a_variable(verify) -> None:
    """``sum``, ``min`` and ``len`` are ordinary Fortran variable names. Only
    what a backend declares as scaffolding is skipped."""
    import ast as pyast

    code = "def f():\n    sum = 1.0\n    out = sum\n"
    protocol = Protocol()
    reads, writes = span_rwset(pyast.parse(code), 2, 3, protocol)
    assert reads == {"sum"} and writes == {"sum", "out"}

    declared = Protocol(scaffolding=frozenset({"sum"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 3, declared)
    assert reads == set() and writes == {"out"}


def test_a_store_to_a_procedure_name_is_the_result_convention(verify) -> None:
    """``function f(...)`` returns by assigning to ``f``. Skipping that as a
    call would lose the write the whole routine exists to make."""
    import ast as pyast

    code = "def outer():\n    f = 1.0\n    x = f(2)\n"
    protocol = Protocol(procedures=frozenset({"f"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 3, protocol)
    assert writes == {"f", "x"}
    assert "f" not in reads, "the call on line 3 is not a read of f"


def test_a_hoisted_literal_is_not_a_read(verify) -> None:
    import ast as pyast

    code = "def f():\n    x = F_273P15 + I_5\n"
    reads, _ = span_rwset(pyast.parse(code), 2, 2, Protocol())
    assert reads == set()


def test_a_component_name_is_not_a_read(verify) -> None:
    """``b.q[n]`` is a write of ``b``; the source side says the same."""
    import ast as pyast

    code = "def f():\n    b.q[n] = 0.0\n"
    reads, writes = span_rwset(pyast.parse(code), 2, 2, Protocol())
    assert writes == {"b"} and reads == {"n"}


def test_a_keyword_renamed_variable_maps_back_without_being_told(verify) -> None:
    """``lambda`` is a Python keyword, so ``lambda_`` reads back as ``lambda``
    whatever the backend is. No declaration needed for a fact about the
    language itself."""
    import ast as pyast

    reads, _ = span_rwset(pyast.parse("def f():\n    x = lambda_\n"), 2, 2, Protocol())
    assert reads == {"lambda"}


def test_a_module_alias_collision_has_to_be_declared(verify) -> None:
    """``np`` is only reserved because *this* backend imports NumPy under that
    name. A verifier that assumed it would misread a Fortran variable called
    ``np_`` under any backend that does not."""
    import ast as pyast

    from recast.transform.numpy.vocabulary import RESERVED

    code = "def f():\n    x = np_\n"
    undeclared, _ = span_rwset(pyast.parse(code), 2, 2, Protocol())
    assert undeclared == {"np_"}, "not renamed by anything this verifier knows"

    declared, _ = span_rwset(pyast.parse(code), 2, 2, Protocol(reserved=RESERVED))
    assert declared == {"np"}


def test_the_verifier_reports_against_the_candidate_it_judged(verify) -> None:
    candidate = _candidate(AGREEING)
    verdict = verify(candidate)
    assert verdict.candidate == candidate.digest()
    assert verdict.unit == candidate.unit
    assert verdict.verifier == "static.rwset"


def test_the_verifier_registers_under_its_recipe_name() -> None:
    from recast.registry import REGISTRY

    assert isinstance(REGISTRY.get("verifier", "static.rwset")(), ReadWriteSetVerifier)


# --- the result-variable convention and the alias rule -----------------------


def test_a_load_of_the_blocks_own_name_is_its_result_variable() -> None:
    """Inside ``no_limiter``, the name ``no_limiter`` is the result variable
    -- ``no_limiter = transfer(limiter_off, no_limiter)`` reads real data. A
    load of any *other* procedure name stays a call."""
    import ast as pyast

    code = "def no_limiter():\n    no_limiter = transfer(limiter_off, no_limiter)\n"
    protocol = Protocol(procedures=frozenset({"no_limiter", "transfer"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 2, protocol, own="no_limiter")
    assert "no_limiter" in reads and "no_limiter" in writes
    assert "transfer" not in reads


def test_recursion_is_a_call_not_a_read_of_the_result() -> None:
    import ast as pyast

    code = "def fact(n):\n    fact = n * fact(n - 1)\n"
    protocol = Protocol(procedures=frozenset({"fact"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 2, protocol, own="fact")
    assert "fact" not in reads  # callee position: control flow
    assert "fact" in writes  # the result assignment


def test_a_procedure_passed_as_an_argument_stays_skipped() -> None:
    """``_f_ecall(e_scale, a, s)`` passes the procedure itself; only the
    block's own name is ever data."""
    import ast as pyast

    code = "def caller(a, s):\n    a = _f_ecall(e_scale, a, s)\n"
    protocol = Protocol(procedures=frozenset({"e_scale"}), scaffolding=frozenset({"_f_ecall"}))
    reads, _ = span_rwset(pyast.parse(code), 2, 2, protocol, own="caller")
    assert "e_scale" not in reads


def test_alias_attributes_are_the_siblings_globals() -> None:
    """``_wv.omeps = 1.0 - _wv.epsilo`` is a write of ``omeps`` and a read of
    ``epsilo`` -- the source spells both as bare use-imported names, and an
    alias treated as scaffolding would blind the gate to cross-module state."""
    import ast as pyast

    code = "def init():\n    _wv.omeps = 1.0 - _wv.epsilo\n"
    protocol = Protocol(aliases=frozenset({"_wv"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 2, protocol)
    assert reads == {"epsilo"}
    assert writes == {"omeps"}


def test_an_alias_attribute_naming_a_procedure_is_a_call() -> None:
    import ast as pyast

    code = "def use_it(t, es):\n    es = _wv.wv_sat_svp_water(t)\n"
    protocol = Protocol(aliases=frozenset({"_wv"}), procedures=frozenset({"wv_sat_svp_water"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 2, protocol)
    assert reads == {"t"}
    assert writes == {"es"}


def test_a_raise_nested_in_a_branch_is_scaffolding(verify) -> None:
    """A statement stub for an abort is ``raise RuntimeError(...)``. Standing
    alone in a block it was already skipped; nested in a contained ``if`` it
    reached the generic visit and ``RuntimeError`` became a read the source
    never made, failing every block with a guarded ``endrun`` in it."""
    emitted = EMITTED.replace(
        "        if flag:\n            out[i] = acc\n",
        "        if flag:\n            raise RuntimeError('endrun')\n",
    )
    candidate = _candidate(
        [
            _block("B001", [], ["acc"]),
            _block("B002", ["acc", "flag", "i", "n", "pool"], ["acc", "i"]),
            _block("B003", ["acc", "cpair", "gam"], ["gam"]),
        ]
    )
    candidate.files = {Path("demo_numpy.py"): emitted.encode()}
    verdict = verify(candidate)
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail


def test_the_value_a_raise_carries_is_a_read(verify) -> None:
    """``call exit(iexit)`` is ``raise SystemExit(iexit)``: the exception
    class is scaffolding, but the status it carries is the source's own
    read of ``iexit`` (WW3's extcde failed the gate over it). The read is
    counted whether the raise is a block on its own or nested in a
    contained branch, and a source that does not read it disagrees."""
    nested = EMITTED.replace(
        "        if flag:\n            out[i] = acc\n",
        "        if flag:\n            raise SystemExit(out)  # call exit\n",
    )
    alone = EMITTED.replace(
        "    gam = 0.0\n    if want_gam:\n        gam = acc * CPAIR\n",
        "    raise SystemExit(gam)  # call exit\n    if want_gam:\n        gam = acc * CPAIR\n",
    )
    exit_block = {"subprogram": "fill", "block": "B003", "reads": ["gam"], "writes": []}
    for emitted, block in (
        (nested, _block("B002", ["acc", "flag", "i", "n", "out", "pool"], ["acc", "i"])),
        (alone, {**exit_block, "lines": [8, 8]}),
    ):
        candidate = _candidate([_block("B001", [], ["acc"]), block])
        candidate.files = {Path("demo_numpy.py"): emitted.encode()}
        verdict = verify(candidate)
        assert verdict.confidence is Confidence.SAMPLED, verdict.detail
        without = {**block, "reads": [r for r in block["reads"] if r not in ("out", "gam")]}
        candidate = _candidate([_block("B001", [], ["acc"]), without])
        candidate.files = {Path("demo_numpy.py"): emitted.encode()}
        verdict = verify(candidate)
        assert verdict.confidence is Confidence.FAILED
        failure = verdict.metrics["failures"][0]
        assert failure["reads_target_only"] in (["out"], ["gam"]), failure


def test_a_copy_out_writes_its_target(verify) -> None:
    """``_f_copy_out(u, tridiag(...))`` is how the runtime fills a caller's
    out-argument buffer; the target is written, not read (CLM-ml's
    LongwaveRadiation reported ``utri`` unwritten)."""
    emitted = EMITTED.replace(
        "        if flag:\n            out[i] = acc\n",
        "        if flag:\n            _f_copy_out(out, POOL)\n",
    )
    candidate = _candidate(
        [
            _block("B001", [], ["acc"]),
            _block("B002", ["acc", "flag", "i", "n", "pool"], ["acc", "i", "out"]),
            _block("B003", ["acc", "cpair", "gam"], ["gam"]),
        ],
        scaffolding=["range", "_f_copy_out"],
    )
    candidate.files = {Path("demo_numpy.py"): emitted.encode()}
    verdict = verify(candidate)
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail


def test_a_block_that_is_only_an_abort_stub_is_waived(verify) -> None:
    """``if (.not. readv) call endrun(msg=trim(errCode)//errMsg(...))`` reads
    three names on the source side and is ``raise RuntimeError('endrun')``
    on the target, marked ``(infra stub)`` like a ``pass`` for ``ncd_io``.
    Only ``pass`` counted as a stub line, so every guarded abort in ELM's
    readParams failed the gate instead of being waived by name."""
    from recast.verify.rwset import stubbed_blocks

    emitted = EMITTED.replace(
        "        if flag:\n            out[i] = acc\n",
        "        if flag:\n            raise RuntimeError('endrun')  # endrun (infra stub)\n",
    )
    candidate = _candidate(
        [
            _block("B001", [], ["acc"]),
            _block("B002", ["acc", "flag", "i", "n", "pool"], ["acc", "i"]),
            {
                "subprogram": "fill",
                "block": "B004",
                "reads": ["errcode", "errmsg", "tstring"],
                "writes": [],
                "lines": [7, 7],
            },
            _block("B003", ["acc", "cpair", "gam"], ["gam"]),
        ]
    )
    candidate.files = {Path("demo_numpy.py"): emitted.encode()}
    assert stubbed_blocks(candidate) == {"fill/B004": "framework stub: endrun"}
    verdict = verify(candidate, waive_stub_blocks=True)
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail
    assert "fill/B004: framework stub: endrun" in verdict.detail


def test_a_read_a_stub_dropped_is_excused_only_where_the_target_lacks_it(verify) -> None:
    """``call endrun(msg=trim(errCode)//errMsg(...))`` inside a block that
    also does physics: the source reads ``errcode`` and ``errmsg``, the
    ``raise`` the stub emits reads neither. The transform names them as
    dropped, and the gate excuses exactly those the target does not read."""
    blocks = [
        _block("B001", [], ["acc"]),
        {
            **_block(
                "B002", ["acc", "errcode", "errmsg", "flag", "i", "n", "pool"], ["acc", "i", "out"]
            ),
            "dropped_reads": ["errcode", "errmsg", "flag"],
        },
        _block("B003", ["acc", "cpair", "gam"], ["gam"]),
    ]
    verdict = verify(_candidate(blocks))
    assert verdict.confidence is Confidence.SAMPLED, verdict.detail
    assert verdict.metrics["reads_excused_by_stubs"] == 2  # flag is read by the target
    blocks[1] = _block(
        "B002", ["acc", "errcode", "errmsg", "flag", "i", "n", "pool"], ["acc", "i", "out"]
    )
    assert verify(_candidate(blocks)).confidence is Confidence.FAILED


def test_the_where_constructs_masks_are_scaffolding() -> None:
    """``_wm``, ``_wn`` and ``_we<depth>_<n>`` are the emitter's masks for a
    where / masked elsewhere / elsewhere; a real name never looks like one."""
    from recast.verify.rwset import DISCARD

    for name in ("_wm", "_wm2", "_wn", "_wn2", "_we0_1", "_we1_3", "_", "_g"):
        assert DISCARD.fullmatch(name), name
    for name in ("_wet", "_we", "_wn_x", "wn", "_f_copy_out", "x_we0_1"):
        assert not DISCARD.fullmatch(name), name


def test_a_masked_elsewhere_s_temporaries_are_scaffolding() -> None:
    """A WHERE with a masked ELSEWHERE is emitted with ``_wn`` (what no
    branch has claimed yet) and ``_we0_1`` (this branch's mask) beside
    ``_wm``. They are the emitter's, like ``_wm``; counted, they failed
    every such construct as reading and writing two names the source does
    not have (SLSQP's ``enforce_bounds``)."""
    import ast as pyast

    code = (
        "def clip(x, xl, xu):\n"
        "    _wm = (x < xl)\n"
        "    _wn = (~_wm)\n"
        "    x[...][_wm] = (xl)[_wm]\n"
        "    _we0_1 = (_wn & (x > xu))\n"
        "    _wn = (_wn & (~(x > xu)))\n"
        "    x[...][_we0_1] = (xu)[_we0_1]\n"
    )
    reads, writes = span_rwset(pyast.parse(code), 2, 7, Protocol())
    assert reads == {"x", "xl", "xu"}
    assert writes == {"x"}


def test_a_do_loop_s_held_bounds_are_scaffolding() -> None:
    """A counted DO whose index is read after the loop, and whose body writes
    a name its bounds use, holds the bounds in ``_dolo_i``/``_dohi_i``/
    ``_dost_i`` so the completion value is the one Fortran computed at
    entry. They are the emitter's, like ``_wm``: the source reads ``m`` and
    writes ``i`` and ``m``, and nothing else."""
    import ast as pyast

    code = (
        "def trim(m):\n"
        "    _dolo_i = 1\n"
        "    _dohi_i = m\n"
        "    _dost_i = 2\n"
        "    for i in range(_dolo_i, _dohi_i + 1, _dost_i):\n"
        "        m = m - 1\n"
        "    else:\n"
        "        i = (_dolo_i) + max(0, ((_dohi_i) - (_dolo_i) + (_dost_i)) // (_dost_i))"
        " * (_dost_i)\n"
        "    return m, i\n"
    )
    protocol = Protocol(scaffolding=frozenset({"range", "max"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 8, protocol)
    assert reads == {"m"}
    assert writes == {"i", "m"}


def test_an_assumed_size_write_back_writes_its_target() -> None:
    """``_f_seq_tail_out(a, start, value)`` is the copy-out of a callee's
    assumed-size dummy onto the caller's matrix -- a write of ``a``, the way
    ``_f_copy_out`` is, with the start expression and the value read."""
    import ast as pyast

    code = (
        "def recover(a, w, i, n):\n"
        "    _f_seq_tail_out(a, (i - 1) + (1 - 1) * 1 * np.size(a, 0), np.ravel(w, order='F'))\n"
    )
    protocol = Protocol(scaffolding=frozenset({"np", "_f_seq_tail_out"}))
    reads, writes = span_rwset(pyast.parse(code), 2, 2, protocol)
    assert reads == {"a", "i", "w"}
    assert writes == {"a"}


def test_a_procedure_name_the_function_binds_is_a_variable() -> None:
    """``rpqr79`` has a local ``scale``; ``cpoly`` contains a function
    ``scale``, so the name is in ``procedures``. Python and Fortran both
    resolve it inside ``rpqr79`` to the local, so a load of it there is a
    read -- it was skipped as a call, and the block failed on the source's
    read of it. At callee position the name stays a call, and in a function
    that binds nothing of the name it stays a call everywhere."""
    import ast as pyast

    code = "def rpqr79(coeff):\n    scale = 1.0 / coeff[0]\n    work = coeff[1] * scale\n"
    protocol = Protocol(procedures=frozenset({"scale", "rpqr79"}))
    reads, writes = span_rwset(pyast.parse(code), 3, 3, protocol, own="rpqr79")
    assert reads == {"coeff", "scale"} and writes == {"work"}

    other = "def cpoly(pt):\n    bnd = scale(pt)\n    scale = 2.0\n"
    reads, writes = span_rwset(pyast.parse(other), 2, 2, protocol, own="cpoly")
    assert reads == {"pt"} and writes == {"bnd"}, "callee position is control flow"

    unbound = "def cauchy(pt):\n    bnd = scale * pt[0]\n"
    reads, writes = span_rwset(pyast.parse(unbound), 2, 2, protocol, own="cauchy")
    assert reads == {"pt"} and writes == {"bnd"}, "nothing binds scale here: a procedure"


def test_a_renamed_alias_attribute_reads_back_like_a_renamed_local() -> None:
    """A sibling's global named after a Python keyword or a reserved name is
    emitted with the ``pysafe`` suffix -- ``_wa.as_`` for WW3's module
    pointer ``as``, ``_wg.len_`` for ``len`` -- exactly as a local would be,
    and reads back the same way. Left as ``as_``, every block touching it
    disagreed with the source."""
    import ast as pyast

    from recast.transform.numpy.vocabulary import RESERVED

    code = "def init():\n    _wa.as_ = _wg.len_ + _wg.si\n"
    protocol = Protocol(aliases=frozenset({"_wa", "_wg"}), reserved=RESERVED)
    reads, writes = span_rwset(pyast.parse(code), 2, 2, protocol)
    assert reads == {"len", "si"}
    assert writes == {"as"}


def test_an_association_the_construct_never_uses_is_no_write(tmp_path: Path) -> None:
    """The translation binds only the names the body uses; ELM's
    ``leafn_storage => veg_ns%leafn_storage`` was counted on this side alone."""
    from recast.fortran._parse import f03, parse, walk
    from recast.fortran.rwset import names_used

    source = tmp_path / "s.f90"
    source.write_text(
        "subroutine s(a, b, x)\n  real :: a, b, x\n  associate (p => a, q => b)\n"
        "    x = p\n  end associate\nend subroutine s\n"
    )
    (construct,) = walk(parse(source), f03.Associate_Construct)
    assert names_used(construct) == {"a", "b", "x", "p"}
