"""Test-wide fixtures.

Kept to the one thing every test in this suite needs and none of them should
have to say.
"""

from __future__ import annotations

import os
import platform

import pytest

# The emitted JAX package pins this itself: with FMA3 available XLA contracts
# ``a * b + c`` and the byte-for-byte comparisons differ in the last bit. Set
# before any test imports jax, which reads it once.
if platform.machine().lower() in ("x86_64", "amd64") and "xla_cpu_max_isa" not in os.environ.get(
    "XLA_FLAGS", ""
):
    os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} --xla_cpu_max_isa=AVX".strip()


@pytest.fixture(autouse=True)
def _disposable_output(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Send every run's ``output/`` somewhere the test run can throw away.

    ``run_recipe``'s default is ``<cwd>/output/<project>``, and the cwd of a
    test is this repository. Without this the suite writes one directory per
    ``run_recipe`` call into the checkout -- which is not a failure any
    assertion catches, only a mess that shows up in ``git status`` later.
    """
    monkeypatch.setenv("RECAST_OUTPUT_HOME", str(tmp_path_factory.mktemp("output")))
