"""A character array parameter whose elements are quote characters.

marbl_utils_mod.f90:67 ``character, dimension(2), parameter ::
ignore_substr_delims = (/'"', "'"/)`` was emitted ``np.array(['"', '''],
dtype=object)``: an unterminated string literal, so marbl_utils_mod_constants.py
did not import, and with it no unit that uses marbl_utils_mod (every
marbl_interior_tendency_mod subprogram in the cand-o1b replay).
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("fparser")

SOURCE = """\
module k_utils
  implicit none
  character, dimension(2), parameter :: delims = (/'"', "'"/)
  character(len=3), dimension(2), parameter :: pair = (/'a"b', "c'd"/)
end module k_utils
"""


def test_quote_elements_are_python_literals(tmp_path: Path) -> None:
    import numpy as np

    from recast.fortran.constants import extract
    from recast.transform.numpy.constants import constants_module

    path = tmp_path / "k_utils.f90"
    path.write_text(SOURCE)
    text = constants_module(extract(path))
    namespace: dict[str, object] = {"np": np}
    exec(compile(text, "k_utils_constants.py", "exec"), namespace)
    assert list(namespace["DELIMS"]) == ['"', "'"]
    assert list(namespace["PAIR"]) == ['a"b', "c'd"]
