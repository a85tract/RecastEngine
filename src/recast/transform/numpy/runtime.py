"""The runtime a translated module needs to mean what the Fortran meant.

Pasted verbatim into every generated file, which is why it lives here as real
code rather than as the string constant it used to be. A string is not linted,
not type-checked, and not testable, and this is the last place in the pipeline
that should be none of those things: these are the definitions of ``sign``,
``mod``, ``nint`` and ``transfer``, and each one exists precisely because
Python's answer differs from Fortran's.

The differences are not exotic. ``MOD`` truncates toward zero and ``%`` floors,
so they disagree on every negative operand. ``NINT`` rounds half away from zero
and ``round`` rounds to even, so they disagree on every exact ``.5``. Integer
division truncates in Fortran and floors in Python. A translation that uses the
Python spelling produces numbers that are close, plausible, and wrong in a way
no structural check notices -- only a bit-exact comparison against the original
catches it, and only on inputs that happen to reach the case.

``emit`` renders this module's source for inlining. The generated file has to
stand alone -- it is the product, and it is imported by a comparison harness
with no reason to have the engine installed -- so the text is copied in rather
than imported.
"""

from __future__ import annotations

import inspect
import math
import os
import re as _re
from typing import Any

import numpy as np

__all__ = ["REQUIRED_IMPORTS", "emit"]

REQUIRED_IMPORTS = (
    "import math",
    "import os",
    "import re as _re",
    "from typing import Any",
    "",
    "import numpy as np",
)
"""What a file containing ``emit()``'s text has to import for it to run.

Declared here rather than known by a header template in the Transform: this
module decides what it needs, and a template that has to be edited in step with
it would be a second copy of the same fact.
"""

_LIBM_STRICT = os.environ.get("PY_LIBM_STRICT", "1") == "1"
"""Strict libm, on by default.

``np.exp``/``log``/``power`` (npy_math, SIMD) differ from glibc libm by one
ULP. This backend serves the bit-exact gates, so agreement wins; setting
``PY_LIBM_STRICT=0`` buys throughput, and the njit and CUDA backends are the
ones to reach for when throughput is the point.
"""


def _f_vexp(x: Any) -> Any:
    if _LIBM_STRICT:
        return np.array([math.exp(v) for v in np.ravel(x)]).reshape(np.shape(x))
    return np.exp(x)


def _f_vlog(x: Any) -> Any:
    if _LIBM_STRICT:
        return np.array([_f_log(v) for v in np.ravel(x)]).reshape(np.shape(x))
    return np.log(x)


def _f_vlog10(x: Any) -> Any:
    if _LIBM_STRICT:
        return np.array([_f_log10(v) for v in np.ravel(x)]).reshape(np.shape(x))
    return np.log10(x)


def _f_vpow(a: Any, b: Any) -> Any:
    """array ** : CPython scalar pow == gfortran (libm pow / squaring for
    int exponents); np.power is 1 ULP off either."""
    if _LIBM_STRICT:
        bc = np.broadcast(a, b)
        return np.array([x**y for x, y in bc]).reshape(bc.shape)
    return a**b


def _f_powi(x: Any, n: Any) -> Any:
    """``x ** n`` for an integer exponent the compiler could not read off.

    ``(xe(i)-x0)**(j-1)`` inside a loop is one: there is no literal to
    expand, so what the emitter had left was Python's ``**``, which is a
    libm ``pow`` call. gfortran does not call ``pow`` for an integer
    exponent at any point -- libgcc's ``__powidf2`` squares and multiplies,
    LSB first, exactly as ``expand_power`` spells out when the exponent *is*
    a literal -- and the two are one to two ULP apart, which is enough to
    fail a bit-exact gate and not enough to notice by looking.
    """
    count = int(n)
    remaining = -count if count < 0 else count
    result: Any = None
    square = x
    while remaining:
        if remaining & 1:
            result = square if result is None else result * square
        remaining >>= 1
        if remaining:
            square = square * square
    if result is None:
        return x**0
    return 1.0 / result if count < 0 else result


def _f_ipow(x: Any, n: Any) -> Any:
    """Fortran INTEGER ** INTEGER, which stays an integer for any exponent.

    A negative exponent is ``1 / x**|n|`` in integer division
    (F2018 10.1.5.2.2): zero for every base but 1 and -1, which give 1 and
    +-1, and a division by zero for 0 -- the reference traps, and so does
    this. Python's ``2 ** -1`` is the float 0.5 (FNP-D0012). A non-negative
    exponent is ``x ** n`` exactly as it was, types included; arrays take
    the same answer elementwise, in the base's dtype.
    """
    if np.ndim(x) == 0 and np.ndim(n) == 0:
        if n >= 0:
            return x**n
        if x == 0:
            raise ZeroDivisionError("0 ** a negative integer")
        return x ** (-n % 2) if x in (1, -1) else x * 0
    base, power = np.asarray(x), np.asarray(n)
    if np.any((base == 0) & (power < 0)):
        raise ZeroDivisionError("0 ** a negative integer")
    exponent = np.where(power >= 0, power, -power % 2).astype(base.dtype)
    return np.where((power >= 0) | (np.abs(base) == 1), base**exponent, 0)


def _f_cfold(fn: Any, *args: Any) -> Any:
    """gfortran evaluates constant-argument intrinsics at COMPILE time
    with MPFR (correctly rounded) — that value matches no runtime libm
    (proven: gamma(1.8) differs from BOTH libgfortran and glibc)."""
    import mpmath as mp

    with mp.workprec(200):
        return float(getattr(mp, fn)(*[mp.mpf(float(a)) for a in args]))


def _f_vachar(x: Any) -> Any:
    """Fortran ACHAR over an array: one character per element.

    ``chr`` elementwise rather than a NumPy ``str_`` view, because the
    result is an item list a WRITE hands to the formatter one value at a
    time, and a fixed-width NumPy string array would pad every one of them.
    """
    return np.array([chr(int(v)) for v in np.ravel(x)], dtype=object).reshape(np.shape(x))


def _f_floor_ceiling(x: Any, kind: Any, up: bool) -> Any:
    """FLOOR (``up`` false) or CEILING of ``x`` into the INTEGER ``kind``, as
    gfortran compiles them: the hardware truncation -- the kind's most
    negative integer for a NaN, an infinity or a value past its range --
    then one down where ``x >= t`` does not hold (one up where ``x <= t``
    does not), wrapping. A NaN fails both comparisons, so ``floor(NaN)`` is
    2147483647 and ``ceiling(NaN)`` -2147483647; ``floor(-3d10)`` is
    2147483647 too. ``math.floor`` raised on the NaN and the infinity, grew
    past the kind, and ignored KIND; ``astype(np.int32)`` answered
    -2147483648 for all of these. Scalars and arrays alike."""
    dtype = np.int64 if int(kind or 4) == 8 else np.int32
    if type(x) in _F_REAL_SCALARS and math.isfinite(x):
        whole = math.ceil(x) if up else math.floor(x)
        bound = 2 ** (63 if dtype is np.int64 else 31)
        if -bound <= whole < bound:
            return dtype(whole)
    a = np.asarray(x)
    if a.dtype.kind in "iub":
        return a.astype(dtype)[()]
    if _fq_is(a):
        # binary128: the gfortran runtime's own conversion, into the kind
        # (``math.floor`` raised on a NaN or an infinity and grew past it)
        name = ("ceiling" if up else "floor") + ("8" if dtype is np.int64 else "4")
        return _fq_fn(name, x)
    if a.dtype.kind != "f":
        return math.ceil(x) if up else math.floor(x)
    limit = 2.0 ** (63 if dtype is np.int64 else 31)
    with np.errstate(invalid="ignore", over="ignore"):
        t = np.trunc(a)
        inside = (t >= -limit) & (t < limit)
        whole = np.where(inside, np.where(inside, t, 0).astype(dtype), dtype(-limit))
        if up:
            out = whole + (~(a <= whole)).astype(dtype)
        else:
            out = whole - (~(a >= whole)).astype(dtype)
    return np.asarray(out, dtype=dtype)[()]


def _f_floor(x: Any, kind: Any = None) -> Any:
    """Fortran FLOOR, the scalar table's spelling; see ``_f_floor_ceiling``.
    A one-element array is the scalar ``math.floor`` made of it (a scalar
    the bridge hands over by reference arrives as one)."""
    if isinstance(x, np.ndarray) and x.size == 1:
        x = x.reshape(())[()]
    return _f_floor_ceiling(x, kind, False)


def _f_ceiling(x: Any, kind: Any = None) -> Any:
    """Fortran CEILING, the scalar table's spelling; see ``_f_floor``."""
    if isinstance(x, np.ndarray) and x.size == 1:
        x = x.reshape(())[()]
    return _f_floor_ceiling(x, kind, True)


def _f_vceil(x: Any, kind: Any = None) -> Any:
    """Fortran CEILING of an array: ``_f_ceiling``."""
    return _f_floor_ceiling(x, kind, True)


def _f_vfloor(x: Any, kind: Any = None) -> Any:
    """Fortran FLOOR of an array: ``_f_floor``."""
    return _f_floor_ceiling(x, kind, False)


class _FLoopExit(Exception):
    """``EXIT <name>`` naming a DO that is not the innermost one.

    Python's ``break`` leaves one loop, and Fortran's named EXIT leaves the
    one it names. Emitting ``break`` for both is not a shape difference: it
    leaves the *inner* loop and then runs whatever follows it inside the
    outer one, so the program keeps going down a path the Fortran had
    abandoned. The named loop catches this and checks the name, so an EXIT
    crossing two loops passes through the first.
    """


class _FLoopCycle(Exception):
    """``CYCLE <name>`` naming a DO that is not the innermost one.

    The counterpart of ``_FLoopExit``, and the more dangerous of the two: a
    wrong ``continue`` re-runs an inner loop that was supposed to be
    finished, which usually still terminates and still produces numbers.
    """


class _FBlockExit(Exception):
    """``EXIT <name>`` naming an enclosing BLOCK construct.

    A BLOCK is inlined rather than emitted as a scope of its own, so there
    is no Python construct for a ``break`` to leave -- it would bind to
    whatever loop happens to be outside.
    """


class _FGoto(Exception):
    """forward-goto region jump (structured replacement for `goto L`)."""


def _f_ecall(fn: Any, *args: Any, **kw: Any) -> Any:
    """ELEMENTAL procedure broadcast over array actuals: run the scalar
    translation per element (keeps the strict-libm scalar paths and the
    scalar control flow intact). Keywords (optional/want_ sentinels)
    broadcast alongside.

    ``np.vectorize`` settles its result type by calling ``fn`` on the first
    element, and a zero-size section -- a zero-trip ``a(1:n)``, ordinary
    Fortran -- has none: it raised where gfortran does nothing. The result
    is as empty as the actuals, of their type.

    The bit intrinsics are mapped here too, and ``np.vectorize`` hands them
    Python ints, which carry no dtype for ``_int_bits`` to read. So the
    width they were not given is read off the arrays, and the result kept
    in it -- their Python ints came back int64 whatever the operands were.
    """
    arrays = [a for a in (*args, *kw.values()) if isinstance(a, np.ndarray)]
    if any(a.size == 0 for a in arrays):
        shape = np.broadcast_shapes(*(a.shape for a in arrays))
        return np.empty(shape, dtype=np.result_type(*arrays))
    if fn in (_f_iand, _f_ior, _f_ieor, _f_ishft) and len(args) >= 2:
        operands = args[:1] if fn is _f_ishft else args[:2]
        bits = (args[2] if len(args) > 2 else kw.get("bits")) or _int_bits(*operands)
        mapped = np.vectorize(fn, excluded={"bits"})(args[0], args[1], bits=bits)
        return mapped.astype(f"int{bits}") if bits in (8, 16, 32, 64) else mapped
    return np.vectorize(fn)(*args, **kw)


def _f_copy_out(dst: Any, src: Any) -> None:
    """Copy a callee's returned OUT array into the caller's buffer.

    ``dst[...] = src`` when the shapes agree. When they do not -- a
    ``pcols``-wide buffer receiving an ``ncol``-wide result, a rank-1
    buffer receiving a section, a ``y(3, 2)`` handed to a dummy declared
    ``x(2, 2)`` -- the dummy was the leading part of the buffer's storage
    (F2018 15.5.2.11): the callee's elements land on the buffer's first
    column-major positions, and the rest is left as it was, which is what
    Fortran's by-reference OUT did. Not a box of the leading rows and
    columns, which is where a rank-2 mismatch used to put them, and not in
    C order, which is how a rank mismatch used to walk them -- through a
    ``ravel`` that is a copy of any buffer but a C-contiguous one, so the
    write went nowhere. ``None`` is an unsupplied optional, and nothing is
    written."""
    if dst is None:
        return
    if not isinstance(src, np.ndarray):
        dst[...] = src
        return
    if src.shape == dst.shape:
        dst[...] = src
        return
    flat = np.ravel(dst, order="F")
    n = min(src.size, flat.size)
    flat[:n] = np.ravel(src, order="F")[:n]
    if not np.may_share_memory(flat, dst):
        dst[...] = np.reshape(flat, np.shape(dst), order="F")


def _f_seq_shape(arr: Any, *extents: Any) -> Any:
    """A whole array actual as the explicit-shape dummy it is handed to sees it.

    The dummy is the leading part of the actual's storage, in array element
    order, whatever extents it declares (F2018 15.5.2.11): ``z(3, 2)`` to
    ``x(2, 2)`` makes ``x(1, 2)`` the actual's third element, ``z(3, 1)``,
    where the array itself, handed over in its own shape, answers ``z(1, 2)``
    -- and a whole-array operation in the callee spans all six. So the
    caller's first elements in column-major order, folded onto the dummy's
    extents, and a view wherever one exists, which the callee's in-place
    writes reach: the leading columns when the leading extents agree --
    ``z(3, 4)`` to ``x(3, 2)`` -- whatever the actual's layout, and the fold
    of a Fortran-contiguous actual. Otherwise a copy, which the call's
    copy-out (``_f_copy_out``, storage order) puts back. The array itself
    when the shapes agree, which is every call a caller can see the extents
    of, and when it is too short to hold the dummy, which Fortran does not
    allow."""
    shape = tuple(max(int(e), 0) for e in extents)
    if not isinstance(arr, np.ndarray) or arr.shape == shape:
        return arr
    span = math.prod(shape)
    if span > arr.size or len(shape) != arr.ndim:
        return arr
    if shape[:-1] == arr.shape[:-1]:
        return arr[..., : shape[-1]]
    return np.reshape(np.ravel(arr, order="F")[:span], shape, order="F")


class _FSeqCopy(np.ndarray):
    """A storage tail ``_f_seq_tail`` could not hand out as a view, and so
    copied: ``_f_taken`` is what it was copied from, which is how
    ``_f_seq_tail_out`` tells what the callee changed in it."""

    _f_taken: Any = None


def _f_seq_tail(arr: Any, start: Any, *leading: Any) -> Any:
    """Sequence association of an array element with an assumed-size dummy.

    The caller's storage from 0-based column-major position ``start`` to the
    end of ``arr``, which is what ``x(*)`` spans when ``a(i, j)`` is passed
    for it. ``leading`` are the extents of the dummy's leading axes, ``u(iue,
    *)``: the storage folds onto them in column-major order, and its last
    column is the partial one Fortran's storage has, padded out here to a
    whole one nobody may read.

    A view wherever one is exact -- a Fortran-contiguous actual whose tail
    fills whole columns -- so the callee's in-place writes land in the
    caller's array. Anything else is a copy: a C-ordered actual, and a tail
    that ends in a partial column, which is the BLAS row walk ``h12(...,
    a(i, 1), mda, ...)`` whenever ``i > 1``. A view of rows ``i`` onwards
    answered ``u(1, j)`` but lost every element past the bottom of a column,
    which Fortran finds at the top of the next one, and a view of whole
    columns lost the partial last one. The copy remembers what it was made
    from, and ``_f_seq_tail_out`` puts back only what the callee changed in
    it: the same call may hand the callee another view of the same storage
    -- ``h12``'s ``c(i, 1)`` and ``c(j, 1)`` -- whose writes a wholesale copy
    back would undo."""
    at = int(start)
    extents = [int(e) for e in leading]
    tail = np.ravel(arr, order="F")[at:]
    if extents:
        block = math.prod(extents)
        columns = -(-tail.size // block) if block else 0
        short = columns * block - tail.size
        if short > 0:
            tail = np.concatenate([tail, np.zeros(short, dtype=tail.dtype)])
        tail = np.reshape(tail[: columns * block], (*extents, columns), order="F")
    if np.may_share_memory(tail, arr):
        return tail
    copy = tail.view(_FSeqCopy)
    copy._f_taken = np.array(tail, copy=True)
    return copy


def _f_changed(after: Any, before: Any) -> Any:
    """Which elements of ``after`` differ from ``before``, to the bit: a NaN
    left alone is unchanged, and ``-0.0`` written over ``0.0`` is not."""
    after, before = np.ascontiguousarray(after), np.ascontiguousarray(before)
    if after.dtype != before.dtype or after.dtype.hasobject:
        return np.asarray(after != before, dtype=bool)
    width = after.dtype.itemsize
    bits = after.view(np.uint8).reshape(-1, width) != before.view(np.uint8).reshape(-1, width)
    return np.any(bits, axis=1)


def _f_seq_tail_out(dst: Any, start: Any, src: Any) -> None:
    """Copy a callee's returned assumed-size array back onto the storage
    ``_f_seq_tail(dst, start, ...)`` handed it.

    Where the tail was a view the callee wrote the caller's array in place
    and there is nothing to do. Where it was a copy the callee's writes
    reach ``dst`` only through here, at the same column-major positions --
    those it changed, when the copy says what it was made from, so a write
    made meanwhile through another view of the same storage stands; all of
    them when it does not, as for the array a callee builds for a whole
    actual of another rank. Padding past the end of the storage is
    dropped."""
    if dst is None or not isinstance(src, np.ndarray):
        return
    if np.may_share_memory(src, dst):
        return
    values = np.ravel(src, order="F")
    flat = np.ravel(dst, order="F")
    at = int(start)
    n = min(values.size, max(flat.size - at, 0))
    if n <= 0:
        return
    taken = getattr(src, "_f_taken", None)
    if taken is not None and np.shape(taken) == np.shape(src):
        changed = _f_changed(values[:n], np.ravel(taken, order="F")[:n])
        flat[at : at + n][changed] = values[:n][changed]
    else:
        flat[at : at + n] = values[:n]
    if not np.may_share_memory(flat, dst):
        dst[...] = np.reshape(flat, np.shape(dst), order="F")


def _f_rstep(lo: Any, hi: Any, st: Any) -> Any:
    """Fortran lo:hi:st (st<0, inclusive, 1-based) -> python slice; the
    exclusive stop edge underflows at hi==1, which needs None."""
    return slice(lo - 1, hi - 2 if hi >= 2 else None, st)


def _f_rstep_lb(lo: Any, hi: Any, st: Any, lb: Any) -> Any:
    """Fortran lo:hi:st (st<0, inclusive) with declared lower bound lb.

    The emitter spells both edges: an implied one is the axis's bound, not
    the end a negative step walks from, so ``a(::-1)`` is empty. ``None``
    still means Python's open edge, for a caller that means that.

    Counting down from below where it stops, the section is empty, and its
    edges need not be within the bounds: ``a(0:3:-1)`` is nothing, where
    the slice it spells starts at ``-1`` -- the last element -- and walks
    down to the third."""
    if lo is not None and hi is not None and lo < hi:
        return slice(0, 0, st)
    start = None if lo is None else lo - lb
    stop = None
    if hi is not None:
        index = hi - lb
        stop = index - 1 if index >= 1 else None
    return slice(start, stop, st)


def _f_rstep_any(lo: Any, hi: Any, st: Any, lb: Any) -> Any:
    """Fortran lo:hi:st with a step of either sign (a variable the source
    reads at run time), inclusive edges, declared lower bound lb; the
    emitter spells an implied edge as the bound it stands for. Ascending,
    the stop edge is one past ``hi``; descending, ``_f_rstep_lb`` works it
    out (#75)."""
    if st < 0:
        return _f_rstep_lb(lo, hi, st, lb)
    if lo is not None and hi is not None and hi < lo:
        # Empty, and its stop edge may be below zero, where Python counts
        # from the end of the axis.
        return slice(0, 0, st)
    start = None if lo is None else lo - lb
    stop = None if hi is None else hi - lb + 1
    return slice(start, stop, st)


def _f_vdot(a: Any, b: Any) -> Any:
    """Fortran DOT_PRODUCT accumulates in order; np.dot (BLAS/pairwise)
    rounds differently.

    The accumulator starts at the operands' own zero. It started at
    ``0.0``, so the DOT_PRODUCT of two INTEGER arrays was a float, and
    wherever the emitter's typing did not wrap it -- a subscript,
    ``c(dot_product(a, b))`` -- NumPy refused it as an index (FNP-D0040).
    For REAL operands ``float64(0) + x*y`` is ``0.0 + x*y`` to the bit. A
    COMPLEX first operand is conjugated, as F2018 16.9.66 has it."""
    x_, y_ = np.asarray(a), np.asarray(b)
    if np.iscomplexobj(x_):
        x_ = np.conj(x_)
    if _LIBM_STRICT:
        s = np.result_type(x_, y_).type(0)
        # Unchecked on purpose: this is the emitted runtime, and it has
        # been through bit-exact gates in this form. A length mismatch is
        # invalid Fortran that never reaches here.
        for x, y in zip(np.ravel(x_), np.ravel(y_)):  # noqa: B905
            s += x * y
        return s
    return np.dot(x_, y_)


def _f_vsum(a: Any, axis: Any = None) -> Any:
    """Fortran SUM accumulates in element order; np.sum pairs terms and
    rounds differently (CLUBB's vertical_integral: 12 ULP)."""
    if _LIBM_STRICT:
        arr = np.asarray(a)
        if axis is None:
            s = arr.dtype.type(0) if arr.dtype.kind in "fc" else 0
            for x in np.ravel(arr, order="F"):
                s = s + x
            return s
        out = np.zeros(arr.shape[:axis] + arr.shape[axis + 1 :], dtype=arr.dtype)
        for i in range(arr.shape[axis]):
            out = out + np.take(arr, i, axis=axis)
        return out
    return np.sum(a, axis=axis)


def _fstr_eq(a: str, b: str) -> bool:
    """Fortran character equality: pad shorter operand with blanks."""
    return a.rstrip(" ") == b.rstrip(" ")


class _new_derived:  # noqa: N801  (the emitted name; not a class the engine exposes)
    """Fortran derived-type local: attribute container (components are
    attached by translated allocate statements)."""

    pass


class _Records(np.ndarray):
    """An object array of derived-type records, each built on first access.

    Fortran has every element of ``type(t) :: x(n)`` existing the moment
    the array does; building them all up front is what the language does,
    and it is also 4 KB of Python per record -- MFC's
    ``patch_ib(num_ib_patches_max_namelist)`` is 216000 of them, 830 MB
    per import of the module, in every process the gate spawns. So the
    buffer starts as ``None``s and an element is made by the factory the
    first time it is read, which is the same record the eager array would
    have held there. Views and copies keep the factory.
    """

    _factory: Any = None

    def __array_finalize__(self, obj: Any) -> None:
        self._factory = getattr(obj, "_factory", None)

    def __getitem__(self, key: Any) -> Any:
        item = super().__getitem__(key)
        if item is None and self._factory is not None:
            item = self._factory()
            super().__setitem__(key, item)
        return item

    def __iter__(self) -> Any:
        for index in range(self.shape[0]):
            yield self[index]

    def __reduce__(self) -> Any:  # pickled across the gate's process boundary
        base = super().__reduce__()
        return (base[0], base[1], (base[2], self._factory))

    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state[0])
        self._factory = state[1]


def _derived_records(factory: Any, shape: Any) -> Any:
    """``type(t) :: x(shape)`` as module or local storage: see ``_Records``."""
    records = np.empty(shape, dtype=object, order="F").view(_Records)
    records._factory = factory
    return records


def _copy_derived(obj: Any) -> Any:
    """Fortran derived-type assignment is a DEEP copy (incl. array
    components); python name binding is not. A POINTER component is the
    exception: the copy is associated with the same target (WW3's
    ``gsu = gsu_create(...)``: ``gsu%ptr`` is the record the call made, its
    ``xg8`` still the caller's grid). The factory names a record's pointer
    components (``_f_pointers``); their values are kept, not copied."""
    import copy

    memo: dict[int, Any] = {}
    _f_keep_pointers(obj, memo, set())
    return copy.deepcopy(obj, memo)


def _f_keep_pointers(obj: Any, memo: dict[int, Any], seen: set[int]) -> None:
    """Seed ``deepcopy``'s memo with the targets of every POINTER component
    reached through the records ``obj`` holds by value."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for item in obj.flat:
                if item is not None:
                    _f_keep_pointers(item, memo, seen)
        return
    fields = getattr(obj, "__dict__", None)
    if not fields:
        return
    pointers = fields.get("_f_pointers") or ()
    for name, value in fields.items():
        if value is None or isinstance(value, (bool, int, float, str, tuple)):
            continue
        if name in pointers:
            memo[id(value)] = value
        else:
            _f_keep_pointers(value, memo, seen)


def _f_trim(s: str) -> str:
    """Fortran TRIM: strip trailing blanks only."""
    return s.rstrip(" ")


def _f_substr_set(s: str, lo: int, hi: int | None, v: str) -> str:
    """``s(lo:hi) = v`` for a character scalar: characters lo..hi replaced by
    ``v`` cut or blank-padded to the range, every other character kept; a
    zero-length range changes nothing. The value is blank-extended to ``hi``
    first: a character value's trailing blanks are implicit here."""
    hi = len(s) if hi is None else int(hi)
    lo = int(lo)
    width = hi - lo + 1
    if width <= 0:
        return s
    s = s.ljust(hi)
    return s[: lo - 1] + str(v)[:width].ljust(width) + s[hi:]


def _f_len_trim(s: str) -> int:
    return len(s.rstrip(" "))


def _f_adjustl(s: str) -> str:
    """Fortran ADJUSTL keeps length (pads right)."""
    return s.lstrip(" ").ljust(len(s))


def _f_sqrt(x: Any) -> Any:
    """Fortran SQRT of a negative real is a NaN, not an exception.

    ``math.sqrt`` raises ValueError there, which turns a number the Fortran
    would have carried on computing with into a crash -- and a crash the
    differential gate reports as "the candidate raised" rather than as the
    NaN both sides produce. Non-negative arguments go through ``math.sqrt``
    unchanged: the correctly-rounded hardware square root, bit for bit what
    the compiled reference does.
    """
    return math.sqrt(x) if x >= 0.0 else float("nan")


def _f_log(x: Any) -> Any:
    """Fortran LOG outside its domain is an IEEE value, not an exception.

    ``math.log`` raises ValueError at zero and below, where the compiled
    reference carries on with ``-Infinity`` and ``NaN`` -- and where the body
    that reached it usually clamps the result a line later, as
    ``iixexp`` does with an index off an exponential mesh. Raising there
    turns a number both sides agree on into "the candidate raised", which
    the differential gate reports as no comparison at all. Positive
    arguments go through ``math.log`` unchanged, which is the compiled
    reference's own libm call.
    """
    if x > 0.0:
        return math.log(x)
    return float("-inf") if x == 0.0 else float("nan")


def _f_log10(x: Any) -> Any:
    """Fortran LOG10 outside its domain, for the reason ``_f_log`` gives."""
    if x > 0.0:
        return math.log10(x)
    return float("-inf") if x == 0.0 else float("nan")


_INT32_LIMIT = 2147483648.0
"""One past the largest default INTEGER, as a float: the conversion's edge."""


def _f_cmplx(x: Any, y: Any, dtype: Any = np.complex128) -> Any:
    """Fortran CMPLX(X, Y [, KIND]) over arrays: the parts placed, not
    combined by arithmetic, so a signed zero or an infinity in either part
    survives (``x + 1j * y`` turns ``-0.0`` into ``+0.0`` and ``inf`` into
    ``nan``). Each part rounds to the kind's real, as the compiler rounds it."""
    real = np.asarray(x)
    imag = np.asarray(y)
    out = np.empty(np.broadcast(real, imag).shape, dtype=dtype)
    out.real = real
    out.imag = imag
    return out


def _f_maxval(a: Any, mask: Any, axis: Any = None) -> Any:
    """Fortran MAXVAL(ARRAY, MASK=): the largest selected element, or -HUGE
    of the array's type where nothing is selected."""
    arr = np.asarray(a)
    floor = np.finfo(arr.dtype).min if arr.dtype.kind == "f" else -np.iinfo(arr.dtype).max
    return np.max(np.where(mask, arr, floor), axis=axis)


def _f_minval(a: Any, mask: Any, axis: Any = None) -> Any:
    """Fortran MINVAL(ARRAY, MASK=): the smallest selected element, or +HUGE
    of the array's type where nothing is selected."""
    arr = np.asarray(a)
    ceiling = np.finfo(arr.dtype).max if arr.dtype.kind == "f" else np.iinfo(arr.dtype).max
    return np.min(np.where(mask, arr, ceiling), axis=axis)


def _f_int(x: Any, kind: Any = None) -> Any:
    """Fortran INT: truncate toward zero, into an integer of the given kind.

    Python's ``int`` raises on a NaN and grows without bound on a value no
    INTEGER can hold; the compiled reference does neither. gfortran emits the
    hardware conversion, which answers every value it cannot represent --
    NaN and overflow alike -- with the most negative integer of the kind, and
    a body that has just taken ``LOG`` of something non-positive is exactly
    where that happens. ``iixexp`` then clamps the index to ``1``, on both
    sides, which is the number the comparison is about.
    """
    dtype = np.int64 if int(kind or 4) == 8 else np.int32
    limit = _INT32_LIMIT * (2**32 if dtype is np.int64 else 1)
    if isinstance(x, (int, np.integer)):
        return dtype(x)
    if isinstance(x, np.ndarray) and x.size != 1:
        # An array the emitter could not rank (``int(b%a)``): per element. A
        # one-element array stays the scalar it was (a scalar the bridge
        # hands over by reference arrives as one).
        return _f_vint(x, kind)
    if _fq_is(x):
        return _fq_int(x, kind)
    value = float(x)
    if not -limit <= value < limit:  # NaN compares false and lands here too
        return dtype(-limit)
    return dtype(int(value))


def _f_min(*xs: Any) -> Any:
    """gfortran MIN, as the f2py reference actually computes it (measured
    against the built module, not a standalone toy): a NaN operand is
    absorbed and the other returned wherever it falls -- ``min(NaN, x)`` and
    ``min(x, NaN)`` are both ``x`` -- and the result is NaN only when every
    operand is. This is IEEE ``fmin`` order. gfortran at the golden ``-O1
    -fno-fast-math`` flags emits the comparison with the *computed* operand in
    the position that makes the constant win, so a body reaching ``min(1.0_wp,
    x)`` with ``x`` gone NaN keeps the 1.0 -- a comparison model
    (``(a<b)?a:b``) would let that NaN through and mismatch the reference,
    which is what the earlier "propagate on the right" rule did. Python's
    builtin ``min`` returns its first argument on a NaN, a different trap
    again."""
    r = xs[0]
    for b in xs[1:]:
        if r != r:
            r = b
        elif b == b and b < r:
            r = b
    return r


def _f_max(*xs: Any) -> Any:
    r = xs[0]
    for b in xs[1:]:
        if r != r:
            r = b
        elif b == b and b > r:
            r = b
    return r


def _f_vmin(a: Any, b: Any) -> Any:
    """elementwise gfortran MIN semantics (see _f_min): a NaN in either
    operand is absorbed, so ``fmin`` rather than a comparison that would let
    an operand's NaN through."""
    return np.fmin(a, b)


def _f_vmax(a: Any, b: Any) -> Any:
    return np.fmax(a, b)


def _f_anint(x: Any) -> Any:
    """Fortran ANINT: the nearest whole number, halves away from zero, a REAL
    of the argument's kind -- C's ``round``/``roundf``, which gfortran calls.

    ``np.round`` rounds halves to *even*: ``anint(2.5)`` came out 2.0 and
    ``anint(-0.5)`` -0.0 where gfortran gives 3.0 and -1.0. Nor is it
    ``floor(x + 0.5)``: the addition rounds, so 0.49999999999999994 + 0.5 is
    1.0. The fraction ``x - trunc(x)`` is exact in binary floating point, so
    comparing *it* with a half rounds nothing. A NaN compares false and stays
    NaN; an infinity's fraction is NaN and it stays itself; ``-0.3`` keeps its
    sign. Scalars and arrays alike, real(4) staying real(4)."""
    if type(x) in _F_REAL_SCALARS and math.isfinite(x):
        # the scalar path in integers, exact (``x - t`` is), and a NINT in a
        # loop pays a microsecond rather than a handful of ufunc calls
        t = int(x)  # truncation toward zero; math.trunc rejects np.float32
        frac = x - t
        r = t + 1 if frac >= 0.5 else t - 1 if frac <= -0.5 else t
        return type(x)(r) if r else type(x)(math.copysign(0.0, x))
    t = np.trunc(x)
    with np.errstate(invalid="ignore"):  # inf - inf, whose NaN picks ``t``
        out = np.where(np.abs(x - t) >= 0.5, t + np.copysign(np.ones_like(t), x), t)
    return out[()] if out.ndim == 0 else out


_F_REAL_SCALARS = (float, np.float64, np.float32)
"""The scalar types the rounding shims answer in Python integers."""


def _f_lround(x: Any) -> Any:
    """C's ``lround`` (``lroundf``), which gfortran calls for NINT: ``_f_anint``
    into a 64-bit integer, and INT64_MIN -- the hardware conversion's answer
    -- for a NaN, an infinity or anything past the int64 range."""
    r = np.asarray(_f_anint(x))
    with np.errstate(invalid="ignore"):
        inside = (r >= -(2.0**63)) & (r < 2.0**63)
    return np.where(inside, np.where(inside, r, 0).astype(np.int64), np.int64(-(2**63)))


def _f_nint(x: Any, kind: Any = None) -> Any:
    """Fortran NINT: round half away from zero (not banker's rounding), into
    the INTEGER ``kind`` (4 or 8, as for ``_f_int``).

    gfortran computes even a default-kind NINT as the 64-bit ``lround`` and
    keeps its low 32 bits: ``nint(3.0d10)`` is -64771072, ``nint(2d0**52+1)``
    is 1 and ``nint`` of a NaN -- INT64_MIN, whose low half is zero -- is 0.
    ``floor(x + 0.5)``, which this used to be, rounded 0.49999999999999994 up
    to 1 and an odd integer above 2**52 up to the next even one, and raised
    on a NaN or an int32 overflow.

    An array too, element by element: the emitter spells NINT with the scalar
    name wherever it cannot rank the argument (``nint(b%a)``, a record's
    array component), and ``np.int32`` of a REAL array truncates, silently --
    ``nint([0.5, 1.5, 2.5])`` came out ``[0, 1, 2]``."""
    wide = int(kind or 4) == 8
    if type(x) in _F_REAL_SCALARS:
        r = int(_f_anint(x)) if math.isfinite(x) else -(2**63)
        if not -(2**63) <= r < 2**63:
            r = -(2**63)
        return np.int64(r) if wide else np.int32((r + 2**31) % 2**32 - 2**31)
    if isinstance(x, (float, np.floating)) or (
        isinstance(x, np.ndarray) and x.dtype.kind not in "iub"
    ):
        rounded = _f_lround(x)
        return (rounded if wide else rounded.astype(np.int32))[()]
    return np.int64(x) if wide else np.int32(x)


def _f_sign(a: Any, b: Any) -> Any:
    """Fortran SIGN(a,b). Real b: IEEE copysign (gfortran distinguishes
    -0.0 -> -|a|). Integer b: value compare, b == 0 -> +|a| (differs from
    copysign there — the classic port trap)."""
    if isinstance(b, (float, np.floating)):
        return math.copysign(abs(a), b)
    return abs(a) if b >= 0 else -abs(a)


def _f_mod(a: Any, p: Any) -> Any:
    """Fortran MOD(a,p) = a - int(a/p)*p (truncated, sign follows a).
    Python % floors (sign follows p) — not equivalent for negatives."""
    return a - int(a / p) * p


def _f_int_div(a: Any, b: Any) -> Any:
    """Fortran integer division truncates toward zero; Python // floors.

    In integers throughout: ``int(a / b)`` rounds the quotient to a double
    first, and past 2**53 that is a different integer -- ``(2**53 + 1) / 1``
    came back 2**53 (FNP-D0035). The magnitude's floor is the truncated
    quotient, negated when the signs differ. Arrays elementwise, where
    ``int`` of one raised (FNP-D0036). A scalar result stays a Python int, as
    it always was; an operand that is not an integer at all -- which Fortran
    typing says cannot happen here -- keeps the old spelling."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        if not (np.issubdtype(x.dtype, np.integer) and np.issubdtype(y.dtype, np.integer)):
            return np.trunc(x / y)
        if np.any(y == 0):
            raise ZeroDivisionError("integer division by zero")
        quotients = np.abs(x.astype(np.int64)) // np.abs(y.astype(np.int64))
        signed = np.where((x < 0) != (y < 0), -quotients, quotients)
        return signed.astype(np.result_type(x, y))
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        q = abs(int(a)) // abs(int(b))
        return -q if (a < 0) != (b < 0) else q
    return int(a / b)


def _f_cdiv(a: Any, b: Any) -> Any:
    """Complex ``a / b`` as gfortran computes it: under its default
    ``-fcx-fortran-rules`` the compiler expands the division inline by
    Smith's range reduction (GCC's ``expand_complex_div_wide``), branching
    on ``|br| < |bi|``, with no NaN recovery. NumPy multiplies by a
    reciprocal instead, which differs in the last bits on a large share of
    operands (CARMA's ``miess``: 1-26 ULP). Scalars and arrays alike; a real
    operand is the complex with a zero imaginary part, as the compiler
    converts it."""
    a = np.asarray(a, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    ar, ai, br, bi = a.real, a.imag, b.real, b.imag
    with np.errstate(all="ignore"):
        low = np.abs(br) < np.abs(bi)
        # |br| < |bi|
        ratio1 = br / bi
        div1 = (br * ratio1) + bi
        tr1 = ((ar * ratio1) + ai) / div1
        ti1 = ((ai * ratio1) - ar) / div1
        # otherwise
        ratio2 = bi / br
        div2 = (bi * ratio2) + br
        tr2 = ((ai * ratio2) + ar) / div2
        ti2 = (ai - (ar * ratio2)) / div2
        out = np.empty(np.broadcast(a, b).shape, dtype=np.complex128)
        out.real = np.where(low, tr1, tr2)
        out.imag = np.where(low, ti1, ti2)
    return out[()] if out.ndim == 0 else out


def _f_c4parts(z: Any) -> tuple[Any, Any]:
    """A complex(4) operand's two binary32 parts (an integer or real one
    converted to the complex, as Fortran converts it)."""
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        return z.astype(np.float32), np.zeros_like(z, dtype=np.float32)
    z = z.astype(np.complex64)
    return z.real, z.imag


def _f_c4(real: Any, imag: Any) -> Any:
    """The complex(4) of two binary32 parts, placed (a scalar as a scalar)."""
    out = np.empty(np.broadcast(real, imag).shape, dtype=np.complex64)
    out.real = real
    out.imag = imag
    return out[()] if out.ndim == 0 else out


def _f_c4mul(a: Any, b: Any) -> Any:
    """Complex(4) ``a * b`` as gfortran computes it: GCC's expansion under
    ``-fcx-fortran-rules`` (no NaN recovery), ``ar*br - ai*bi`` and
    ``ar*bi + ai*br``, each product and sum rounded to binary32 -- separate
    NumPy operations, never fused (NumPy's complex64 loops may use FMA). A
    real or integer operand multiplies the parts, as GCC expands a product
    whose operand it knows has no imaginary part."""
    with np.errstate(all="ignore"):
        if not (np.iscomplexobj(a) and np.iscomplexobj(b)):
            z, r = (a, b) if np.iscomplexobj(a) else (b, a)
            zr, zi = _f_c4parts(z)
            r = np.asarray(r).astype(np.float32)
            return _f_c4(zr * r, zi * r)
        ar, ai = _f_c4parts(a)
        br, bi = _f_c4parts(b)
        return _f_c4((ar * br) - (ai * bi), (ar * bi) + (ai * br))


def _f_c4div(a: Any, b: Any) -> Any:
    """Complex(4) ``a / b`` as gfortran computes it: Smith's range reduction
    (``_f_cdiv``) in binary32; by a real or integer, the parts divided, as
    GCC expands a quotient whose divisor has no imaginary part."""
    with np.errstate(all="ignore"):
        ar, ai = _f_c4parts(a)
        if not np.iscomplexobj(b):
            r = np.asarray(b).astype(np.float32)
            return _f_c4(ar / r, ai / r)
        br, bi = _f_c4parts(b)
        low = np.abs(br) < np.abs(bi)
        ratio1 = br / bi
        div1 = (br * ratio1) + bi
        tr1 = ((ar * ratio1) + ai) / div1
        ti1 = ((ai * ratio1) - ar) / div1
        ratio2 = bi / br
        div2 = (bi * ratio2) + br
        tr2 = ((ai * ratio2) + ar) / div2
        ti2 = (ai - (ar * ratio2)) / div2
        return _f_c4(np.where(low, tr1, tr2), np.where(low, ti1, ti2))


def _f_io_values(items: Any) -> list[Any]:
    """An output item list, one value per element.

    A whole array is as many values as it has elements -- Fortran writes them
    all, and repeats the format over them -- so an item that is an array is
    flattened here rather than handed to a formatter that would ask an array
    for its single float.
    """
    values: list[Any] = []
    for item in items:
        if isinstance(item, np.ndarray) and item.ndim:
            values.extend(np.ravel(item).tolist())
        else:
            values.append(item)
    return values


def _f_list_write(*items: Any) -> Any:
    """gfortran list-directed WRITE: the record it produces, item by item.

    Measured against gfortran, because the point of this function is to
    reproduce another language's output byte for byte. An ``integer`` is a
    12-column right-justified field; a ``real(8)`` is 26 columns (a G25.17E3
    field and the blank that separates it from the next); a ``character`` is a
    blank and then its own characters, the blank left out after another
    character item; a ``logical`` is a blank and ``T`` or
    ``F``. Nothing is prepended to the record: the leading blank a
    list-directed record famously starts with is the first field's own
    padding, and adding one as well put every record a column out.

    Percent formatting throughout, deliberately: ``%`` is the spelling whose
    width, precision and sign rules match the Fortran edit descriptors this
    is emulating, and restating them in ``format`` would be a re-derivation
    of something already validated against real output.
    """
    out = ""
    after_character = False
    for it in _f_io_values(items):
        if isinstance(it, str):
            # No separator between two adjacent character items (DELIM is
            # NONE): CISM's ``write(iulog,*) trim(field_string), ': i, j,
            # rank =', ...`` is the one run of text ``usrf (m): i, j, ...``.
            out += it if after_character else " " + it
            after_character = True
            continue
        after_character = False
        if isinstance(it, (bool, np.bool_)):
            out += " T" if it else " F"
        elif isinstance(it, (int, np.integer)):
            out += "%12d" % int(it)  # noqa: UP031
        else:
            out += _f_list_real(float(it))
    return out


def _f_list_real(v: float) -> str:
    """One ``real(8)`` of a list-directed record.

    The F form is right-justified in 21 columns with five blanks after it;
    the E form is right-justified in 26. How many decimals the F form carries
    is decided by the digits before the point -- seventeen significant
    figures in all -- and zero has one such digit, which is why ``0.0`` comes
    out with sixteen decimals where ``0.5`` has seventeen.
    """
    av = abs(v)
    if v == 0.0 or (0.1 <= av < 1e17):
        int_digits = 1 if v == 0.0 else (0 if av < 1.0 else len(str(int(av))))
        return ("%.*f" % (17 - int_digits, v)).rjust(21) + " " * 5  # noqa: UP031
    mant, ex = ("%.16E" % v).split("E")  # noqa: UP031
    return ("%sE%+04d" % (mant, int(ex))).rjust(26)  # noqa: UP031


_FMT_TOKEN = _re.compile(
    r"\s*(?:(?P<rep>\d+)?\s*(?P<ed>I\d+(?:\.\d+)?|F\d+\.\d+"
    r"|E[SN]?\d+\.\d+(?:E\d+)?|G\d+\.\d+|A(?:\d+)?|L\d+|\d*X|/"
    r"|'[^']*'|\"[^\"]*\"))\s*,?",
    _re.I,
)


def _f_fmt_records(fmt: str, values: list[Any]) -> list[str]:
    """The records one formatted transfer writes, for the edit descriptors
    the corpus uses: ``Iw[.m]``, ``Fw.d``, ``Ew.d`` / ``ESw.d``, ``Gw.d``,
    ``A[w]``, ``Lw``, ``nX``, ``/``, literals, repeat counts. Fortran field
    semantics: right-justified, asterisks on overflow, ``Iw.m`` zero-filled
    to ``m`` digits, ``E`` as ``0.dddE+ee``.

    A *list* because a format shorter than its item list does not truncate:
    Fortran reverts to the start of the format and, in doing so, ends the
    record and begins another. ``write(u, '(3a1)') achar(pixel)`` on a
    four-component pixel writes two records, and a translation that wrote one
    would be a file the source never produced. ``/`` ends a record the same
    way.
    """
    body = fmt.strip()
    if body.startswith("(") and body.endswith(")"):
        body = body[1:-1]
    records: list[str] = []
    out: list[str] = []
    pos = 0
    while True:
        if pos >= len(body):
            if not values:
                break
            if not body:
                raise ValueError(f"_f_fmt_write: format {fmt!r} has no edit descriptor")
            records.append("".join(out))  # format reversion ends the record
            out, pos = [], 0
            continue
        m = _FMT_TOKEN.match(body, pos)
        if not m or m.end() == pos:
            raise ValueError(f"_f_fmt_write: cannot parse {fmt!r}")
        pos = m.end()
        rep = int(m.group("rep")) if m.group("rep") else 1
        ed = m.group("ed")
        for _ in range(rep):
            u = ed.upper()
            if u.startswith(("'", '"')):
                out.append(ed[1:-1])
            elif u.endswith("X"):
                out.append(" " * (int(u[:-1]) if u[:-1] else 1))
            elif u == "/":
                records.append("".join(out))
                out = []
            else:
                if not values:
                    # A data edit descriptor with no value left: the transfer
                    # ends here, and whatever the format has after it is not
                    # written.
                    records.append("".join(out))
                    return records
                out.append(_fmt_one(u, values.pop(0)))
    records.append("".join(out))
    return records


def _f_fmt_write(fmt: str, *vals: Any) -> str:
    """Formatted internal WRITE (#16): every record the format produces, the
    record terminators between them spelled ``\n`` the way an internal write
    to a character array would hold them."""
    return "\n".join(_f_fmt_records(fmt, _f_io_values(vals)))


def _fmt_one(u: str, v: Any) -> str:
    def fit(s: str, w: int) -> str:
        # ``w = 0`` asks for the shortest field the value fits in -- what
        # ``(i0)`` and ``(f0.6)`` are written for; the value never overflows
        # a width it chooses itself.
        if w == 0:
            return s
        return s.rjust(w) if len(s) <= w else "*" * w

    if u[0] == "I":
        width, _, minimum = u[1:].partition(".")
        iv = int(v)
        digits = str(abs(iv))
        if minimum:
            digits = digits.rjust(int(minimum), "0")
        return fit(("-" if iv < 0 else "") + digits, int(width))
    if u[0] == "F":
        width, decimals = u[1:].split(".")
        s = f"{float(v):.{int(decimals)}f}"
        if s.startswith("0.") and len(s) > int(width):
            s = s[1:]
        elif s.startswith("-0.") and len(s) > int(width):
            s = "-" + s[2:]
        return fit(s, int(width))
    if u[0] == "E":
        sci = u.startswith("ES")
        spec = u[2:] if u.startswith(("ES", "EN")) else u[1:]
        wd, _, ee = spec.partition("E")
        w, d = (int(x) for x in wd.split("."))
        ew = int(ee) if ee else 2
        x = float(v)
        if x == 0.0:
            mant, exp = f"{0.0:.{d}f}", 0
        else:
            # The digits are the value's own, correctly rounded (what the
            # compiled WRITE prints): Python's ``e`` conversion of the
            # double. Dividing by ``10.0**exp`` first rounds twice --
            # ``E24.17`` of 30.0 came out ``0.29999999999999999E+02``.
            sig = d + 1 if sci else d
            head, _, tail = f"{abs(x):.{max(sig - 1, 0)}e}".partition("e")
            figures = head.replace(".", "")[: max(sig, 1)]
            exp = int(tail) if sci else int(tail) + 1
            body = f"{figures[0]}.{figures[1:]}" if sci else f"0.{figures[:d]}"
            mant = ("-" if x < 0 else "") + body
        s = f"{mant}E{'+' if exp >= 0 else '-'}{abs(exp):0{ew}d}"
        return fit(s, w)
    if u[0] == "G":
        width, decimals = u[1:].split(".")
        return fit(f"{float(v):.{int(decimals)}g}", int(width))
    if u[0] == "A":
        s = str(v)
        if len(u) > 1:
            w = int(u[1:])
            return s[:w] if len(s) >= w else s.rjust(w)
        return s
    if u[0] == "L":
        return fit("T" if bool(v) else "F", int(u[1:]))
    raise ValueError(f"_f_fmt_write: descriptor {u}")


def _f_reshape(source: Any, shape: Any, pad: Any = None, order: Any = None) -> Any:
    """Fortran RESHAPE (F2018 16.9.163), where ``np.reshape`` is not it.

    The result takes the source's elements in array element order --
    column-major -- and only as many as it has room for: a source larger
    than ``PRODUCT(SHAPE)`` is legal, and ``np.reshape`` raises on it. A
    shorter one is filled out with copies of PAD, taken in its own array
    element order and repeated as often as needed. ORDER permutes the
    subscripts the elements are laid down along: ``order=[2, 1]`` varies
    the second subscript fastest, so a 2-by-3 result is filled row by row.
    """
    extents = [int(e) for e in np.ravel(shape)]
    size = math.prod(extents)
    flat = np.ravel(source, order="F")
    if flat.size < size:
        if pad is None or np.size(pad) == 0:
            raise ValueError(f"RESHAPE: {flat.size} source elements for {size}, and no PAD")
        padding = np.resize(np.ravel(pad, order="F"), size - flat.size)
        flat = np.concatenate([flat, padding])
    flat = flat[:size]
    if order is None:
        return np.reshape(flat, extents, order="F")
    axes = [int(o) - 1 for o in np.ravel(order)]
    laid = np.reshape(flat, [extents[a] for a in axes], order="F")
    return np.asfortranarray(np.transpose(laid, np.argsort(axes)))


def _f_pack(array: Any, mask: Any, vector: Any = None) -> Any:
    """Fortran PACK (F2018 16.9.145): the elements MASK selects, in array
    element order -- column-major, where boolean indexing walks a rank-2
    array by rows -- and, given VECTOR, a result as long as VECTOR whose
    tail past the packed elements is VECTOR's own. A scalar MASK selects
    every element or none."""
    values = np.asarray(array)
    chosen = np.ravel(np.broadcast_to(mask, values.shape), order="F")
    packed = np.ravel(values, order="F")[chosen]
    if vector is None:
        return packed
    result = np.array(np.ravel(vector, order="F"), dtype=values.dtype)
    result[: packed.size] = packed
    return result


def _f_loc(array: Any, extremum: str, mask: Any = None, dim: Any = None) -> Any:
    """Fortran MAXLOC/MINLOC of a whole array: the 1-based subscripts of the
    first maximum (minimum) in array element order -- column-major, where
    ``np.argmax`` breaks a rank-2 tie by rows -- among the elements MASK
    selects; zeros when it selects none or the array is empty.

    A NaN is no element's extremum: ``np.argmax`` answers the first NaN it
    meets, where gfortran skips them and answers the first number that is
    the extremum -- ``maxloc([NaN, 2, 7, 7])`` is 3, not 1 -- and answers
    the first selected element only when every selected one is a NaN. With
    DIM, the same search along each line of that axis."""
    values = np.asarray(array)
    if dim is not None:
        axis = int(dim) - 1
        if mask is not None:
            lines = np.moveaxis(values, axis, -1)
            chosen = np.moveaxis(np.broadcast_to(mask, values.shape), axis, -1)
            out = np.zeros(lines.shape[:-1], dtype=np.int64)
            for at in np.ndindex(*out.shape):
                out[at] = _f_loc(lines[at], extremum, chosen[at])[0]
            return out[()]
        if values.ndim == 1:
            return _f_loc(values, extremum)[0]
        if values.size == 0:
            return np.zeros(np.delete(values.shape, axis), dtype=np.int64)
        return np.apply_along_axis(lambda line: _f_loc(line, extremum)[0], axis, values)
    chosen = np.ones(values.shape, dtype=bool) if mask is None else mask
    where = np.flatnonzero(np.ravel(np.broadcast_to(chosen, values.shape), order="F"))
    if where.size == 0:
        return np.zeros(values.ndim, dtype=np.int64)
    picked = np.ravel(values, order="F")[where]
    numbers = ~np.isnan(picked) if picked.dtype.kind == "f" else None
    if numbers is not None and numbers.any() and not numbers.all():
        where, picked = where[numbers], picked[numbers]
    first = np.argmax(picked) if extremum == "max" else np.argmin(picked)
    return np.array(np.unravel_index(where[first], values.shape, order="F")) + 1


def _f_unpack(vector: Any, mask: Any, field: Any) -> Any:
    """Fortran UNPACK: scatter vector elements into field where mask is True."""
    result = field.copy()
    result[mask] = vector[: np.count_nonzero(mask)]
    return result


def _f_eoshift(array: Any, shift: Any, axis: Any = 0, boundary: Any = None) -> Any:
    """Fortran EOSHIFT: shift, no wrap-around, and fill the vacated end with
    BOUNDARY -- a scalar, or for rank > 1 an array of one value per line
    along ``axis`` -- or with zero when it is absent. A shift longer than
    the axis vacates all of it."""
    result = np.zeros_like(array)
    if boundary is not None:
        result[...] = np.expand_dims(boundary, axis) if np.ndim(boundary) else boundary
    n = array.shape[axis]
    s = max(-n, min(n, int(shift)))
    if s > 0:
        slc_src = [slice(None)] * array.ndim
        slc_dst = [slice(None)] * array.ndim
        slc_src[axis] = slice(s, None)
        slc_dst[axis] = slice(None, n - s)
        result[tuple(slc_dst)] = array[tuple(slc_src)]
    elif s < 0:
        slc_src = [slice(None)] * array.ndim
        slc_dst = [slice(None)] * array.ndim
        slc_src[axis] = slice(None, s)
        slc_dst[axis] = slice(-s, None)
        result[tuple(slc_dst)] = array[tuple(slc_src)]
    else:
        result[...] = array
    return result


def _f_index(string: str, substring: str) -> int:
    """Fortran INDEX: 1-based position, 0 if not found."""
    p = string.find(substring)
    return p + 1 if p >= 0 else 0


def _model_dtype(x: Any, declared: Any = None) -> Any:
    """The numeric kind an inquiry answers about: the dtype of a NumPy scalar
    or array, float64 for a Python float (the translation's default real),
    int32 for a Python int (its default integer).

    ``declared`` is the kind as the declaration gives it, which the emitter
    passes where it knows it: the Python type of ``x`` is not the kind -- an
    ``integer(8)`` holds a Python int, and so does a ``real(8)`` assigned
    ``0`` (FNP-D0008, FNP-D0039)."""
    if declared is not None:
        return np.dtype(declared)
    dtype = getattr(x, "dtype", None)
    if dtype is not None:
        return dtype
    if isinstance(x, (bool, np.bool_)):
        return np.dtype(np.int32)
    return np.dtype(np.int32) if isinstance(x, int) else np.dtype(np.float64)


def _f_huge(x: Any, dtype: Any = None) -> Any:
    """Fortran HUGE: largest representable value of same type."""
    dtype = _model_dtype(x, dtype)
    if np.issubdtype(dtype, np.integer):
        return np.iinfo(dtype).max
    return np.finfo(dtype).max


def _f_tiny(x: Any, dtype: Any = None) -> Any:
    """Fortran TINY: smallest positive normalized value."""
    return np.finfo(_model_dtype(x, dtype)).tiny


def _f_epsilon(x: Any, dtype: Any = None) -> Any:
    """Fortran EPSILON: smallest difference from 1.0 of same type."""
    return np.finfo(_model_dtype(x, dtype)).eps


def _f_digits(x: Any, dtype: Any = None) -> int:
    """Fortran DIGITS: significand bits of a real kind (53 double, 24
    single), value bits of an integer kind (31, 63). ``two**(-digits(one))``
    is how SLATEC's d1mach spells the machine epsilon."""
    dtype = _model_dtype(x, dtype)
    if np.issubdtype(dtype, np.integer):
        return int(np.iinfo(dtype).bits) - 1
    return int(np.finfo(dtype).nmant) + 1


def _f_maxexponent(x: Any, dtype: Any = None) -> int:
    """Fortran MAXEXPONENT: 1024 for double, 128 for single."""
    return int(np.finfo(_model_dtype(x, dtype)).maxexp)


def _f_minexponent(x: Any, dtype: Any = None) -> int:
    """Fortran MINEXPONENT: -1021 for double, -125 for single."""
    return int(np.finfo(_model_dtype(x, dtype)).minexp) + 1


def _f_range(x: Any, dtype: Any = None) -> int:
    """Fortran RANGE: the decimal exponent range, 307 for double, 37 for
    single, 9 for a 32-bit integer, 18 for a 64-bit one."""
    dtype = _model_dtype(x, dtype)
    if np.issubdtype(dtype, np.integer):
        return len(str(int(np.iinfo(dtype).max))) - 1
    return int(-np.log10(float(np.finfo(dtype).tiny)))


def _f_modulo(a: Any, p: Any) -> Any:
    """Fortran MODULO(a,p): result has sign of p (floored). Python % semantics."""
    return a % p


def _int_bits(*vals: Any) -> int | None:
    """The widest integer KIND among the operands, in bits, or ``None`` when
    none carries a dtype -- a bare literal -- in which case the operation
    stays unbounded, as it always was.

    Fortran's bit intrinsics work on the operand's KIND, 32- or 64-bit two's
    complement; a Python int is unbounded and keeps bits Fortran drops, which
    put ``mt19937_64`` wrong past its first tempering step (#15)."""
    width = None
    for v in vals:
        dt = getattr(v, "dtype", None)
        if dt is not None and np.issubdtype(dt, np.integer):
            b = dt.itemsize * 8
            width = b if width is None else max(width, b)
    return width


def _wrap_signed(v: Any, bits: int | None) -> Any:
    if bits is None:
        return int(v)
    v = int(v) & ((1 << bits) - 1)
    if v >= (1 << (bits - 1)):
        v -= 1 << bits
    return v


def _bit_dtype(bits: int | None, *vals: Any) -> Any:
    """The integer dtype an elemental bit intrinsic works in: the declared
    KIND's (``bits=``), else the widest integer operand's, else default
    INTEGER (32 bits)."""
    width = bits or _int_bits(*vals) or 32
    return np.dtype(f"int{width}")


def _bit_elemental(op: Any, a: Any, b: Any, bits: int | None) -> Any:
    """IAND/IOR/IEOR with an array operand (``where (h > 0) mask =
    ior(mask, 1)``, CISM's glide_set_mask): elemental, element by element
    in the operands' KIND, two's complement as the Fortran's. A scalar
    operand is broadcast in that KIND."""
    dt = _bit_dtype(bits, a, b)
    return op(np.asarray(a).astype(dt), np.asarray(b).astype(dt))


def _f_iand(a: Any, b: Any, bits: int | None = None) -> Any:
    if (isinstance(a, np.ndarray) and a.ndim) or (isinstance(b, np.ndarray) and b.ndim):
        return _bit_elemental(np.bitwise_and, a, b, bits)
    bits = bits or _int_bits(a, b)
    m = (1 << bits) - 1 if bits is not None else -1
    return _wrap_signed((int(a) & m) & (int(b) & m), bits)


def _f_ior(a: Any, b: Any, bits: int | None = None) -> Any:
    if (isinstance(a, np.ndarray) and a.ndim) or (isinstance(b, np.ndarray) and b.ndim):
        return _bit_elemental(np.bitwise_or, a, b, bits)
    bits = bits or _int_bits(a, b)
    m = (1 << bits) - 1 if bits is not None else -1
    return _wrap_signed((int(a) & m) | (int(b) & m), bits)


def _f_ieor(a: Any, b: Any, bits: int | None = None) -> Any:
    if (isinstance(a, np.ndarray) and a.ndim) or (isinstance(b, np.ndarray) and b.ndim):
        return _bit_elemental(np.bitwise_xor, a, b, bits)
    bits = bits or _int_bits(a, b)
    m = (1 << bits) - 1 if bits is not None else -1
    return _wrap_signed((int(a) & m) ^ (int(b) & m), bits)


def _f_ishft(i: Any, shift: Any, bits: int | None = None) -> Any:
    """Fortran ISHFT: a LOGICAL shift (zero-fill), positive = left, negative
    = right, within the operand's bit width (#15): its dtype's, or the
    declared KIND's the emitter passes (``bits=``) for a Python int.
    Elemental over an array operand: the unsigned view of each element
    shifted, a shift of the width or more giving 0."""
    if (isinstance(i, np.ndarray) and i.ndim) or (isinstance(shift, np.ndarray) and shift.ndim):
        dt = _bit_dtype(bits, i)
        width = dt.itemsize * 8
        u = np.asarray(i).astype(dt).view(np.dtype(f"uint{width}"))
        s: Any = np.asarray(shift).astype(np.int64)
        u, s = np.broadcast_arrays(u, s)
        k = np.minimum(np.abs(s), width - 1).astype(u.dtype)
        shifted = np.where(s >= 0, u << k, u >> k)
        return np.where(np.abs(s) >= width, 0, shifted).astype(u.dtype).view(dt)
    s = int(shift)
    bits = bits or _int_bits(i)
    v = int(i)
    if bits is not None:
        v &= (1 << bits) - 1  # the unsigned view, for a logical shift
    r = (v << s) if s >= 0 else (v >> (-s))
    return _wrap_signed(r, bits)


def _f_scan(string: str, set_chars: str) -> int:
    """Fortran SCAN: 1-based index of first char in set, 0 if none."""
    for i, c in enumerate(string):
        if c in set_chars:
            return i + 1
    return 0


_F_KINDS = {
    "int32": 4,
    "int64": 8,
    "float32": 4,
    "float64": 8,
    "complex64": 4,
    "complex128": 8,
    "bool": 4,
    "str": 1,
}
"""gfortran's kind numbers: the byte width, of a complex's parts."""


def _f_kind(x: Any, dtype: Any = None) -> Any:
    """Fortran KIND: of an array, its elements' kind (``kind(iquanta2ilevel)``
    of a default INTEGER array is 4, not 1), which numpy's dtype carries; the
    declared ``dtype``'s where the emitter passes it (``real(4)`` is 4
    whatever float holds it, FNP-D0007)."""
    if dtype is not None:
        return _F_KINDS[str(dtype)]
    if isinstance(x, np.ndarray) and x.dtype.kind in "biufc":
        if x.dtype.kind == "b":
            return 4  # a LOGICAL is held as numpy bool; its kind is the default's
        return x.dtype.itemsize // (2 if x.dtype.kind == "c" else 1)
    if isinstance(x, (float, np.floating)):
        return 8
    if isinstance(x, (int, np.integer)):
        return 4
    return 1


def _f_bit_size(x: Any, dtype: Any) -> Any:
    """Fortran BIT_SIZE of the declared integer kind: 32, 64."""
    return int(np.iinfo(dtype).bits)


def _f_precision(x: Any, dtype: Any = None) -> Any:
    """Fortran PRECISION: decimal digits of a real kind, 15 double, 6 single."""
    return int(np.finfo(_model_dtype(x, dtype)).precision)


def _f_radix(x: Any) -> Any:
    """Fortran RADIX: the base of the model number system, 2 for every
    integer and IEEE real kind numpy has. A Python int, as RADIX is a
    default integer: ``base**l`` then stays exact where an int32 would
    wrap, and it widens to float64 the moment it meets one."""
    return 2


def _f_transfer(source: Any, mold: Any) -> Any:
    """Fortran TRANSFER: reinterpret bit pattern."""
    src = np.array(source)
    viewed = src.view(np.array(mold).dtype)
    if hasattr(mold, "__len__"):
        return viewed.reshape(np.shape(mold))
    return viewed.flat[0]


def _f_is_iostat_end(stat: int) -> bool:
    return stat < 0


def _f_lbound(arr: Any, dim: Any = None, lower: Any = None) -> Any:
    """Fortran LBOUND: the lower bound of each axis, or of axis ``dim``.

    ``lower`` is the declared (or allocated) lower bound of every axis, as
    the emitter shifts subscripts by; absent, every axis is based at one,
    which is what an array expression, a section and an undeclared-bound
    array are. An axis of zero extent answers 1 whatever it was declared
    with (F2018 16.9.109)."""
    shape = np.shape(arr)
    lows = [1] * len(shape) if lower is None else [int(b) for b in lower]
    lows = [low if extent else 1 for low, extent in zip(lows, shape, strict=False)]
    if dim is not None:
        return lows[int(dim) - 1]
    return np.array(lows, dtype=np.int32)


def _f_ubound(arr: Any, dim: Any = None, lower: Any = None) -> Any:
    """Fortran UBOUND: the lower bound plus the extent, less one, per axis
    or along ``dim`` -- the extent itself only on an axis based at one. An
    axis of zero extent answers 0 (F2018 16.9.196)."""
    shape = np.shape(arr)
    lows = [1] * len(shape) if lower is None else [int(b) for b in lower]
    highs = [low + extent - 1 if extent else 0 for low, extent in zip(lows, shape, strict=False)]
    if dim is not None:
        return highs[int(dim) - 1]
    return np.array(highs, dtype=np.int32)


def _f_component_lb(holder: Any, name: str, axis: int) -> int:
    """The lower bound of ``holder``'s allocatable component ``name`` along
    ``axis`` (from 1): the bounds its ALLOCATE -- or the recording the
    object was built from -- gave it, 1 where the object carries none. An
    allocatable component keeps its bounds; a NumPy array has none, so the
    object holds them beside the component (``_f_set_component_lb``)."""
    bounds = getattr(holder, "_f_lb", None)
    if not bounds or name not in bounds:
        return 1
    return int(bounds[name][axis - 1])


def _f_records(records: Any) -> Any:
    """An array of records as an array, whatever its Python spelling: a
    NumPy object array as it is, a list of records as a rank-1 object array
    (to be subscripted like one)."""
    if isinstance(records, np.ndarray):
        return records
    made = np.empty((len(records),), dtype=object)
    for k, record in enumerate(records):
        made[k] = record
    return made


def _f_record_parts(section: Any, part: Any) -> Any:
    """``a(:)%c``, ``a(i:j)%c%d``: the component ``part`` reads of each record
    of a section of an array of records, as an array of the section's shape
    (array element order), each value as the record holds it -- the array
    gfortran makes of the reference, as a value or a vector subscript."""
    shape = np.shape(section)
    # element by element through the section's own indexing: a ``_Records``
    # array builds a record the first time it is read
    values = [
        part(section[np.unravel_index(k, shape, order="F")]) for k in range(int(np.prod(shape)))
    ]
    made = np.array(values) if values else np.zeros((0,), dtype=np.int32)
    return made.reshape(shape, order="F")


def _f_set_record_parts(section: Any, path: str, value: Any) -> None:
    """``a(:)%c = value``, ``a(i:j, :)%c%d = value``: the component ``path``
    (dotted) of each record of a section of an array of records defined, in
    array element order: a scalar ``value`` given to every record, an array
    (the section's shape) element by element."""
    shape = np.shape(section)
    names = path.split(".")
    values = None if np.ndim(value) == 0 else np.asarray(value)
    if values is not None and values.shape != shape:
        raise ValueError(f"a value of shape {values.shape} for a section of shape {shape}")
    for k in range(int(np.prod(shape))):
        at = np.unravel_index(k, shape, order="F")
        record = section[at]
        for name in names[:-1]:
            record = getattr(record, name)
        setattr(record, names[-1], value if values is None else values[at])


def _f_remap(target: Any, shape: Any) -> Any:
    """``p(l1:u1, l2:u2, ...) => target``: the first elements of ``target``
    in array element order, in ``shape``, as a view -- a write through the
    pointer is a write of the target. Fortran asks the target be simply
    contiguous or of rank one; a target no view of that shape spells fails
    by name rather than handing over a copy."""
    shape = tuple(max(int(n), 0) for n in shape)
    count = int(np.prod(shape)) if shape else 1
    head = target[:count] if np.ndim(target) == 1 else np.reshape(target, (-1,), order="F")[:count]
    made = np.reshape(head, shape, order="F")
    if count and not np.shares_memory(made, target):
        raise ValueError("a pointer remapped over a target no view of the new shape spells")
    return made


def _f_set_component_lb(holder: Any, name: str, lower: Any) -> None:
    """Record the lower bounds ``lower`` (one per axis) of ``holder``'s
    component ``name``, as an ALLOCATE of it states them."""
    bounds = dict(getattr(holder, "_f_lb", None) or {})
    bounds[name] = tuple(int(b) for b in lower)
    holder._f_lb = bounds


_F_STATE_LB: dict[str, tuple[int, ...]] = {}
"""``module.name`` -> the lower bounds the executed ALLOCATE gave a module
allocatable whose ALLOCATEs start it from different bases."""


def _f_set_state_lb(key: str, lower: Any) -> None:
    """Keep the bounds an ALLOCATE of a run-bounded module allocatable gave."""
    _F_STATE_LB[key] = tuple(int(b) for b in lower)


def _f_state_lb(key: str, axis: int) -> int:
    """The lower bound along ``axis`` (from 1) of the module allocatable
    ``key``, as its executed ALLOCATE set it. One held with no bounds beside
    it (set from outside the module, a recording) has bounds nobody stated:
    refused, not indexed from one."""
    bounds = _F_STATE_LB.get(key)
    if bounds is None:
        raise RuntimeError(
            f"lower bound of {key} unknown: it is allocated from different bases on "
            "different paths, and no ALLOCATE of this module set the one it holds"
        )
    return int(bounds[axis - 1])


def _f_c_loc(x: Any) -> Any:
    return id(x)


def _f_dim(x: Any, y: Any) -> Any:
    """Fortran DIM(x,y) = max(x-y, 0)."""
    return max(x - y, 0)


def _f_mvbits(from_val: Any, frompos: Any, length: Any, to_val: Any, topos: Any) -> Any:
    """Fortran MVBITS: copy bits. Returns modified to_val."""
    mask = (1 << length) - 1
    bits = (int(from_val) >> int(frompos)) & mask
    to_int = int(to_val)
    to_int &= ~(mask << int(topos))
    to_int |= bits << int(topos)
    return type(to_val)(to_int)


def _f_verf(x: Any) -> Any:
    from scipy.special import erf as _sp_erf

    return _sp_erf(x)


def _f_verfc(x: Any) -> Any:
    from scipy.special import erfc as _sp_erfc

    return _sp_erfc(x)


def _f_velementwise(scalar: Any, x: Any) -> Any:
    """``scalar`` applied to every element of ``x``, through libm: the
    strict-libm path for the transcendental intrinsics whose NumPy ufunc is
    an ULP off glibc, as ``_f_vexp`` is for ``exp``."""
    return np.array([scalar(v) for v in np.ravel(x)]).reshape(np.shape(x))


def _f_vsinh(x: Any) -> Any:
    return _f_velementwise(math.sinh, x) if _LIBM_STRICT else np.sinh(x)


def _f_vcosh(x: Any) -> Any:
    return _f_velementwise(math.cosh, x) if _LIBM_STRICT else np.cosh(x)


def _f_vasinh(x: Any) -> Any:
    return _f_velementwise(math.asinh, x) if _LIBM_STRICT else np.arcsinh(x)


def _f_vacosh(x: Any) -> Any:
    return _f_velementwise(math.acosh, x) if _LIBM_STRICT else np.arccosh(x)


def _f_vatanh(x: Any) -> Any:
    return _f_velementwise(math.atanh, x) if _LIBM_STRICT else np.arctanh(x)


def _f_libm_or_nan(scalar: Any) -> Any:
    """``scalar`` as libm answers outside its domain: a NaN, where Python's
    ``math`` raises (``asin(2.0)``)."""

    def call(v: Any) -> Any:
        try:
            return scalar(v)
        except ValueError:
            return float("nan")

    return call


def _f_vatan(x: Any) -> Any:
    """ATAN of an array: libm's ``atan`` per element, as the Fortran calls it
    (CVMix's Bryan-Lewis profile, ``atan(bl3*(zw - bl4))``)."""
    return _f_velementwise(math.atan, x) if _LIBM_STRICT else np.arctan(x)


def _f_vasin(x: Any) -> Any:
    return _f_velementwise(_f_libm_or_nan(math.asin), x) if _LIBM_STRICT else np.arcsin(x)


def _f_vacos(x: Any) -> Any:
    return _f_velementwise(_f_libm_or_nan(math.acos), x) if _LIBM_STRICT else np.arccos(x)


def _f_vtan(x: Any) -> Any:
    return _f_velementwise(_f_libm_or_nan(math.tan), x) if _LIBM_STRICT else np.tan(x)


def _f_vatan2(y: Any, x: Any) -> Any:
    """ATAN2 with an array argument, the other broadcast against it."""
    if _LIBM_STRICT:
        bc = np.broadcast(y, x)
        return np.array([math.atan2(a, b) for a, b in bc]).reshape(bc.shape)
    return np.arctan2(y, x)


def _f_vnint(x: Any, kind: Any = None) -> Any:
    """NINT of an array: ``_f_nint`` element by element -- the low 32 bits
    of the 64-bit ``lround`` for the default kind, as gfortran computes it,
    where ``astype(np.int32)`` of the rounded value answered INT32_MIN past
    the int32 range and on a NaN."""
    a = np.asarray(x)
    if a.dtype.kind in "iub":
        return a.astype(np.int64 if int(kind or 4) == 8 else np.int32)
    return _f_nint(a, kind)


def _f_vint(x: Any, kind: Any = None) -> Any:
    """INT of an array: ``_f_int`` per element (truncation, and the most
    negative integer of the kind for NaN and overflow, as the hardware's)."""
    a = np.asarray(x)
    dtype = np.int64 if int(kind or 4) == 8 else np.int32
    return np.array([_f_int(v, kind) for v in np.ravel(a)], dtype=dtype).reshape(a.shape)


def _f_vmod(a: Any, p: Any) -> Any:
    """MOD with an array argument: the remainder of truncated division, sign
    of ``a`` -- C ``fmod``, which gfortran calls for a real MOD, exact."""
    return np.fmod(a, p)


def _f_vdim(x: Any, y: Any) -> Any:
    """DIM with an array argument: ``x - y`` where ``x > y``, else zero."""
    difference = np.subtract(x, y)
    return np.where(np.greater(x, y), difference, np.zeros_like(difference))


def _f_vgamma(x: Any) -> Any:
    return _f_velementwise(math.gamma, x)


def _f_vlgamma(x: Any) -> Any:
    return _f_velementwise(math.lgamma, x)


def _f_bessel_j0(x: Any) -> Any:
    from scipy.special import j0 as _sp_j0

    return _sp_j0(x)


def _f_bessel_j1(x: Any) -> Any:
    from scipy.special import j1 as _sp_j1

    return _sp_j1(x)


def _f_bessel_y0(x: Any) -> Any:
    from scipy.special import y0 as _sp_y0

    return _sp_y0(x)


def _f_bessel_y1(x: Any) -> Any:
    from scipy.special import y1 as _sp_y1

    return _sp_y1(x)


def _f_bessel_jn(n: Any, x: Any) -> Any:
    from scipy.special import jv as _sp_jv

    return _sp_jv(n, x)


def _f_bessel_yn(n: Any, x: Any) -> Any:
    from scipy.special import yv as _sp_yv

    return _sp_yv(n, x)


class _FIntrinsicModule:
    """The public names of one Fortran intrinsic module, as a namespace.

    ``USE ISO_FORTRAN_ENV`` names a module the standard (or the compiler)
    provides rather than one sitting in the tree, so there is no companion to
    translate and nothing to import. Binding such a USE the way an ordinary
    one is bound emits ``import iso_fortran_env_numpy``, a module that can
    never exist, and the translated file fails at import before any number is
    wrong. The emitter binds it to one of the objects below instead, and
    because they are part of this runtime they are already in the generated
    file -- no import line is emitted for them at all.
    """

    def __init__(self, **names: Any) -> None:
        self.__dict__.update(names)


def _f_ieee_value(x: Any, cls: Any) -> Any:
    """``IEEE_VALUE(X, CLASS)``: the class constants are spelled as themselves."""
    return {
        "ieee_positive_inf": np.inf,
        "ieee_negative_inf": -np.inf,
        "ieee_quiet_nan": np.nan,
        "ieee_signaling_nan": np.nan,
        "ieee_positive_zero": 0.0,
        "ieee_negative_zero": -0.0,
    }[cls]


# The named constants of these modules are kind *numbers* -- ``real64`` is 8,
# not a dtype -- because that is what the source reads when it compares one
# (``if (kind(x) /= real64)``). The frontend has a table of its own mapping the
# same names to dtypes for a declaration; the two are different questions.
_iso_fortran_env = _FIntrinsicModule(
    int8=np.int32(1),
    int16=np.int32(2),
    int32=np.int32(4),
    int64=np.int32(8),
    real32=np.int32(4),
    real64=np.int32(8),
    real128=np.int32(16),
    input_unit=np.int32(5),
    output_unit=np.int32(6),
    error_unit=np.int32(0),
    iostat_end=np.int32(-1),
    iostat_eor=np.int32(-2),
    numeric_storage_size=np.int32(32),
    character_storage_size=np.int32(8),
    file_storage_size=np.int32(8),
)

# ``c_null_char`` and ``c_new_line`` are the characters, not the two-character
# escapes that spell them in source: ``C_NULL_CHAR`` is ``ACHAR(0)``, and a
# string terminated with a literal backslash-zero is not terminated at all.
_iso_c_binding = _FIntrinsicModule(
    c_int=np.int32(4),
    c_short=np.int32(2),
    c_long=np.int32(8),
    c_long_long=np.int32(8),
    c_size_t=np.int32(8),
    c_int8_t=np.int32(1),
    c_int16_t=np.int32(2),
    c_int32_t=np.int32(4),
    c_int64_t=np.int32(8),
    c_float=np.int32(4),
    c_double=np.int32(8),
    c_long_double=np.int32(16),
    c_float_complex=np.int32(4),
    c_double_complex=np.int32(8),
    c_bool=np.int32(1),
    c_char=np.int32(1),
    c_null_char=chr(0),
    c_new_line=chr(10),
    c_carriage_return=chr(13),
    c_horizontal_tab=chr(9),
    c_null_ptr=None,
    c_loc=_f_c_loc,
)

_ieee_arithmetic = _FIntrinsicModule(
    ieee_is_nan=np.isnan,
    ieee_is_finite=np.isfinite,
    ieee_is_negative=np.signbit,
    ieee_is_normal=lambda x: np.isfinite(x) & (x != 0.0),
    ieee_value=_f_ieee_value,
    ieee_support_datatype=lambda *_a: True,
    ieee_positive_inf="ieee_positive_inf",
    ieee_negative_inf="ieee_negative_inf",
    ieee_quiet_nan="ieee_quiet_nan",
    ieee_signaling_nan="ieee_signaling_nan",
    ieee_positive_zero="ieee_positive_zero",
    ieee_negative_zero="ieee_negative_zero",
)

_ieee_exceptions = _FIntrinsicModule()
_ieee_features = _FIntrinsicModule()

# The translated module is serial, so the OpenMP enquiries answer as the
# runtime library does outside a parallel region. A translation that reported
# more than one thread would be describing a program that is not running.
_omp_lib = _FIntrinsicModule(
    omp_get_num_threads=lambda: np.int32(1),
    omp_get_max_threads=lambda: np.int32(1),
    omp_get_thread_num=lambda: np.int32(0),
    omp_get_num_procs=lambda: np.int32(1),
    omp_in_parallel=lambda: False,
    omp_get_wtime=lambda: 0.0,
)
_omp_lib_kinds = _FIntrinsicModule()
_openacc = _FIntrinsicModule(acc_get_num_devices=lambda *_a: np.int32(0))


# -- external files ----------------------------------------------------------
#
# The I/O statements that write a variable -- READ, INQUIRE, OPEN's NEWUNIT=
# and IOSTAT= -- are translated rather than stubbed, because a stub drops
# those writes silently and leaves the variable at whatever it held. So is a
# WRITE to a unit the translation itself connected to a file, because for a
# subprogram whose only product is that file the stub leaves nothing at all.
# That needs a unit table, and the table needs a file position Fortran would
# recognise: between records after every advancing statement, inside one
# after a non-advancing transfer.
#
# Formatted sequential and stream access. Direct access, unformatted
# sequential records and namelists are refused by the emitter rather than
# approximated here.

_F_UNITS: dict[int, Any] = {}
"""Connected unit number -> its connection. Module state, as Fortran's is."""

_F_PRECONNECTED = (0, 5, 6)
"""stderr, stdin, stdout: connected before the program starts, so INQUIRE
reports them OPENED without anything having opened them."""


class _FConnection:
    """One connected external file, positioned the way Fortran positions one.

    ``record`` is the record the file is positioned *inside* -- what a
    non-advancing READ leaves behind. ``None`` means positioned between
    records, which is where every advancing statement leaves it. ``starts``
    is where each record read so far began, which is what BACKSPACE needs.
    """

    def __init__(self, unit: int, path: Any, handle: Any, form: str, access: str) -> None:
        self.unit = int(unit)
        self.path = path
        self.handle = handle
        self.form = form
        self.access = access
        self.record: Any = None
        self.column = 0
        self.starts: list[int] = []
        self.partial = False
        """Whether a non-advancing WRITE left the file inside a record.

        Fortran has no incomplete record: CLOSE (and the end of the program)
        terminates the one a ``advance='no'`` transfer left open, so a file
        whose last write was non-advancing still ends with a record
        terminator. ``saveppm``'s last pixel is written that way, and a
        translation that dropped the terminator would be one byte short of
        the file the source writes.
        """


_F_SERVED_KINDS = {
    "int32": "i",
    "int64": "i",
    "float64": "r",
    "float32": "f",
    "bool": "l",
    "str": "a",
}
"""Item dtype -> the letter the recorder writes a record item of that type under."""


class _FServed:
    """A unit whose records a recording supplies: the recorded-file rule.

    A record a recorded call read from a connected unit is an input of that
    call. The recorder wrote each READ's items as the run read them; the
    replay connects the unit to those records (``served``), and a READ takes
    the next one and binds its values to the items in order. That happens
    after conversion, so a formatted and an unformatted READ are served
    alike. What does not match is a refusal, never a fill: a record with
    another item count, kind or length is the candidate reading a file the
    run did not read ("recorded file out of step"). REWIND and BACKSPACE
    move nothing -- the READs after them were recorded as they happened.

    ``records`` is ``[(status, [(kind, values), ...]), ...]`` in the order
    the run read them: ``kind`` the recorder's letter (``i`` integer, ``r``
    double, ``f`` single, ``l`` logical, ``a`` character), ``values`` one per
    element. A nonzero ``status`` is the IOSTAT= the READ ended with.
    """

    served = True
    form = "served"
    access = "sequential"
    path = None
    partial = False

    def __init__(self, unit: int, records: Any) -> None:
        self.unit = int(unit)
        self.records = list(records)
        self.at = 0

    def left(self) -> int:
        """The records the run read and the candidate has not."""
        return len(self.records) - self.at

    def take(self, items: Any, strict: bool, blanks: Any) -> tuple[Any, ...]:
        where = f"unit {self.unit}"
        if self.at >= len(self.records):
            raise OSError(
                f"recorded file out of step: READ on {where} past its "
                f"{len(self.records)} recorded record(s)"
            )
        status, recorded = self.records[self.at]
        self.at += 1
        if int(status) != 0:
            if strict:
                raise EOFError(f"Fortran I/O error {int(status)} reading {where}")
            return (np.int32(int(status)), *blanks)
        if len(recorded) != len(items):
            raise OSError(
                f"recorded file out of step: record {self.at} of {where} has "
                f"{len(recorded)} item(s) where the READ lists {len(items)}"
            )
        values: list[Any] = []
        for (dtype, count, width), (kind, data) in zip(items, recorded, strict=True):
            if callable(count):
                count = count(*values)
            if _F_SERVED_KINDS.get(str(dtype)) != kind:
                raise OSError(
                    f"recorded file out of step: record {self.at} of {where} holds a "
                    f"{kind!r} item where the READ reads {dtype}"
                )
            size = 1 if count is None else int(count)
            if len(data) != size:
                raise OSError(
                    f"recorded file out of step: record {self.at} of {where} holds "
                    f"{len(data)} value(s) where the READ takes {size}"
                )
            if dtype == "str":
                if width is not None and any(len(text) != int(width) for text in data):
                    raise OSError(
                        f"recorded file out of step: record {self.at} of {where} holds "
                        f"a character value of another length than {width}"
                    )
                values.append(data[0] if count is None else np.array(data, dtype=object))
                continue
            element = _F_READ_DTYPES[str(dtype)]
            values.append(element(data[0]) if count is None else np.array(data, dtype=element))
        return (np.int32(0), *values)


def _f_serve(unit: Any, records: Any) -> Any:
    """A served connection of ``unit`` to ``records`` (``_FServed``); the
    replay puts the one object in every translated module's unit table, so
    a READ in any of them takes the next record of one file."""
    return _FServed(int(unit), records)


def _f_served(conn: Any) -> bool:
    return bool(getattr(conn, "served", False))


def _f_default_form(access: str) -> str:
    """The FORM a connection has when OPEN did not say: what the standard
    says, which is unformatted for direct and stream access and formatted
    otherwise.

    Stream is the one worth spelling out. ``open(newunit=u, file=f,
    access='stream')`` with no FORM= is how a Fortran program reads a file
    byte by byte -- gfortran reports UNFORMATTED for it -- and reading those
    bytes as text records would take a PPM's pixels for a record.
    """
    return "unformatted" if access in ("direct", "stream") else "formatted"


def _f_newunit() -> int:
    """A unit number NEWUNIT= can hand out: negative, the way gfortran's is,
    so a routine scanning 10..999 with INQUIRE never collides with one."""
    n = -10
    while n in _F_UNITS:
        n -= 1
    return n


def _f_open(
    unit: Any = None,
    file: Any = None,
    status: str = "unknown",
    access: str = "sequential",
    form: Any = None,
    position: str = "asis",
    action: str = "readwrite",
    recl: Any = None,
    strict: bool = True,
) -> tuple[Any, Any]:
    """Fortran OPEN. ``unit=None`` is NEWUNIT=. Returns ``(iostat, unit)``.

    ``strict`` is False only where the source wrote IOSTAT=: a statement
    without it aborts the program in Fortran, so this raises there.
    """
    number = _f_newunit() if unit is None else int(unit)
    st, act, acc = str(status).lower(), str(action).lower(), str(access).lower()
    shape = str(form).lower() if form is not None else _f_default_form(acc)
    path = None if file is None else str(file)
    if path is None:
        return _f_io_error(5000, "OPEN without FILE= (STATUS='SCRATCH' is refused)", strict, number)
    exists = os.path.exists(path)
    if st == "old" and not exists:
        missing = f"OPEN(STATUS='OLD') on {path!r}, which does not exist"
        return _f_io_error(2, missing, strict, number)
    if st == "new" and exists:
        return _f_io_error(17, f"OPEN(STATUS='NEW') on {path!r}, which exists", strict, number)
    if act == "read":
        mode = "r"
    elif st in ("new", "replace") or not exists:
        mode = "w+"
    else:
        mode = "r+"
    try:
        # A formatted connection is text, but Fortran's characters are bytes:
        # a program that reads a PPM header with FORM='FORMATTED' and its
        # pixels through a second connection would hit a decode error on the
        # binary tail of the very first buffered read. latin-1 is the codec
        # that maps every byte to one character, and ``newline=""`` leaves the
        # record terminators as they lie, so POS= counts what the file holds.
        handle = (
            open(path, mode + "b")
            if shape == "unformatted"
            else open(path, mode, encoding="latin-1", newline="")
        )
    except OSError as error:
        return _f_io_error(error.errno or 5000, str(error), strict, number)
    if str(position).lower() == "append":
        handle.seek(0, 2)
    _f_close(number, strict=False)
    _F_UNITS[number] = _FConnection(number, path, handle, shape, acc)
    return np.int32(0), np.int32(number)


def _f_io_error(code: int, message: str, strict: bool, unit: Any = -1) -> tuple[Any, Any]:
    if strict:
        raise OSError(f"Fortran I/O error {code}: {message}")
    return np.int32(code), np.int32(unit)


def _f_close(unit: Any, status: Any = None, strict: bool = True) -> Any:
    """Fortran CLOSE. Closing a unit nothing connected is not an error."""
    conn = _F_UNITS.get(int(unit))
    if conn is None or _f_served(conn):
        # A served unit stays the recording's for the rest of the call.
        return np.int32(0)
    _F_UNITS.pop(int(unit), None)
    if conn.partial:
        conn.handle.write("\n")
    conn.handle.close()
    if str(status).lower() == "delete" and conn.path is not None:
        try:
            os.remove(conn.path)
        except OSError as error:
            return _f_io_error(error.errno or 5000, str(error), strict)[0]
    return np.int32(0)


def _f_connection(unit: Any, strict: bool) -> Any:
    conn = _F_UNITS.get(int(unit))
    if conn is None and strict:
        raise OSError(f"Fortran I/O error: unit {int(unit)} is not connected")
    return conn


def _f_rewind(unit: Any, strict: bool = True) -> Any:
    conn = _f_connection(unit, strict)
    if conn is None:
        return np.int32(5001)
    if _f_served(conn):
        return np.int32(0)
    conn.handle.seek(0)
    conn.record, conn.column, conn.starts = None, 0, []
    return np.int32(0)


def _f_backspace(unit: Any, strict: bool = True) -> Any:
    """Fortran BACKSPACE: position before the record just read."""
    conn = _f_connection(unit, strict)
    if conn is None:
        return np.int32(5001)
    if _f_served(conn):
        return np.int32(0)
    if conn.starts:
        conn.handle.seek(conn.starts.pop())
    conn.record, conn.column = None, 0
    return np.int32(0)


def _f_endfile(unit: Any, strict: bool = True) -> Any:
    conn = _f_connection(unit, strict)
    if conn is None:
        return np.int32(5001)
    if _f_served(conn):
        raise OSError(f"ENDFILE on unit {int(unit)}, which a recording serves")
    conn.handle.truncate()
    conn.record, conn.column = None, 0
    return np.int32(0)


def _f_system_clock(what: str, dtype: str) -> Any:
    """One of SYSTEM_CLOCK's three values, stored into ``dtype``: the host's
    monotonic clock in ticks of a rate fixed per kind (milliseconds for a
    default integer, microseconds for a wider one or a real rate), wrapped
    at ``count_max``, the kind's largest value."""
    import time

    wide = dtype in ("int64", "float64")
    rate = 1_000_000 if wide else 1000
    largest = int(np.iinfo(np.int64 if dtype == "int64" else np.int32).max)
    if what == "count_rate":
        return float(rate) if dtype.startswith("float") else rate
    if what == "count_max":
        return largest
    return time.monotonic_ns() * rate // 1_000_000_000 % (largest + 1)


def _f_cpu_time(dtype: str) -> Any:
    """CPU_TIME's TIME, stored into ``dtype``: the host process's CPU time
    in seconds, the processor-dependent approximation the standard asks
    for."""
    import time

    seconds = time.process_time()
    return np.float32(seconds) if dtype == "float32" else seconds


_F_MPI: dict[str, Any] = {"posted": [], "queued": [], "done": set(), "next": 0}
"""One rank's message state (``Statements.mpi_ranks``): the receives posted
and not yet matched, in posting order; the messages sent before a receive
for them was posted, in sending order; the completed requests."""


def _f_mpi_values(buf: Any, count: Any) -> Any:
    """The first ``count`` values of a buffer, in array element order."""
    return np.ravel(np.asarray(buf), order="F")[: int(count)].copy()


def _f_mpi_store(buf: Any, count: Any, values: Any) -> None:
    """``values`` into the first ``count`` elements of ``buf``, in array
    element order, in place: the buffer is the program's array (or a view
    of it), completed where MPI would complete it."""
    if not isinstance(buf, np.ndarray) or buf.ndim == 0:
        raise RuntimeError("MPI at one rank: a receive buffer that is not an array")
    n = int(count)
    buf[np.unravel_index(np.arange(n), buf.shape, order="F")] = values[:n]


def _f_mpi_copy(send: Any, recv: Any, count: Any) -> Any:
    """A reduction, gather or scatter of one rank's contribution: ``recv``
    holds ``send``'s first ``count`` values. An array comes back filled in
    place, a scalar as the value."""
    if isinstance(recv, np.ndarray) and recv.ndim > 0:
        _f_mpi_store(recv, count, _f_mpi_values(send, count))
        return recv
    value = _f_mpi_values(send, 1)[0]
    return type(recv)(value) if isinstance(recv, np.generic) else value


def _f_mpi_send(buf: Any, count: Any, peer: Any, tag: Any) -> int:
    """A send from the rank to itself: completes the first posted receive of
    its tag, else waits in the queue for one. A peer other than rank 0 is
    ``MPI_PROC_NULL`` at one rank: nothing is sent. Returns the request
    (complete: the values were taken when the call was made)."""
    _F_MPI["next"] += 1
    request: int = _F_MPI["next"]
    _F_MPI["done"].add(request)
    if int(peer) != 0:
        return request
    values = _f_mpi_values(buf, count)
    for k, (posted, rbuf, rcount, rtag) in enumerate(_F_MPI["posted"]):
        if rtag is None or tag is None or int(rtag) == int(tag):
            del _F_MPI["posted"][k]
            if values.size > int(rcount):
                raise RuntimeError(
                    "MPI at one rank: message longer than the receive (MPI_ERR_TRUNCATE)"
                )
            _f_mpi_store(rbuf, values.size, values)
            _F_MPI["done"].add(posted)
            return request
    _F_MPI["queued"].append((tag, values))
    return request


def _f_mpi_irecv(buf: Any, count: Any, peer: Any, tag: Any) -> int:
    """A receive from the rank itself: the first queued message of its tag,
    else posted for a later send. From a peer other than 0 (``MPI_PROC_NULL``)
    it completes at once and leaves the buffer as it was."""
    _F_MPI["next"] += 1
    request: int = _F_MPI["next"]
    if int(peer) != 0:
        _F_MPI["done"].add(request)
        return request
    for k, (qtag, values) in enumerate(_F_MPI["queued"]):
        if qtag is None or tag is None or int(qtag) == int(tag):
            del _F_MPI["queued"][k]
            if values.size > int(count):
                raise RuntimeError(
                    "MPI at one rank: message longer than the receive (MPI_ERR_TRUNCATE)"
                )
            _f_mpi_store(buf, values.size, values)
            _F_MPI["done"].add(request)
            return request
    _F_MPI["posted"].append((request, buf, count, tag))
    return request


def _f_mpi_wait(request: Any) -> None:
    """MPI_WAIT: the request is complete, or no send of this rank can ever
    complete it -- the program would deadlock, and the translation says so."""
    if int(request) in _F_MPI["done"]:
        _F_MPI["done"].discard(int(request))
        return
    raise RuntimeError(f"MPI at one rank: request {int(request)} has no matching send (deadlock)")


def _f_flush(unit: Any, strict: bool = True) -> Any:
    conn = _f_connection(unit, strict)
    if conn is None:
        return np.int32(5001)
    conn.handle.flush()
    return np.int32(0)


class _FDeferred(RuntimeError):
    """A statement the translation refused in place was reached.

    The in-place counterpart of the ``raise`` a whole deferred block emits:
    the same refusal, spelled by ``_f_deferred`` so that the construct
    around the statement keeps running and the block's dataflow stays
    visible. Its own class rather than a subclass of the block-level
    exception, so that a module whose every site was filled carries no
    trace of that exception's name -- what the agent layer checks.
    """


_F_SIGFPE = 8
"""SIGFPE's number (POSIX's arithmetic-exception signal; 8 on Linux, the
BSDs and macOS). A process a signal ended reports minus its number."""


def _f_do_step(step: Any) -> Any:
    """The step of a DO loop whose step is a run-time value, as the processor
    takes it.

    A zero step is not a loop the standard defines (the step shall not be
    zero), and gfortran counts the trips by dividing by the step: an integer
    division by zero, which ends the process on SIGFPE. The translation ends
    the same way -- a stop at the status of a process that signal ended --
    rather than raising ``range``'s ``ValueError``, which says the
    translation failed where the source did not."""
    if step == 0:
        raise SystemExit(-_F_SIGFPE)
    return step


def _f_deferred(reason: str, *reads: Any) -> Any:
    """A statement the translation refused in place: an I/O statement or a
    system call inside a construct. Raises on the path that reaches it, so
    the construct around it runs and a run that takes this path fails
    closed. ``reads`` are what the statement read and the call is assigned
    to what it wrote, for the read/write gate; nothing is done with them."""
    raise _FDeferred(reason)


def _f_inquire(unit: Any, file: Any, what: str) -> Any:
    """One INQUIRE output specifier's value.

    One call per specifier, because every specifier is a write and the
    emitter renders each as its own assignment.
    """
    key = str(what).lower()
    conn = None
    path = None if file is None else str(file)
    if path is not None:
        conn = next((c for c in _F_UNITS.values() if c.path == path), None)
    elif unit is not None:
        conn = _F_UNITS.get(int(unit))
    connected = conn is not None or (
        path is None and unit is not None and int(unit) in _F_PRECONNECTED
    )
    if key == "opened":
        return bool(connected)
    if key == "exist":
        return bool(os.path.exists(path)) if path is not None else bool(connected)
    if key == "named":
        return bool(conn is not None and conn.path is not None)
    if key == "name":
        return conn.path if conn is not None and conn.path is not None else ""
    if key == "number":
        return np.int32(conn.unit if conn is not None else -1)
    if key == "size":
        target = path if path is not None else (conn.path if conn is not None else None)
        return np.int32(os.path.getsize(target) if target and os.path.exists(target) else -1)
    if key == "pos":
        return np.int32(conn.handle.tell() + 1 if conn is not None else -1)
    if key == "iostat":
        return np.int32(0)
    if key == "iomsg":
        return ""
    if key in (
        "form",
        "access",
        "action",
        "position",
        "sequential",
        "direct",
        "formatted",
        "unformatted",
        "recl",
        "nextrec",
    ):
        return _f_inquire_connection(conn, key)
    raise ValueError(f"_f_inquire: unsupported specifier {what!r}")


def _f_inquire_connection(conn: Any, key: str) -> Any:
    """The specifiers that describe *how* a unit is connected."""
    if key == "recl":
        return np.int32(-1)
    if key == "nextrec":
        return np.int32(0)
    if conn is None:
        return np.int32(-1) if key in ("recl", "nextrec") else "UNDEFINED"
    if key == "form":
        return conn.form.upper()
    if key == "access":
        return conn.access.upper()
    if key == "action":
        return "READWRITE"
    if key == "position":
        return "ASIS"
    if key == "sequential":
        return "YES" if conn.access == "sequential" else "NO"
    if key == "direct":
        return "YES" if conn.access == "direct" else "NO"
    if key == "formatted":
        return "YES" if conn.form == "formatted" else "NO"
    return "YES" if conn.form == "unformatted" else "NO"


def _f_print(fmt: Any, *items: Any) -> None:
    """PRINT: the record it writes to standard output, formatted the way
    gfortran formats one. Kept rather than stubbed because the item list is
    a read, and a stub told the read/write gate nothing was read."""
    print(_f_list_write(*items) if fmt is None else _f_fmt_write(str(fmt), *items))


def _f_log_write(unit: Any, fmt: Any = None, items: Any = None, advance: Any = "yes") -> None:
    """A WRITE to a unit no OPEN of this translation connected, as the
    emitter spells it under ``log_writes``. ``items`` is a thunk of the item
    list. Standalone there is no program runtime to take the record, so it
    is the log it always was and nothing is evaluated; a host that holds the
    program's runtime replaces this with a transfer on
    the program's unit."""
    return None


def _f_log_dropped(reason: str) -> None:
    """A log WRITE the emitter could not spell, under ``log_writes``: nothing
    standalone, a deferred site reached where a host takes the records."""
    return None


def _f_external_call(name: str, *actuals: Any, back: tuple[int, ...] = ()) -> Any:
    """A CALL of an external subroutine the tree does not define, as the
    emitter spells it under ``compiled_externals``: ``actuals`` are
    ``(dtype, value)`` pairs, ``back`` the positions of the scalars whose
    values after the call come back to their variables. Standalone there is
    nothing to call: a deferred site where it is reached, raised as the
    runtime's own refusals are. A host that holds the program's compiled
    code replaces this with the call of the subroutine's
    symbol, every actual by address."""
    raise _FDeferred(f"call to external subroutine {name!r}")


def _f_write(unit: Any, fmt: Any = None, items: Any = (), advance: Any = "yes") -> Any:
    """Fortran WRITE to an external unit: the records it puts in the file.

    Translated rather than stubbed for a unit the program itself connected,
    because for a routine whose whole purpose is the file it produces --
    ``saveppm`` writes a PPM and returns nothing else -- a stub is not a
    lossy translation but an empty one, and there is nothing left for a
    differential to compare.

    A unit no OPEN in this translation connected is the log destination it
    always was: the preconnected standard output, or a diagnostic the source
    sends to a unit the caller connected. Those records are written where
    ``PRINT``'s go, so the item list is still read, and no file is invented
    for a connection this translation does not hold.

    ``advance='no'`` leaves the file inside the record, which is what the
    next WRITE then continues; every other transfer ends it.
    """
    values = _f_io_values(items)
    conn = _F_UNITS.get(int(unit))
    if conn is None:
        print(_f_list_write(*values) if fmt is None else _f_fmt_write(str(fmt), *values))
        return np.int32(0)
    if _f_served(conn):
        raise OSError(f"WRITE on unit {int(unit)}, which a recording serves")
    if conn.form == "unformatted":
        conn.handle.write(_f_unformatted_bytes(values))
        return np.int32(0)
    records = [_f_list_write(*values)] if fmt is None else _f_fmt_records(str(fmt), values)
    text = "\n".join(records)
    nonadvancing = str(advance).strip().lower() == "no"
    if not nonadvancing:
        text += "\n"
    conn.handle.write(text)
    conn.partial = nonadvancing
    return np.int32(0)


def _f_unformatted_bytes(values: list[Any]) -> bytes:
    """One unformatted transfer's item list, as the bytes gfortran writes for
    a stream connection: a character is its own byte, a number its raw
    little-endian image. A LOGICAL is refused for the reason
    ``_f_read_stream`` refuses to read one -- four bytes to gfortran, one to
    NumPy."""
    out = bytearray()
    for value in values:
        if isinstance(value, str):
            out += value.encode("latin-1")
        elif isinstance(value, (bool, np.bool_)):
            raise OSError("Fortran I/O error: unformatted stream WRITE of bool")
        else:
            out += np.asarray(value).tobytes()
    return bytes(out)


_F_READ_DTYPES = {
    "float64": np.float64,
    "float32": np.float32,
    "int32": np.int32,
    "int64": np.int64,
    "bool": np.bool_,
}
"""Item dtype -> what a parsed field becomes. ``str`` is the field itself."""

_F_REPEAT = _re.compile(r"(\d+)\*(.*)")
"""``3*1.0`` in list-directed input: three values, not one."""

_F_INT_FIELD = _re.compile(r"[+-]?\d+")
"""An integer field: digits and a sign, nothing else. ``12.5`` and ``1e3`` are
bad values for an integer item, to Fortran as here."""

_F_REAL_FIELD = _re.compile(
    r"[+-]?(\d+\.?\d*|\.\d+)([eEdDqQ][+-]?\d+|[+-]\d+)?|[+-]?(inf(inity)?|nan)", _re.I
)
"""A real field as Fortran spells one: a mantissa, an optional exponent
(``1.5d-3``, and the signed form ``1.5-3`` with the letter dropped),
``Inf``/``NaN``. Python's own ``float`` is looser (``1_000``) and stricter
(``1.5-3``) in ways that would make the translation disagree with the source
on the same text."""

_F_IOSTAT_BAD_VALUE = 5010
"""gfortran's LIBERROR_READ_VALUE, the IOSTAT= a READ sets when a field is not
a literal of its item's type ("Bad real number in item 1 of list input").
Positive, as the standard requires of an error condition, and the value
libgfortran gives so a translation that tests ``ios == 5010`` agrees with the
source compiled by the reference compiler."""


class _FBadValue(ValueError):
    """A field that is not a literal of the item's type.

    Raised out of the value conversion so the statement can turn it into the
    IOSTAT= it asked for; a READ without IOSTAT= lets it propagate, which is
    the abort Fortran would have made too.
    """


class _FInternalHandle:
    """A character scalar as the file an internal READ reads: one record,
    behind the ``readline``/``tell`` an ``_FConnection`` positions itself
    with, so the list-directed and formatted readers need no second copy."""

    def __init__(self, text: str) -> None:
        self.records = [str(text)]
        self.at = 0

    def readline(self) -> str:
        if self.at >= len(self.records):
            return ""
        self.at += 1
        return self.records[self.at - 1] + "\n"

    def tell(self) -> int:
        return self.at


def _f_seek(conn: Any, pos: Any) -> None:
    """POS=: put the connection at the ``pos``th byte of the file, counting
    from one, the way Fortran counts a stream position. Whatever record the
    connection was positioned inside is left behind with it."""
    conn.handle.seek(max(int(pos) - 1, 0))
    conn.record, conn.column = None, 0


def _f_read(
    unit: Any,
    fmt: Any = None,
    items: Any = (),
    advance: str = "yes",
    pos: Any = None,
    strict: bool = True,
    held: Any = None,
) -> tuple[Any, ...]:
    """Fortran READ from a connected unit.

    ``items`` is one ``(dtype, count, width)`` per input item: ``count`` is
    None for a scalar and the element count for an array item, ``width`` the
    declared character length. Returns ``(iostat, value, ...)`` in item
    order, so the emitter unpacks the statement's item list straight out of
    it -- which is the point of translating READ at all.

    ``held`` is what the items keep when the statement fails under IOSTAT=
    (see ``_f_read_kept``).
    """
    blanks = _f_read_kept(held, items)
    conn = _F_UNITS.get(int(unit))
    if conn is not None and _f_served(conn):
        taken: tuple[Any, ...] = conn.take(items, strict, blanks)
        return taken
    if conn is not None and conn.form == "formatted" and any(callable(c) for _d, c, _w in items):
        # ``(a(i), i = 1, n)`` where this statement reads ``n`` itself: the
        # count is known only once the item before it is converted, and the
        # formatted reader lays the fields out before it converts any.
        raise OSError(
            f"Fortran I/O error: formatted READ on unit {int(unit)} whose item count "
            "is an item of the same statement"
        )
    if conn is None:
        if strict:
            raise OSError(f"Fortran I/O error: READ on unit {int(unit)}, which is not connected")
        return (np.int32(5002), *blanks)
    if pos is not None:
        _f_seek(conn, pos)
    if conn.form != "formatted":
        if conn.access != "stream":
            # Refused rather than approximated: an unformatted *record's*
            # layout -- the length markers around it -- is the compiler's, and
            # guessing at it would put wrong numbers in the right variables.
            # An unformatted stream has no records and nothing to guess: the
            # file is the values, laid end to end, which is why it is read
            # below rather than refused with them.
            raise OSError(f"Fortran I/O error: READ from unformatted unit {int(unit)}")
        values, ios = _f_read_stream(conn, items)
        if ios == 0:
            return (np.int32(0), *values)
        if strict:
            raise EOFError(f"Fortran I/O error {ios} reading unit {int(unit)}")
        return (np.int32(ios), *blanks)
    return _f_read_records(conn, fmt, items, advance, strict, blanks, f"unit {int(unit)}")


def _f_io_trips(lo: Any, hi: Any, st: Any = 1) -> int:
    """The trip count of an I/O implied DO ``(x(i), i = lo, hi, st)``: the
    number of values the item takes, as a DO counts its iterations."""
    if int(st) == 0:
        raise SystemExit(-_F_SIGFPE)
    trips = int(_f_int_div(int(hi) - int(lo) + int(st), int(st)))
    return trips if trips > 0 else 0


def _f_read_internal(
    text: Any,
    fmt: Any = None,
    items: Any = (),
    strict: bool = True,
    held: Any = None,
) -> tuple[Any, ...]:
    """Fortran READ from an internal unit: a character scalar (a variable, a
    substring, an element of a character array) that is the one record the
    statement reads. Returns ``(iostat, value, ...)`` as ``_f_read`` does,
    and ``held`` means what it means there.

    A character *array* unit is a file of one record per element; the
    emitter refuses that shape rather than guessing at it here.
    """
    blanks = _f_read_kept(held, items)
    conn = _FConnection(-1, None, _FInternalHandle(text), "formatted", "sequential")
    return _f_read_records(conn, fmt, items, "yes", strict, blanks, "an internal unit")


def _f_read_kept(held: Any, items: Any) -> tuple[Any, ...]:
    """What the items keep when the READ that would have written them fails.

    Fortran leaves an item alone when the statement ends in an error or an
    end-of-file condition: ``fac = 1.d0; read(s, *, iostat=ios) fac`` keeps
    the 1 when ``s`` holds no number. The emitter passes the items' current
    values as ``held`` -- a thunk, because an item may not have a value yet
    (a local READ is the first to define), and Python raises on the load
    where Fortran has an undefined variable. Such an item keeps the blank
    ``_f_read_blank`` gives it, which is as much a value as the undefined
    one was.
    """
    if held is not None:
        try:
            kept = tuple(held())
        except NameError:
            kept = ()
        if len(kept) == len(items):
            return kept
    return tuple(_f_read_blank(spec) for spec in items)


def _f_read_records(
    conn: Any, fmt: Any, items: Any, advance: Any, strict: bool, blanks: Any, where: str
) -> tuple[Any, ...]:
    """The formatted transfer behind ``_f_read`` and ``_f_read_internal``.

    Three ways it does not complete, and the same rule for each: with
    IOSTAT= (``strict=False``) the status comes back and the items keep what
    they held; without it the statement raises, as the Fortran would abort.
    End of file is ``-1`` and end of record ``-2`` (IOSTAT_END, IOSTAT_EOR);
    a field that is not a literal of its item's type -- ``garbage`` read
    into a real -- is ``_F_IOSTAT_BAD_VALUE``.
    """
    spelled = "*" if fmt is None else str(fmt).strip()
    try:
        if spelled == "*":
            values, ios = _f_read_list(conn, items)
        else:
            values, ios = _f_read_formatted(conn, spelled, items, str(advance).lower() == "no")
    except _FBadValue as bad:
        if strict:
            raise ValueError(
                f"Fortran I/O error {_F_IOSTAT_BAD_VALUE} reading {where}: {bad}"
            ) from bad
        return (np.int32(_F_IOSTAT_BAD_VALUE), *blanks)
    if ios != 0:
        if strict:
            raise EOFError(f"Fortran I/O error {ios} reading {where}")
        return (np.int32(ios), *blanks)
    return (np.int32(0), *values)


def _f_read_blank(spec: Any) -> Any:
    """What an item keeps when the READ that would have written it failed."""
    dtype, count, _width = spec
    if callable(count):
        count = 0  # its extent was to come from the record the READ did not read
    if count is not None:
        if dtype == "str":
            return np.array([""] * int(count), dtype=object)
        return np.zeros(int(count), dtype=_F_READ_DTYPES.get(dtype, np.float64))
    if dtype == "str":
        return ""
    return _F_READ_DTYPES.get(dtype, np.float64)(0)


def _f_read_stream(conn: Any, items: Any) -> tuple[Any, int]:
    """An unformatted stream READ: the items, taken from the file as bytes.

    No records and no length markers -- ``access='stream'`` with no FORM= is
    the connection a program reads a PPM's pixels through, one ``character``
    per byte -- so each item takes exactly the storage its type occupies.
    A short read is end of file, and leaves the items alone.
    """
    values: list[Any] = []
    for dtype, count, width in items:
        if callable(count):
            count = count(*values)  # an implied DO bounded by an item read before it
        size = int(count) if count is not None else 1
        if dtype == "str":
            each = int(width) if width else 1
            raw = conn.handle.read(size * each)
            if len(raw) < size * each:
                return (), -1  # IOSTAT_END
            text = raw.decode("latin-1")
            taken: Any = [text[at * each : (at + 1) * each] for at in range(size)]
            if count is None:
                values.append(taken[0])
                continue
            values.append(np.array(taken, dtype=object))
            continue
        if dtype not in _F_READ_DTYPES or dtype == "bool":
            # A LOGICAL is four bytes to gfortran and one to NumPy; reading it
            # here would put the wrong bytes in the right variable.
            raise OSError(f"Fortran I/O error: unformatted stream READ of {dtype}")
        element = np.dtype(_F_READ_DTYPES[dtype])
        raw = conn.handle.read(size * element.itemsize)
        if len(raw) < size * element.itemsize:
            return (), -1
        parsed = np.frombuffer(raw, dtype=element)
        values.append(element.type(parsed[0]) if count is None else parsed.copy())
    return tuple(values), 0


def _f_next_record(conn: Any) -> Any:
    """The next record, or None at end of file."""
    start = conn.handle.tell()
    line = conn.handle.readline()
    if line == "":
        return None
    conn.starts.append(start)
    return line.rstrip("\n").rstrip("\r")


def _f_list_tokens(text: str) -> list[str]:
    """One record's list-directed values. Blanks and commas separate them,
    quotes group them, ``r*v`` repeats one."""
    tokens: list[str] = []
    current, quote = "", ""
    for ch in text:
        if quote:
            if ch == quote:
                tokens.append(current)
                current, quote = "", ""
            else:
                current += ch
        elif ch in "'\"":
            quote = ch
        elif ch in " \t,":
            if current:
                tokens.append(current)
                current = ""
        else:
            current += ch
    if current:
        tokens.append(current)
    expanded: list[str] = []
    for token in tokens:
        repeat = _F_REPEAT.fullmatch(token)
        if repeat and repeat.group(2):
            expanded.extend([repeat.group(2)] * int(repeat.group(1)))
        else:
            expanded.append(token)
    return expanded


def _f_read_list(conn: Any, items: Any) -> tuple[Any, int]:
    """A list-directed READ: values, across as many records as it takes."""
    needed = sum(1 if count is None else int(count) for _d, count, _w in items)
    tokens: list[str] = []
    while len(tokens) < needed:
        if conn.record is None:
            record = _f_next_record(conn)
            if record is None:
                return (), -1  # IOSTAT_END
            conn.record, conn.column = record, 0
        tokens.extend(_f_list_tokens(conn.record[conn.column :]))
        conn.column = len(conn.record)
        if len(tokens) < needed:
            conn.record = None  # the item list is not satisfied: read on
    conn.record, conn.column = None, 0  # a list-directed READ advances
    return _f_group(items, tokens[:needed]), 0


def _f_read_formatted(conn: Any, fmt: str, items: Any, nonadvancing: bool) -> tuple[Any, int]:
    """A formatted READ, over the edit descriptors ``_f_fmt_write`` writes."""
    body = fmt.strip()
    if body.startswith("(") and body.endswith(")"):
        body = body[1:-1]
    slots = [
        (dtype, width)
        for dtype, count, width in items
        for _ in range(1 if count is None else int(count))
    ]
    if conn.record is None:
        record = _f_next_record(conn)
        if record is None:
            return (), -1
        conn.record, conn.column = record, 0
    values: list[Any] = []
    pos = 0
    while len(values) < len(slots):
        if pos >= len(body):
            # The format is exhausted before the item list: Fortran starts it
            # again on the next record.
            record = _f_next_record(conn)
            if record is None:
                return (), -1
            conn.record, conn.column, pos = record, 0, 0
            if not body:
                raise ValueError(f"_f_read: format {fmt!r} has no edit descriptor")
        match = _FMT_TOKEN.match(body, pos)
        if not match or match.end() == pos:
            raise ValueError(f"_f_read: cannot parse {fmt!r}")
        pos = match.end()
        repeat = int(match.group("rep")) if match.group("rep") else 1
        edit = match.group("ed")
        upper = edit.upper()
        for _ in range(repeat):
            if upper.startswith(("'", '"')):
                conn.column += len(edit) - 2
            elif upper.endswith("X"):
                conn.column += int(upper[:-1]) if upper[:-1] else 1
            elif upper == "/":
                record = _f_next_record(conn)
                if record is None:
                    return (), -1
                conn.record, conn.column = record, 0
            elif len(values) < len(slots):
                if nonadvancing and conn.column >= len(conn.record):
                    # End of record: the file is positioned after it, and the
                    # loop that reads a record character by character stops
                    # here rather than running into the next one.
                    conn.record, conn.column = None, 0
                    return (), -2  # IOSTAT_EOR
                values.append(_f_take_field(conn, upper, slots[len(values)][1]))
    if not nonadvancing:
        conn.record, conn.column = None, 0
    return _f_group(items, values), 0


def _f_take_field(conn: Any, upper: str, width: Any) -> str:
    """The characters one data edit descriptor consumes, blank-padded (the
    default PAD='YES') when the record ends inside the field."""
    if upper[0] == "A":
        rest = len(conn.record) - conn.column
        size = int(upper[1:]) if len(upper) > 1 else (int(width) if width else rest)
    else:
        spec = upper[2:] if upper.startswith(("ES", "EN")) else upper[1:]
        size = int(spec.split(".")[0].split("E")[0])
    field = str(conn.record[conn.column : conn.column + size])
    conn.column += size
    return field.ljust(size)


def _f_read_value(field: str, dtype: Any) -> Any:
    """One field, as the value its item's declared type gives it."""
    text = field.strip()
    if dtype == "str":
        return field
    if dtype == "bool":
        letter = text.lstrip(".")[:1].upper()
        if text and letter not in ("T", "F"):
            raise _FBadValue(f"bad logical value {text!r}")
        return np.bool_(letter == "T")
    if not text:
        return _F_READ_DTYPES.get(dtype, np.float64)(0)
    if dtype in ("int32", "int64"):
        if not _F_INT_FIELD.fullmatch(text):
            raise _FBadValue(f"bad integer {text!r}")
        return _F_READ_DTYPES[dtype](int(text))
    if not _F_REAL_FIELD.fullmatch(text):
        raise _FBadValue(f"bad real number {text!r}")
    spelled = _re.sub(r"[dDqQ]", "e", text)
    if _F_REAL_FIELD.fullmatch(spelled) and not _re.search(r"[eE]", spelled):
        # ``1.5-3``: the exponent with its letter dropped, which Fortran reads
        # and Python does not.
        spelled = _re.sub(r"(?<=\d)([+-]\d+)$", r"e\1", spelled)
    return _F_READ_DTYPES.get(dtype, np.float64)(float(spelled))


def _f_group(items: Any, fields: Any) -> tuple[Any, ...]:
    """The fields read, grouped back onto the items that asked for them."""
    grouped: list[Any] = []
    at = 0
    for dtype, count, _width in items:
        if count is None:
            grouped.append(_f_read_value(fields[at], dtype))
            at += 1
        else:
            size = int(count)
            taken = [_f_read_value(f, dtype) for f in fields[at : at + size]]
            at += size
            grouped.append(
                np.array(taken, dtype=object if dtype == "str" else _F_READ_DTYPES[dtype])
            )
    return tuple(grouped)


def _f_lanes(*bounds: Any) -> Any:
    """The iteration space of a rectangular DO nest (``recast.transform.numpy.lanes``):
    one lane per iteration in the nest's order, the last index fastest. Each
    index as an (n, 1) column, then the lane numbers, also a column."""
    ranges = [np.arange(int(lo), int(hi) + 1, dtype=np.int64) for lo, hi in bounds]
    grids = np.meshgrid(*ranges, indexing="ij")
    columns = [g.reshape(-1, 1) for g in grids]
    return (*columns, np.arange(columns[0].shape[0], dtype=np.int64).reshape(-1, 1))


def _f_lane_keep(cycle: Any, lanes: Any) -> Any:
    """The lanes an ``IF (cycle) CYCLE`` lets through, as a 1-D selector."""
    c = np.asarray(cycle)
    if c.ndim == 0:
        return np.full(lanes.shape[0], not bool(c))
    return ~np.broadcast_to(c, (lanes.shape[0], 1)).reshape(-1)


def _f_lane_take(keep: Any, *values: Any) -> Any:
    """Every value held per lane, cut to the lanes ``keep`` lets through; a
    value the lanes share passes unchanged."""
    n = keep.shape[0]
    return tuple(
        held[keep] if isinstance(held, np.ndarray) and held.ndim >= 2 and len(held) == n else held
        for held in values
    )


def _f_lane_fold(total: Any, term: Any, lanes: Any) -> Any:
    """``total + t1 + t2 + ...`` over the lanes, left to right: the scalar
    loop's own order. ``np.add.accumulate`` is sequential, never pairwise."""
    n = lanes.shape[0]
    if n == 0:
        return total
    terms = np.broadcast_to(np.asarray(term), (n, 1)).reshape(-1)
    dtype = np.result_type(np.asarray(total).dtype, terms.dtype)
    run = np.concatenate((np.asarray([total], dtype=dtype), terms.astype(dtype)))
    acc = np.add.accumulate(run)[-1]
    return acc.item() if isinstance(total, (int, float)) else acc


class _f_lane_cells:  # noqa: N801 -- spelled as the runtime's functions are
    """The updates ``a(s) = a(s) + e`` a lane nest makes to one array, landed
    as the scalar loop makes them: every term onto its cell in lane order, and
    in statement order within a lane, whichever cells coincide at run time.
    ``add`` collects one statement's terms, ``land`` folds them sequentially
    per cell (``np.add.accumulate``, never pairwise) into the array itself."""

    def __init__(self, array: Any) -> None:
        self.array = array
        self.parts: list[tuple[Any, Any, Any]] = []

    def add(self, index: Any, term: Any, lanes: Any) -> None:
        n = lanes.shape[0]
        if n == 0:
            return
        cells = []
        for i, extent in zip(index, self.array.shape, strict=True):
            c = np.broadcast_to(np.asarray(i, dtype=np.int64), (n, 1)).reshape(-1)
            if c.size and (c.min() < -extent or c.max() >= extent):
                raise IndexError(f"index out of bounds for a dimension of size {extent}")
            # a negative index counts from the end, as the scalar store's does
            cells.append(np.where(c < 0, c + extent, c))
        flat = np.ravel_multi_index(cells, self.array.shape)
        terms = np.broadcast_to(np.asarray(term), (n, 1)).reshape(-1)
        self.parts.append((flat, lanes.reshape(-1), terms))

    def land(self) -> None:
        if not self.parts:
            return
        a = self.array
        flat = np.concatenate([p[0] for p in self.parts])
        lane = np.concatenate([p[1] for p in self.parts])
        stmt = np.concatenate([np.full(p[0].shape[0], k) for k, p in enumerate(self.parts)])
        dtype = np.result_type(*[p[2].dtype for p in self.parts])
        terms = np.concatenate([p[2].astype(dtype) for p in self.parts])
        order = np.lexsort((stmt, lane, flat))
        flat, terms = flat[order], terms[order]
        self.parts = []
        if np.result_type(a.dtype, dtype) != a.dtype:
            # a wider term: each update rounds to the array's kind on store
            for cell, term in zip(flat.tolist(), terms, strict=True):
                at = np.unravel_index(cell, a.shape)
                a[at] = a[at] + term
            return
        cells, start, count = np.unique(flat, return_index=True, return_counts=True)
        for length in np.unique(count).tolist():
            sel = count == length
            at = np.unravel_index(cells[sel], a.shape)
            run = np.empty((int(sel.sum()), length + 1), dtype=a.dtype)
            run[:, 0] = a[at]
            run[:, 1:] = terms[start[sel][:, None] + np.arange(length)]
            a[at] = np.add.accumulate(run, axis=1)[:, -1]


def _f_lane_note(seen: Any, value: Any, lanes: Any, row: bool) -> Any:
    """``(lane, value)`` of the latest lane that ran an assignment: what the
    name holds when the scalar loop ends."""
    n = lanes.shape[0]
    if n == 0:
        return seen
    lane = int(lanes[-1, 0])
    if seen is not None and seen[0] > lane:
        return seen
    v = np.asarray(value)
    if v.ndim >= 2 and v.shape[0] == n:
        v = v[-1] if row else v[-1, 0]
    return (lane, np.array(v, copy=True))


def _f_lane_final(seen: Any, before: Any) -> Any:
    """The name after the nest: the last lane's value, in the array's own
    storage for a rank-1 array; what it held before when no lane assigned it."""
    if seen is None:
        return before
    value = seen[1]
    if isinstance(before, np.ndarray) and before.ndim >= 1:
        before[...] = value
        return before
    return value.item() if np.ndim(value) == 0 else value


def _f_lane_row(value: Any, before: Any) -> Any:
    """A whole rank-1 assignment in a lane nest: per lane a row, or one row
    the lanes share, at least the array's own extent."""
    v = np.asarray(value)
    return np.broadcast_to(v, np.broadcast_shapes(v.shape, np.shape(before)))


def _f_lane_el(array: Any, index: Any) -> Any:
    """``a(i)`` of a rank-1 array a lane nest holds per lane: an (n, 1) column;
    of one the lanes share, the element."""
    if np.ndim(array) >= 2:
        return array[..., index : index + 1]
    return array[index]


_LANE_POW = np.frompyfunc(pow, 2, 1)


def _f_lane_pow(a: Any, b: Any) -> Any:
    """``**`` per lane with the scalar path's own ``pow`` (Python floats, libm):
    ``np.power`` is 1 ULP off it."""
    if _LIBM_STRICT:
        out = _LANE_POW(a, b)
        return out.astype(np.float64) if isinstance(out, np.ndarray) else out
    return a**b


_FQ: dict[str, Any] = {}
"""The binary128 dtype and the libquadmath shim, made on first use."""

_FQ_SHIM = """
subroutine rq_{name}(n, x, y) bind(c, name='rq_{name}')
  use iso_c_binding, only: c_int
  integer(c_int), value :: n
  real(16), intent(in) :: x(n)
  {out}, intent(out) :: y(n)
  y = {expr}
end subroutine
"""

_FQ_UNARY = {
    "exp": "exp(x)",
    "log": "log(x)",
    "log10": "log10(x)",
    "sqrt": "sqrt(x)",
    "sin": "sin(x)",
    "cos": "cos(x)",
    "tan": "tan(x)",
    "asin": "asin(x)",
    "acos": "acos(x)",
    "atan": "atan(x)",
    "sinh": "sinh(x)",
    "cosh": "cosh(x)",
    "tanh": "tanh(x)",
    "erf": "erf(x)",
    "erfc": "erfc(x)",
    "gamma": "gamma(x)",
    "log_gamma": "log_gamma(x)",
}
"""The intrinsics of one real(16) argument, as the shim computes them: by the
gfortran runtime the Fortran calls (libquadmath's ``expq``, ``logq``, ...)."""

_FQ_BINARY = {"pow": "x(1, :)**x(2, :)", "atan2": "atan2(x(1, :), x(2, :))"}

_FQ_CONVERSIONS = {
    "dble": ("real(8)", "real(x, 8)"),
    "real4": ("real(4)", "real(x, 4)"),
    "int4": ("integer(4)", "int(x, 4)"),
    "int8": ("integer(8)", "int(x, 8)"),
    "nint": ("integer(4)", "nint(x)"),
    "nint8": ("integer(8)", "nint(x, 8)"),
    "floor4": ("integer(4)", "floor(x)"),
    "floor8": ("integer(8)", "floor(x, 8)"),
    "ceiling4": ("integer(4)", "ceiling(x)"),
    "ceiling8": ("integer(8)", "ceiling(x, 8)"),
}
"""A real(16) converted to another kind, as the gfortran runtime does it
(``__trunctfdf2``, ``__fixtfsi``, ...)."""


def _fq_dtype() -> Any:
    """The binary128 dtype: numpy-quaddtype's, SLEEF backend.

    gfortran's real(16) is IEEE binary128 (113-bit significand). NumPy's own
    ``longdouble`` is not -- on x86-64 it is the x87 80-bit format padded to
    16 bytes -- so it is not used. SLEEF's +, -, *, /, sqrt and comparisons
    are correctly rounded, as gfortran's are; its storage is the 16 bytes a
    Fortran real(16) holds, so an array of it is a view of Fortran storage."""
    dtype = _FQ.get("dtype")
    if dtype is None:
        from numpy_quaddtype import QuadPrecDType

        dtype = _FQ["dtype"] = QuadPrecDType("sleef")
    return dtype


def _fq_is(x: Any) -> bool:
    """Whether ``x`` (a scalar or an array) holds binary128 values."""
    return type(getattr(x, "dtype", None)).__name__ == "QuadPrecDType"


def _fq_of_bits(bits: int) -> Any:
    return np.frombuffer(int(bits).to_bytes(16, "little"), dtype=_fq_dtype())[0]


def _fq_of_fraction(value: Any) -> Any:
    """The binary128 value nearest an exact rational, ties to even, with
    gfortran's subnormals and overflow to infinity."""
    from fractions import Fraction

    value = Fraction(value)
    sign = 1 << 127 if value < 0 else 0
    value = abs(value)
    if value == 0:
        return _fq_of_bits(sign)
    n, d = value.numerator, value.denominator
    e = n.bit_length() - d.bit_length()
    if Fraction(2) ** e > value:
        e -= 1
    e = max(e, -16382)
    shift = 112 - e
    num, den = (n << shift, d) if shift >= 0 else (n, d << -shift)
    q, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and q & 1):
        q += 1
    if q >= 1 << 113:
        q >>= 1
        e += 1
    if e > 16383:
        return _fq_of_bits(sign | 0x7FFF << 112)
    if q < 1 << 112:
        return _fq_of_bits(sign | q)
    return _fq_of_bits(sign | (e + 16383) << 112 | (q - (1 << 112)))


def _fq_lit(text: str) -> Any:
    """A real literal of kind 16 (``0.1_ark``): its decimal text read once,
    correctly rounded to binary128, as gfortran reads it -- not through a
    double, which would keep 53 of its 113 bits."""
    from decimal import Decimal

    return _fq_of_fraction(Decimal(str(text).lower().replace("d", "e").split("_")[0]))


def _fq(x: Any) -> Any:
    """``x`` as binary128, exactly: an integer, a double or a binary128
    constant of a constants file (``_FQuad``) converts without rounding, as
    Fortran's conversion to the wider kind does; an array becomes an array
    of the dtype."""
    if _fq_is(x):
        return x
    if type(x).__name__ == "_FQuad":
        from fractions import Fraction

        sign, man, exp, _ = x.m
        value = Fraction(man) * Fraction(2) ** exp
        return _fq_of_fraction(-value if sign else value)
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            out = np.empty(x.shape, dtype=_fq_dtype())
            for index in np.ndindex(x.shape):
                out[index] = _fq(x[index])
            return out
        return x.astype(_fq_dtype())
    if isinstance(x, (bool, np.bool_)):
        raise TypeError("no binary128 value of a LOGICAL")
    if isinstance(x, (int, np.integer)):
        return _fq_of_fraction(int(x))
    return np.asarray(float(x), dtype=np.float64).astype(_fq_dtype())[()]


def _fq_shim() -> Any:
    """The shim: one gfortran-compiled routine per intrinsic, so a real(16)
    EXP, LOG, ``**`` is the gfortran runtime's own (libquadmath), bit for bit.
    Built once per compiler into ``$TMPDIR`` (``RECAST_QUADMATH_SHIM`` names a
    prebuilt one); the compiler is ``$FC``, else ``gfortran`` on ``PATH``."""
    lib = _FQ.get("shim")
    if lib is not None:
        return lib
    import ctypes
    import hashlib
    import shutil
    import subprocess
    import tempfile

    parts = [_FQ_SHIM.format(name=n, out="real(16)", expr=e) for n, e in _FQ_UNARY.items()]
    parts += [_FQ_SHIM.format(name=n, out=out, expr=e) for n, (out, e) in _FQ_CONVERSIONS.items()]
    parts += [
        _FQ_SHIM.format(name=n, out="real(16)", expr=e).replace("x(n)", "x(2, n)")
        for n, e in _FQ_BINARY.items()
    ]
    source = "\n".join(parts)
    path = os.environ.get("RECAST_QUADMATH_SHIM")
    if not path:
        compiler = os.environ.get("FC") or shutil.which("gfortran") or "gfortran"
        key = hashlib.sha256((source + os.path.realpath(compiler)).encode()).hexdigest()[:16]
        where = os.path.join(tempfile.gettempdir(), f"recast-quadmath-{key}")
        path = os.path.join(where, "rq_shim.so")
        if not os.path.exists(path):
            os.makedirs(where, exist_ok=True)
            with open(os.path.join(where, "rq_shim.f90"), "w") as handle:
                handle.write(source)
            built = os.path.join(where, f"rq_shim.{os.getpid()}.so")
            subprocess.run(  # noqa: S603 -- the compiler the environment names
                [compiler, "-O0", "-shared", "-fPIC", "rq_shim.f90", "-o", built],
                cwd=where,
                check=True,
                capture_output=True,
            )
            os.replace(built, path)
    lib = _FQ["shim"] = ctypes.CDLL(path)
    return lib


def _fq_fn(name: str, *args: Any) -> Any:
    """A real(16) intrinsic (``exp``, ``log``, ``sqrt``, ``pow``, ``atan2``,
    ``dble``, ``int4``, ``int8``, ``nint``) through the shim, elementwise; a
    scalar argument gives a scalar."""
    import ctypes

    scalar = all(np.ndim(a) == 0 for a in args)
    values = [np.asarray(_fq(a)) for a in args]
    shape = np.broadcast_shapes(*(v.shape for v in values))
    if len(values) == 2:
        x = np.empty((2, *shape), dtype=_fq_dtype(), order="F")
        x[0], x[1] = values
        x = np.asfortranarray(x.reshape(2, -1, order="F"))
    else:
        x = np.asfortranarray(np.broadcast_to(values[0], shape)).ravel(order="F")
    out = {
        "dble": np.float64,
        "real4": np.float32,
        "int4": np.int32,
        "nint": np.int32,
        "nint8": np.int64,
        "int8": np.int64,
        "floor4": np.int32,
        "floor8": np.int64,
        "ceiling4": np.int32,
        "ceiling8": np.int64,
    }.get(name)
    y = np.empty(int(np.prod(shape, dtype=np.int64)), dtype=out or _fq_dtype())
    if y.size:
        getattr(_fq_shim(), f"rq_{name}")(
            ctypes.c_int(y.size), ctypes.c_void_p(x.ctypes.data), ctypes.c_void_p(y.ctypes.data)
        )
    y = y.reshape(shape, order="F")
    return y[()] if scalar else y


def _fq_real(x: Any, dtype: Any = np.float64) -> Any:
    """A value stored into (or converted to) a narrower real: a binary128
    one rounded as gfortran rounds it (``real(x, 8)``), anything else as it
    was."""
    if not _fq_is(x):
        return x
    return _fq_fn("real4" if np.dtype(dtype) == np.float32 else "dble", x)


def _fq_int(x: Any, kind: Any = None) -> Any:
    """Fortran INT of a binary128 value (truncation by the gfortran runtime),
    not through a double first."""
    return _fq_fn("int8" if int(kind or 4) == 8 else "int4", x)


_F4: dict[str, Any] = {}
"""The binary32 shim, once loaded."""

_F4_UNARY = (
    "acos",
    "asin",
    "atan",
    "cos",
    "cosh",
    "erf",
    "erfc",
    "exp",
    "gamma",
    "log",
    "log10",
    "log_gamma",
    "sin",
    "sinh",
    "tan",
    "tanh",
)
_F4_BINARY = {"atan2": "atan2(a(i), b(i))", "pow": "a(i)**b(i)"}

_F4_SHIM = """subroutine rs_{name}_{mode}(n, a, b, y) bind(c)
  use iso_c_binding
  integer(c_int), value :: n
  real(c_float), intent(in) :: a(n), b(n)
  real(c_float), intent(out) :: y(n)
  integer :: i
  do i = 1, n
    y(i) = {expr}
  end do
end subroutine
"""

_F4_SINCOS_SHIM = """subroutine rs_sincos_{part}_{mode}(n, a, b, y) bind(c)
  use iso_c_binding
  interface
    subroutine sincosf(x, s, c) bind(c, name='sincosf')
      import :: c_float
      real(c_float), value :: x
      real(c_float), intent(out) :: s, c
    end subroutine
  end interface
  integer(c_int), value :: n
  real(c_float), intent(in) :: a(n), b(n)
  real(c_float), intent(out) :: y(n)
  real(c_float) :: s, c
  integer :: i
  do i = 1, n
    call sincosf(a(i), s, c)
    y(i) = {part_value}
  end do
end subroutine
"""
"""SIN and COS of one operand as GCC's sincos pass computes them from
``-O1``: one ``sincosf`` call (``Statements.sincos_pairs``); glibc 2.28's
``sincosf`` rounds the sine differently from ``sinf`` on some operands."""


def _f4(x: Any) -> Any:
    """``x`` as a real(4) holds it: rounded once to binary32 (an integer
    converted, a binary64 rounded to nearest), an array to a float32 array;
    a binary32 value as it is."""
    if isinstance(x, np.ndarray):
        return x if x.dtype == np.float32 else x.astype(np.float32)
    if isinstance(x, np.float32):
        return x
    return np.float32(x)


def _f4_shim() -> Any:
    """The binary32 shim: each intrinsic as a gfortran-compiled loop, twice --
    ``_s`` at ``-O0`` (one libm call per element: ``expf``, ``logf``, ...,
    what a scalar reference calls) and ``_v`` at ``-O3`` (the loop gfortran
    vectorizes, through glibc's libmvec ``_ZGVbN4v_expf`` where the C library
    declares one, a scalar epilogue after the last full vector: what an
    array expression of the project's ``-O3`` build computes). Built once
    per compiler into ``$TMPDIR``; the compiler is ``$FC``, else
    ``gfortran``; ``RECAST_F32_VECTOR_FLAGS`` replaces the ``_v`` flags
    (``-O3 -march=...`` where the project's build names a target)."""
    lib = _F4.get("shim")
    if lib is not None:
        return lib
    import ctypes
    import hashlib
    import shutil
    import subprocess
    import sys
    import tempfile

    exprs = {n: f"{n}(a(i))" for n in _F4_UNARY}
    exprs.update(_F4_BINARY)
    sources = {
        mode: "\n".join(
            [_F4_SHIM.format(name=n, mode=mode, expr=e) for n, e in exprs.items()]
            + [_F4_SINCOS_SHIM.format(part=p, mode=mode, part_value=p[0]) for p in ("sin", "cos")]
        )
        for mode in ("s", "v")
    }
    if sys.platform == "darwin":
        # Apple's libm exports no ``sincosf``; the two calls it would pair
        for part, value in (("sin", "s"), ("cos", "c")):
            for mode in sources:
                sources[mode] = sources[mode].replace(
                    f"    call sincosf(a(i), s, c)\n    y(i) = {value}\n",
                    f"    y(i) = {part}(a(i))\n",
                )
    vector = os.environ.get("RECAST_F32_VECTOR_FLAGS", "-O3").split()
    compiler = os.environ.get("FC") or shutil.which("gfortran") or "gfortran"
    key = hashlib.sha256(
        (sources["s"] + " ".join(vector) + os.path.realpath(compiler)).encode()
    ).hexdigest()[:16]
    where = os.path.join(tempfile.gettempdir(), f"recast-binary32-{key}")
    path = os.path.join(where, "rs_shim.so")
    if not os.path.exists(path):
        os.makedirs(where, exist_ok=True)
        flags = {"s": ["-O0"], "v": [*vector, "-ffp-contract=off"]}
        for mode, source in sources.items():
            with open(os.path.join(where, f"rs_{mode}.f90"), "w") as handle:
                handle.write(source)
            subprocess.run(  # noqa: S603 -- the compiler the environment names
                [compiler, *flags[mode], "-fPIC", "-c", f"rs_{mode}.f90", "-o", f"rs_{mode}.o"],
                cwd=where,
                check=True,
                capture_output=True,
            )
        built = os.path.join(where, f"rs_shim.{os.getpid()}.so")
        subprocess.run(  # noqa: S603
            [compiler, "-shared", "rs_s.o", "rs_v.o", "-o", built],
            cwd=where,
            check=True,
            capture_output=True,
        )
        os.replace(built, path)
    lib = _F4["shim"] = ctypes.CDLL(path)
    return lib


def _f4_fn(name: str, *args: Any, at: Any = None, vector: Any = None) -> Any:
    """A real(4) intrinsic (``exp``, ``log``, ``sin``, ``atan2``, ``**``, ...)
    as gfortran computes it.

    ``at = (k, trips)``: iteration ``k`` (from 0) of a loop of ``trips`` the
    compiler vectorized -- libmvec's lane where the iteration is in a full
    vector (``RECAST_F32_VECTOR_LANES``, 4: SSE), libm's scalar routine in
    the epilogue. Each lane of a libmvec routine depends on its own operand
    only, so the scalar is computed in a vector of copies of itself.
    ``vector``: whether an array argument's statement was vectorized; where
    no report says (``None``), an array is the vectorized loop over its first
    dimension, column by column (the scalarizer's innermost loop), each
    column from its first element, and a scalar is libm's routine."""
    import ctypes

    scalar = all(np.ndim(a) == 0 for a in args)
    values = [np.asarray(_f4(a)) for a in args]
    shape = np.broadcast_shapes(*(v.shape for v in values))
    lanes = int(os.environ.get("RECAST_F32_VECTOR_LANES", "4"))
    if scalar and at is not None:
        k, trips = int(at[0]), int(at[1])
        if k < trips - trips % lanes:
            packed = [np.full(lanes, v, dtype=np.float32) for v in values]
            y: Any = np.empty(lanes, dtype=np.float32)
            getattr(_f4_shim(), f"rs_{name}_v")(
                ctypes.c_int(lanes),
                ctypes.c_void_p(packed[0].ctypes.data),
                ctypes.c_void_p(packed[-1].ctypes.data),
                ctypes.c_void_p(y.ctypes.data),
            )
            return y[0]
    a = np.asfortranarray(np.broadcast_to(values[0], shape), dtype=np.float32)
    b = np.asfortranarray(np.broadcast_to(values[-1], shape), dtype=np.float32)
    y = np.empty(shape, dtype=np.float32, order="F")
    if y.size:
        vectorized = not scalar if vector is None else bool(vector) and not scalar
        rows = int(shape[0]) if vectorized else int(y.size)
        routine = getattr(_f4_shim(), f"rs_{name}_{'v' if vectorized else 's'}")
        a2, b2 = a.reshape((rows, -1), order="F"), b.reshape((rows, -1), order="F")
        y2 = y.reshape((rows, -1), order="F")
        for column in range(y2.shape[1]):
            routine(
                ctypes.c_int(rows),
                ctypes.c_void_p(a2[:, column].ctypes.data),
                ctypes.c_void_p(b2[:, column].ctypes.data),
                ctypes.c_void_p(y2[:, column].ctypes.data),
            )
    return y[()] if scalar else y


def _f_lane_sum(a: Any) -> Any:
    """SUM of a rank-1 array a lane nest holds per lane: per lane, in element
    order from zero, as ``_f_vsum`` sums one row."""
    arr = np.asarray(a)
    if arr.ndim < 2:
        return _f_vsum(a)
    if _LIBM_STRICT:
        out = np.zeros((*arr.shape[:-1], 1), dtype=arr.dtype)
        for i in range(arr.shape[-1]):
            out = out + arr[..., i : i + 1]
        return out
    return np.sum(arr, axis=-1, keepdims=True)


def emit() -> str:
    """This module's runtime definitions, as source text for a generated file.

    Everything from ``_LIBM_STRICT`` onwards, minus ``emit`` itself. Read out
    of the live module rather than kept as a second copy, so the code that is
    tested and the code that ships cannot drift apart.
    """
    module = inspect.getmodule(emit)
    assert module is not None
    source = inspect.getsource(module)
    return source[source.index("_LIBM_STRICT =") : source.index("def emit()")].rstrip() + "\n"
