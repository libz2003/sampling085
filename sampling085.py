"""Thin ctypes wrapper. Build the native library with make before importing."""
import ctypes as ct
import operator
import sys
from array import array
from pathlib import Path

_lib = ct.CDLL(str(Path(__file__).resolve().parent / "build" /
                   ("libsampling085.dylib" if sys.platform == "darwin" else "libsampling085.so")))
_I, _W, _P = ct.POINTER(ct.c_int32), ct.POINTER(ct.c_double), ct.POINTER(ct.c_float)
_H, _E = ct.c_void_p, ct.c_int
for name, args, result in (
    ("create", [_E, ct.c_uint64], _H), ("destroy", [_H], None),
    ("prepare", [_H, _P, _E], _E), ("draw", [_H, _E, _I, _W], _E),
    ("step", [_H, _P, _E, _E, _I, _W], _E),
    ("draw_given_first", [_H, ct.c_int32, _I, _W], _E),
    ("query", [_H, _E, _I, _W, _W], _E), ("bound", [_E, _E], ct.c_double),
):
    fn = getattr(_lib, "s85_" + name)
    fn.argtypes, fn.restype = args, result


def _mode(mode):
    if mode not in ("C", "D"):
        raise ValueError("mode must be 'C' or 'D'")
    return int(mode == "D")


def _buffer(p):
    try:
        v = memoryview(p)
    except TypeError:
        v = memoryview(array("f", p))
    if v.ndim != 1:
        raise ValueError("supply one vector of masses")
    if v.format != "f" or not v.c_contiguous or v.readonly:
        v = memoryview(array("f", v.tolist()))
    if len(v) >= 2**31:
        raise ValueError("too many actions")
    return (ct.c_float*len(v)).from_buffer(v)


class Sampler:
    def __init__(self, n, seed=0):
        self.n = operator.index(n)
        if not 1 <= self.n < 2**31 - 1:
            raise ValueError("n is outside the native integer range")
        self._handle = _lib.s85_create(self.n, seed)
        if not self._handle:
            raise ValueError("cannot allocate or resolve the grid for this n")
        self._actions = (ct.c_int32*self.n)()
        self._weights = (ct.c_double*self.n)()

    def close(self):
        if getattr(self, "_handle", None):
            _lib.s85_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def bound(self, mode="C"):
        return _lib.s85_bound(self.n, _mode(mode))

    def prepare(self, p):
        """Reuse this object across states. A writable contiguous float32 buffer is zero-copy."""
        buf = _buffer(p)
        if _lib.s85_prepare(self._handle, buf, len(buf)):
            raise ValueError("empty, invalid or zero-total policy, or closed sampler")
        return self

    def step(self, p, mode="C"):
        """Prepare a new float32 policy and return a weighted draw in one native call."""
        buf = _buffer(p)
        if _lib.s85_step(self._handle, buf, len(buf), _mode(mode), self._actions, self._weights):
            raise ValueError("invalid policy or closed sampler")
        return tuple(self._actions), tuple(self._weights)

    def draw(self, mode="C"):
        if _lib.s85_draw(self._handle, _mode(mode), self._actions, self._weights):
            raise ValueError("cannot draw; prepare a valid policy first")
        return tuple(self._actions), tuple(self._weights)

    def draw_given_first(self, first):
        first = operator.index(first)
        if not 0 <= first < 2**31 or _lib.s85_draw_given_first(
                self._handle, first, self._actions, self._weights):
            raise ValueError("first must be a valid positive-mass action")
        return tuple(self._actions), tuple(self._weights)

    def query(self, actions, mode="C"):
        a = tuple(map(operator.index, actions))
        if len(a) != self.n or any(not 0 <= i < 2**31 for i in a):
            raise ValueError("invalid action tuple")
        prob = ct.c_double()
        if _lib.s85_query(self._handle, _mode(mode), (ct.c_int32*self.n)(*a),
                          ct.byref(prob), self._weights):
            raise ValueError("invalid action or unprepared policy")
        return prob.value, tuple(self._weights)
