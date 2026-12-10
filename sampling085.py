"""Public C and D samplers. Build the native library with make first."""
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
    ("prepare_ranked", [_H, _P, _E, _I], _E),
    ("step_ranked", [_H, _P, _E, _I, _E, _I, _W], _E),
    ("draw_given_first", [_H, ct.c_int32, _I, _W], _E),
    ("draw_given_first_distinct", [_H, ct.c_int32, _I, _W], _E),
    ("query", [_H, _E, _I, _W, _W], _E), ("bound", [_E, _E], ct.c_double),
):
    fn = getattr(_lib, "s85_" + name)
    fn.argtypes, fn.restype = args, result


def _check_result(rc, message):
    if rc == -2:
        raise ValueError("distinct sampling requires at least n positive-mass actions")
    if rc:
        raise ValueError(message)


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
    def __init__(self, n, seed=0, *, allow_repeats=True):
        if allow_repeats not in (False, True):
            raise ValueError("allow_repeats must be a boolean")
        self.allow_repeats = bool(allow_repeats)
        self.n = operator.index(n)
        if not 1 <= self.n < 2**31 - 1:
            raise ValueError("n is outside the native integer range")
        self._handle = _lib.s85_create(self.n, seed)
        if not self._handle:
            raise ValueError("cannot allocate or resolve the grid for this n")
        self._actions = self._weights = None
        self._policy_size = 0
        if self.n <= 20:
            self._buffers()

    def _buffers(self, mode=0):
        if self._actions is None:
            if not self._handle or (self.n > 20 and not self._policy_size):
                raise ValueError("prepare a valid policy before drawing")
            if mode & 2 and self._policy_size < self.n:
                _check_result(-2, "")
            self._actions, self._weights = (ct.c_int32*self.n)(), (ct.c_double*self.n)()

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

    def _mode(self, mode, allow_repeats):
        if mode not in ("C", "D"):
            raise ValueError("mode must be 'C' or 'D'")
        repeats = self.allow_repeats if allow_repeats is None else allow_repeats
        if repeats not in (False, True):
            raise ValueError("allow_repeats must be a boolean")
        return int(mode == "D") + (0 if repeats else 2)

    def bound(self, mode="C", *, allow_repeats=None):
        return _lib.s85_bound(self.n, self._mode(mode, allow_repeats))

    def _order_buffer(self, order, size):
        try:
            try:
                v = memoryview(order)
            except TypeError:
                v = memoryview(array("i", map(operator.index, order)))
            if v.ndim != 1 or len(v) != size:
                raise ValueError("order must contain one ID per action")
            if v.format != "i" or v.itemsize != 4 or not v.c_contiguous or v.readonly:
                v = memoryview(array("i", map(operator.index, v.tolist())))
            return (ct.c_int32 * size).from_buffer(v)
        except (ValueError, TypeError, OverflowError) as exc:
            _lib.s85_prepare(self._handle, None, 0)
            raise ValueError("order must be a permutation of the action IDs") from exc

    def prepare(self, p, *, order=None):
        """Prepare masses. Optional order lists all action IDs from highest f to lowest."""
        buf = _buffer(p)
        self._policy_size = 0
        if order is None:
            rc = _lib.s85_prepare(self._handle, buf, len(buf))
        else:
            ids = self._order_buffer(order, len(buf))
            rc = _lib.s85_prepare_ranked(self._handle, buf, len(buf), ids)
        if rc:
            raise ValueError("invalid policy, action permutation, or closed sampler")
        self._policy_size = len(buf)
        return self

    def step(self, p, mode="C", *, order=None, allow_repeats=None):
        """Prepare and draw. Supply order to use a known target ranking for C or D."""
        mode_id = self._mode(mode, allow_repeats)
        if self._actions is None:
            # Reject unprepared or infeasible large requests before allocating n outputs.
            self.prepare(p, order=order)
            return self.draw(mode, allow_repeats=allow_repeats)
        buf = _buffer(p)
        if order is None:
            rc = _lib.s85_step(self._handle, buf, len(buf), mode_id, self._actions, self._weights)
        else:
            ids = self._order_buffer(order, len(buf))
            rc = _lib.s85_step_ranked(self._handle, buf, len(buf), ids, mode_id,
                                      self._actions, self._weights)
        _check_result(rc, "invalid policy, action permutation, or closed sampler")
        return tuple(self._actions), tuple(self._weights)

    def draw(self, mode="C", *, allow_repeats=None):
        mode_id = self._mode(mode, allow_repeats)
        self._buffers(mode_id)
        _check_result(_lib.s85_draw(self._handle, mode_id, self._actions, self._weights),
                      "cannot draw; prepare a valid policy first")
        return tuple(self._actions), tuple(self._weights)

    def draw_given_first(self, first, *, allow_repeats=None):
        first = operator.index(first)
        if not 0 <= first < 2**31 or (self._actions is None and first >= self._policy_size):
            raise ValueError("first must be a valid positive-mass action")
        mode = self._mode("D", allow_repeats)
        self._buffers(mode)
        draw = _lib.s85_draw_given_first_distinct if mode == 3 else _lib.s85_draw_given_first
        _check_result(draw(self._handle, first, self._actions, self._weights),
                      "first must be a valid positive-mass action")
        return tuple(self._actions), tuple(self._weights)

    def query(self, actions, mode="C", *, allow_repeats=None):
        a = tuple(map(operator.index, actions))
        if len(a) != self.n or any(not 0 <= i < 2**31 for i in a):
            raise ValueError("invalid action tuple")
        prob = ct.c_double()
        mode_id = self._mode(mode, allow_repeats)
        self._buffers(mode_id)
        _check_result(_lib.s85_query(self._handle, mode_id, (ct.c_int32*self.n)(*a),
                                     ct.byref(prob), self._weights),
                      "invalid action or unprepared policy")
        return prob.value, tuple(self._weights)
