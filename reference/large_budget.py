"""Explicit C rule for n >= 100,000. Run this file to verify the slot budget.

The certificate uses integers only. draw() is a floating-point reference for
the label-only sampler, with the same certified layout used by the production C and Python interfaces.
"""
from bisect import bisect_left, bisect_right
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from math import isqrt, sqrt
from operator import index
import random


MIN_CERTIFIED = 100_000
FIXED_GRID_START = 135_000
GRIDS = range(256, 289, 2)


@lru_cache(maxsize=None)
def squared_rates(b):
    """Squared coefficients for the tail and b-1 phase blocks on one half."""
    q = 2 * b**4
    return ((20, 17 * (q - 1)),) + tuple(
        (5 * ((j + 1)**4 - j**4)**2, 51 * j**4 * (q - (j + 1)**4))
        for j in range(1, b)
    )


def counts(n, b):
    # ceil(sqrt(u/v)) = 1 + isqrt((u-1)//v) for positive integers u,v.
    n2 = n * n
    return [1 + isqrt((n2 * u - 1) // v) for u, v in squared_rates(b)]


def slots(n, b):
    return 2 * (sum(counts(n, b)) + b - 1)


def verify_budget():
    """Prove feasibility on the infinite range and bridge the finite gap."""
    q = 10**12
    slope_up = 2 * sum(counts(q, 256))
    overhead = 4 * 256 - 2
    if (q - slope_up) * FIXED_GRID_START < q * overhead:
        raise ArithmeticError('fixed-grid bound failed')
    # slots(n,b) is increasing in n (ties possible). If the layout for t
    # fits at L=slots(t,b), the same grid fits every integer in [L,t].
    t = FIXED_GRID_START - 1
    intervals = 0
    while t >= MIN_CERTIFIED:
        lo = min(slots(t, b) for b in GRIDS)
        if lo > t:
            raise ArithmeticError(f'no certified grid at n={t}')
        intervals += 1
        t = lo - 1
    return slope_up, q, intervals


def layout(n):
    """Yield (left, right, k), with rational endpoints. k=0 is one uniform draw."""
    n = index(n)
    if n < 1:
        raise ValueError('n must be positive')
    for b in GRIDS:
        m, *ks = counts(n, b)
        used = 2 * (m + sum(ks) + b - 1)
        if used <= n:
            break
    else:
        raise ValueError(f'no layout on these grids fits n={n}')
    a = Fraction(1, 2 * b**4)
    # Any unused slots refine the last block of the left half only.
    left_ks = ks.copy()
    left_ks[-1] += n - used
    for i in range(m):
        yield a * i**2 / m**2, a * (i + 1)**2 / m**2, 0
    for j, k in enumerate(left_ks, 1):
        yield a * j**4, a * (j + 1)**4, k
    for j in range(b - 1, 0, -1):
        yield 1 - a * (j + 1)**4, 1 - a * j**4, ks[j - 1]
    for i in range(m, 0, -1):
        yield 1 - a * i**2 / m**2, 1 - a * (i - 1)**2 / m**2, 0


def _phase_cut(y, k):
    """Invert the slot location at y=(cut-left)/h in (0,k)."""
    if 2 * y < 1:
        return 0, sqrt(2 * y)
    if 2 * (k - y) <= 1:
        z = 2 * (k - y)
        # Stable form of 1-sqrt(z) including cuts close to the slot boundary.
        return k, float(1 - z) / (1 + sqrt(z))
    t = y + Fraction(1, 2)
    j = t.numerator // t.denominator
    return j, float(t - j)


def _draw_block(left, right, k, u, edges, ids):
    """Use one uniform phase. edges holds the M-1 ordered CDF cuts."""
    start = bisect_right(edges, left)
    stop = bisect_left(edges, right)
    width = right - left
    if k == 0:
        x = left + Fraction(u) * width
        return [ids[bisect_right(edges, x, start, stop)]], [float(width)]
    h = width / k
    cuts = [_phase_cut((edges[i] - left) / h, k) for i in range(start, stop)]
    actions = [ids[start]] * (k + 1)
    lo, hi = 0.0, 1.0
    i = 0
    # Each cut can affect only one slot. Other slots give no phase information.
    while i < len(cuts):
        j, _ = cuts[i]
        end = i + 1
        while end < len(cuts) and cuts[end][0] == j:
            end += 1
        split = bisect_right(cuts, (j, u), i, end)
        actions[j] = ids[start + split]
        if split > i:
            lo = max(lo, cuts[split - 1][1])
        if split < end:
            hi = min(hi, cuts[split][1])
        next_j = cuts[end][0] if end < len(cuts) else k + 1
        actions[j + 1:next_j] = [ids[start + end]] * (next_j - j - 1)
        i = end
    # Given the action tuple, the true phase is uniform on [lo,hi].
    mid = (lo + hi) / 2
    h = float(h)
    return actions, [h * mid] + [h] * (k - 1) + [h * (1 - mid)]


def draw(n, masses, *, order=None, rng=None):
    """Return n action IDs and label-only weights. Repeated actions are allowed.

    By default the action order is decreasing mass. An explicit order should
    list all IDs in decreasing order of the deterministic value being estimated.
    The variance certificate assumes that ranking is correct. Unbiasedness of
    the mathematical rule holds for every function, for any fixed ranking.
    """
    weights = [Fraction(str(x)) for x in masses]
    if not weights or min(weights) < 0 or sum(weights) == 0:
        raise ValueError('supply nonnegative masses with positive sum')
    if order is None:
        ids = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    else:
        ids = [index(i) for i in order]
        if sorted(ids) != list(range(len(weights))):
            raise ValueError('order must list each action ID exactly once')
    ids = [i for i in ids if weights[i]]
    total = sum(weights)
    edges = list(accumulate(weights[i] / total for i in ids))[:-1]
    rng = random if rng is None else rng
    all_actions, all_weights = [], []
    for left, right, k in layout(n):
        actions, block_weights = _draw_block(left, right, k, rng.random(), edges, ids)
        all_actions.extend(actions)
        all_weights.extend(block_weights)
    return all_actions, all_weights


if __name__ == '__main__':
    s, q, intervals = verify_budget()
    print(f'B=256: slope <= {s}/{q}; budget fits every n >= {FIXED_GRID_START}.')
    print(f'{intervals} exact interval checks cover {MIN_CERTIFIED} through {FIXED_GRID_START-1}.')
    print(f'All n >= {MIN_CERTIFIED}: n^2 C_n <= 17/20.')
