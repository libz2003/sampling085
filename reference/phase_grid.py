"""C sampler with varying point spacing and randomly separated shared phases.

The integer budget verifier and interval certificate do not use floating point.
The sampling interface is draw(n, masses, *, order=None, rng=None).
"""
from bisect import bisect_left, bisect_right
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from math import isqrt, sqrt
from operator import index
from pathlib import Path
import json
import random

try:
    from . import large_budget
except ImportError:  # running this file directly
    import large_budget

GRID = 1 << 80
TICKS = 1 << 36
COVER = Path(__file__).with_name("phase_grid_cover.json")


def _ceil_sqrt(u, v):
    return 1 + isqrt((u - 1) // v)


def _positive_cubic(a, b, c, d, depth=12):
    """Nonnegativity certificate in the degree-three Bernstein basis."""
    if min(a, b, c, d) >= 0:
        return True
    mid = a + 3*b + 3*c + d
    if min(a, d, mid) < 0 or depth == 0:
        return False
    return (_positive_cubic(8*a, 4*(a+b), 2*(a+2*b+c), mid, depth-1)
            and _positive_cubic(mid, 2*(b+2*c+d), 4*(c+d), 8*d, depth-1))


def _junction_ok(y, left, right):
    if left == right:
        return True
    if left > right:
        y, left, right = GRID-y, right, left
    delta = right-left
    if 3*(2*y+right)*delta <= 4*left*left:
        return True
    a = left*left
    b = a-(2*y-left)*delta
    return _positive_cubic(a, b, b, right*right)


def _shape(n, centered):
    """A symmetric integer grid including an extra width at each end."""
    A = 5*n*n
    x = GRID//2
    if centered:
        # A central dual interval with a midpoint at 1/2.
        lo, hi = 0, x
        while lo < hi:
            m = (lo+hi+1)//2
            if A*(2*m)**2 <= 51*(x-m)**2:
                lo = m
            else:
                hi = m-1
        x -= lo
    half = [x]
    while True:
        b = 51*(GRID-x)
        d = (isqrt(b*b+4*A*b*x)-b)//(2*A)
        if d == 0:
            raise ArithmeticError("integer grid is too coarse for this target")
        half.append(x-d)
        if 20*n*n*x <= 17*(GRID-x):
            break
        x -= d
    ghost = half[-2]-half[-1]
    left = half[-2::-1]
    edges = left + [GRID-x for x in (reversed(left) if centered else reversed(left[:-1]))]
    widths = [ghost] + [b-a for a, b in zip(edges, edges[1:])] + [ghost]
    return edges, widths


def _tick_increment(r, next_r, length, following_length):
    ratio = (TICKS*(GRID-next_r))**2 * length // ((GRID-r)**2 * following_length)
    return TICKS-min(TICKS, isqrt(ratio))


def _layout_search(n, centered, *, materialize=False):
    """Return certified slot count and trim, with data for a draw if requested."""
    edges, ds = _shape(n, centered)
    k = len(edges)-1
    trim = 0
    # All conditions below stay the same if we subsequently remove outer cells.
    A = (5*n*n)**2
    for i in range((k+1)//2):
        l, r = edges[i], edges[i+1]
        L, M, R = ds[i], ds[i+1], ds[i+2]
        if A*L*M*M*R > (51*l*(GRID-r))**2:
            trim = max(trim, i+1)
    for j in range(k//2+1):
        if not _junction_ok(edges[j], ds[j], ds[j+1]):
            trim = max(trim, j+1)
    ticks = [0]
    for j in range(k-1):
        ticks.append(ticks[-1] + _tick_increment(edges[j+1], edges[j+2], ds[j+1], ds[j+3]))
    best = None
    for i in range(trim, k//2):
        a = edges[i]
        m = _ceil_sqrt(20*n*n*a, 17*(GRID-a))
        if m > 30:
            break
        last = k-i-1
        seams = (ticks[last]-ticks[i]+TICKS-1)//TICKS
        slots = 2*m + k-2*i + 1 + seams
        candidate = (slots, i, m)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return None
    slots, i, m = best
    if materialize:
        t = ticks[i:k-i]
        return (slots, edges[i:k-i+1], [v-t[0] for v in t], m)
    return slots, i, m


def best_plan(n):
    even = _layout_search(n, False)
    odd = _layout_search(n, True)
    opts = [(plan[0], int(centered)) for plan, centered in ((even, False), (odd, True))
            if plan is not None]
    return min(opts) if opts else (n+1, 0)


def make_cover(stop_at, top=None, verbose=False):
    """Return disjoint inclusive [slots,t] intervals and the first uncovered t."""
    t = large_budget.MIN_CERTIFIED-1 if top is None else top
    result = []
    while t >= stop_at:
        slots, centered = best_plan(t)
        if slots > t:
            break
        result.append([slots, t, centered])
        if verbose and len(result) % 100 == 0:
            print(f'{len(result)} intervals, reached n={slots}', flush=True)
        t = slots-1
    return list(reversed(result)), t


def verify_cover(records):
    """Verify rather than trust stored cutoffs, choices of grid or slot counts."""
    if not records:
        raise ValueError("empty interval cover")
    hi = large_budget.MIN_CERTIFIED-1
    for lo, t, centered in reversed(records):
        if not (0 < lo <= t == hi and centered in (0, 1)):
            raise ValueError("gap or invalid interval")
        plan = _layout_search(t, centered)
        if plan is None or plan[0] > lo:
            raise ValueError(f'layout does not certify the interval ending at {t}')
        hi = lo-1
    large_budget.verify_budget()
    return hi+1


@lru_cache(maxsize=1)
def _records():
    rows = json.loads(COVER.read_text(encoding='utf-8'))
    return rows, [r[1] for r in rows]


@lru_cache(maxsize=6)
def _prepared(target, variant):
    _, edges, ticks, m = _layout_search(target, variant, materialize=True)
    codes = sorted({(-v) % TICKS for v in ticks})
    return edges, ticks, m, codes


def _cut_phase(twice_from_start, left, right):
    # Invert 2 L v + (R-L)v². Interior cuts have 0 < twice_from_start < L+R.
    if left == right:
        return float(twice_from_start/(2*left))
    z = left*left + (right-left)*twice_from_start
    return float(twice_from_start)/(left+sqrt(z))


def _draw_group(grid, phase, cuts2, ids):
    """One independent phase on the dual cells with the specified endpoints."""
    lower, upper = 0.0, 1.0
    pairs, actions = [], []
    for i, y in enumerate(grid):
        left = y-grid[i-1] if i else 0
        right = grid[i+1]-y if i+1 < len(grid) else 0
        start, stop = 2*y-left, 2*y+right
        lo, hi = bisect_right(cuts2, start), bisect_left(cuts2, stop)
        levels = [_cut_phase(cuts2[j]-start, left, right) for j in range(lo, hi)]
        ix = bisect_right(levels, phase)
        actions.append(ids[lo+ix])
        if ix:
            lower = max(lower, levels[ix-1])
        if ix < len(levels):
            upper = min(upper, levels[ix])
        pairs.append((left, right))
    v = (lower+upper)/2
    return actions, [(l*(1-v)+r*v)/GRID for l, r in pairs]


def _tail(a, m, reverse, cuts2, ids, rng):
    actions, weights = [], []
    for j in (range(m-1, -1, -1) if reverse else range(m)):
        lo = Fraction(a*j*j, m*m)
        width = Fraction(a*(2*j+1), m*m)
        if reverse:
            lo = GRID-lo-width
        x2 = 2*(lo+width*Fraction(rng.random()))
        actions.append(ids[bisect_right(cuts2, x2)])
        weights.append(float(width/GRID))
    return actions, weights


def _sample(n, data, cuts2, ids, rng):
    grid, ticks, m, codes = data[:4]
    table = data[4] if len(data)>4 else 0
    shift = rng.randrange(TICKS)
    code = bisect_right(codes, shift)-1
    cuts = [i for i in range(1, len(ticks))
            if (ticks[i]+shift)//TICKS != (ticks[i-1]+shift)//TICKS]
    spare = n - (len(grid)+len(cuts)+2*m)
    if spare < 0:
        raise ArithmeticError('layout exceeds budget')
    a = grid[0]
    if table:
        try:
            from . import phase_tail
        except ImportError:
            import phase_tail
        actions,weights=phase_tail.sample(m,a,False,cuts2,ids,rng,GRID)
    else:
        actions, weights = _tail(a, m+spare, False, cuts2, ids, rng)
    start = 0
    for stop in cuts+[len(ticks)]:
        labels, w = _draw_group(grid[start:stop+1], rng.random(), cuts2, ids)
        actions.extend(labels)
        weights.extend(w)
        start = stop
    if table:
        labels,w=phase_tail.sample(m,a,True,cuts2,ids,rng,GRID)
    else:
        labels,w=_tail(a, m, True, cuts2, ids, rng)
    actions.extend(labels)
    weights.extend(w)
    if table and spare:
        # Split an already computed contribution without changing the estimator.
        actions[:1]=[actions[0]]*(spare+1)
        weights[:1]=[weights[0]/(spare+1)]*(spare+1)
    # Encode the random pattern in the ordered tuple. Nonconstant sorted labels
    # have exactly one strict decrease cyclically, even if many IDs coincide.
    if actions[0] == actions[-1]:
        return actions, [1/n]*n
    if code:
        actions = actions[-code:]+actions[:-code]
        weights = weights[-code:]+weights[:-code]
    return actions, weights


def draw(n, masses, *, order=None, rng=None):
    """Exactly n labels and label-only weights. Repeats are allowed."""
    n = index(n)
    if n >= large_budget.MIN_CERTIFIED:
        return large_budget.draw(n, masses, order=order, rng=rng)
    rows, upper = _records()
    if n < rows[0][0]:
        fine=_fine_module()
        rows,upper=fine.records()
        if n<rows[0][0]:
            chain=_chain_module()
            if n>=chain.records()[0][0]:
                return chain.draw(n,masses,order=order,rng=rng)
            if 21 <= n <= 138:
                try:
                    from . import adjacent_bins, joint_chain
                except ImportError:
                    import adjacent_bins, joint_chain
                if (adjacent_bins.ROOT / f'{n}.json.gz').is_file():
                    return adjacent_bins.draw(n,masses,order=order,rng=rng)
                if (joint_chain.ROOT / f'{n}.json.gz').is_file():
                    return joint_chain.draw(n,masses,order=order,rng=rng)
            if 6 <= n <= 8:
                name='small_budget_upper.json'
            elif 9 <= n <= 16:
                name='strategies.json'
            else:
                name='phase_small_tables.json'
            tables=Path(__file__).with_name(name)
            if str(n) in json.loads(tables.read_text(encoding='utf-8'))['strategies']:
                try:
                    from .branch_sampling import Sampler
                except ImportError:
                    from branch_sampling import Sampler
                act,wei=Sampler(n,masses,tables,order=order).draw(rng,tuple_weights=True)
                return list(act),list(map(float,wei))
            raise ValueError(f'no verified rule in this interface at n={n}')
        _,_,target,c,a,b,i=rows[bisect_left(upper,n)]
        prepared=fine.prepared(target,c,a,b,i)
    else:
        _, target, variant = rows[bisect_left(upper, n)]
        prepared=_prepared(target,variant)
    w = [Fraction(str(x)) for x in masses]
    total = sum(w)
    if not w or min(w) < 0 or total <= 0:
        raise ValueError('supply nonnegative masses with positive sum')
    if order is None:
        ids = sorted(range(len(w)), key=lambda i: (-w[i], i))
    else:
        ids = [index(i) for i in order]
        if sorted(ids) != list(range(len(w))):
            raise ValueError('order must list each action ID exactly once')
    ids = [i for i in ids if w[i]]
    cuts2 = list(accumulate(2*GRID*w[i]/total for i in ids))[:-1]
    return _sample(n, prepared, cuts2, ids, random if rng is None else rng)


def _fine_module():
    try:
        from . import phase_fine
    except ImportError:
        import phase_fine
    return phase_fine


def _chain_module():
    try:
        from . import phase_chain
    except ImportError:
        import phase_chain
    return phase_chain


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true', help='search again and write the verified cover')
    args = parser.parse_args()
    rows = make_cover(17, verbose=True)[0] if args.rebuild else _records()[0]
    low = verify_cover(rows)
    if args.rebuild:
        COVER.write_text('[\n'+',\n'.join('  '+json.dumps(x, separators=(',', ':')) for x in rows)+'\n]\n',
                         encoding='utf-8')
    fine=_fine_module()
    finer=fine.make_cover(low-1)[0] if args.rebuild else fine.records()[0]
    start=fine.verify_cover(finer,low-1)
    if args.rebuild:
        fine.COVER.write_text('[\n'+',\n'.join('  '+json.dumps(x,separators=(',',':')) for x in finer)+'\n]\n',
                              encoding='utf-8')
    print(f'{len(finer)} exact intervals from {start} to {low-1}, '
          f'{len(rows)} from {low} to {large_budget.MIN_CERTIFIED-1}, then the quartic certificate.')
    chain=_chain_module()
    first=chain.verify_cover(chain.records(),start-1)
    print(f'Every intermediate integer from {first} to {start-1} passed its phase-chain certificate.')
    print(f'Every integer n >= {first} satisfies n² C_n <= 17/20.')
