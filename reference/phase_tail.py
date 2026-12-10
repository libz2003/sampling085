"""One-sided prefix covariance certificates and the small samplers they verify."""
from bisect import bisect_right
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
import json


@lru_cache(maxsize=1)
def data():
    return json.loads(Path(__file__).with_name('phase_tail_tables.json').read_text(encoding='utf-8'))


def moments(table, den):
    k = table['cells']
    masses = [0]*k
    z = [[0]*(k+1) for _ in range(k+1)]
    total = 0
    for q, cells, w in table['rows']:
        if not (q > 0 and cells == sorted(set(cells)) and 0 <= cells[0] <= cells[-1] < k
                and len(w) == len(cells) == table['slots'] and min(w) > 0 and sum(w) == den):
            raise ValueError('invalid tail row')
        total += q
        for i, u in zip(cells, w):
            masses[i] += q*u
            for j, v in zip(cells, w):
                z[i+1][j+1] += q*u*v
    if total != den or min(masses) <= 0:
        raise ValueError('invalid tail masses')
    for i in range(1,k+1):
        for j in range(1,k+1):
            z[i][j] += z[i][j-1]+z[i-1][j]-z[i-1][j-1]
    return [0,*accumulate(masses)], z


def verifies(e, z, den, cap):
    # E[S(s)S(t)] <= st + cap*s. Coordinates e have denominator den²,
    # and cross moments z have denominator den³.
    a, b = cap.numerator, cap.denominator
    for i, x in enumerate(e):
        for j in range(i,len(e)):
            if z[i][j]*den*b > x*(e[j]*b+a*den**2):
                return False
    for i, (l, r) in enumerate(zip(e,e[1:])):
        slope = F(z[i+1][i+1]-z[i][i], den*(r-l))
        s = (slope-cap)/2
        left = F(l,den**2)
        if left < s < F(r,den**2):
            if s*s+cap*s < F(z[i][i],den**3)+slope*(s-left):
                return False
    return True


def verify_tables():
    doc = data()
    for key, t in doc['tables'].items():
        if t['slots'] != int(key):
            raise ValueError('wrong tail budget')
        e, z = moments(t, doc['den'])
        if not verifies(e, z, doc['den'], F(t['cap'])):
            raise ValueError(f'tail certificate failed at m={key}')
    return {int(k):F(t['cap']) for k,t in doc['tables'].items()}


@lru_cache(maxsize=None)
def _law(m):
    doc = data()
    t, den = doc['tables'][str(m)], doc['den']
    masses = [0]*t['cells']
    for q,c,w in t['rows']:
        for j,v in zip(c,w):
            masses[j] += q*v
    return den, [0,*accumulate(masses)], t['rows'], list(accumulate(r[0] for r in t['rows']))


def sample(m, a, reverse, cuts2, ids, rng, grid, *, integer_draw=False):
    """Return action ranks in global quantile order and label-only weights."""
    den, edges, rows, probs = _law(m)
    scale = den**2
    row = rows[bisect_right(probs, rng.randrange(den))]
    def cell(j):
        l, r = edges[j],edges[j+1]
        if reverse:
            return F(grid)-F(a*r,scale), F(grid)-F(a*l,scale)
        return F(a*l,scale), F(a*r,scale)
    bounds = [cell(j) for j in range(len(edges)-1)]
    ranks = []
    if integer_draw:
        from math import lcm
        common=lcm(*[F(x).denominator for pair in bounds for x in pair],
                   *[(F(x)/2).denominator for x in cuts2])
        ends=[int(F(x)*common/2) for x in cuts2]
    for j in row[1]:
        l,r = bounds[j]
        if integer_draw:
            ranks.append(bisect_right(ends,rng.randrange(int(l*common),int(r*common))))
        else:
            ranks.append(bisect_right(cuts2,2*(l+(r-l)*F(rng.random()))))
    # Each row likelihood is proportional to the product of its overlaps with
    # the observed action intervals. Shared factors cancel on normalization.
    cached = {}
    likes = F(0)
    accum = [F(0)]*m
    for q,c,w in rows:
        term = F(q)
        for rank,j in zip(ranks,c):
            key = (rank,j)
            if key not in cached:
                l,r = bounds[j]
                L = cuts2[rank-1]/2 if rank else 0
                R = cuts2[rank]/2 if rank < len(cuts2) else grid
                cached[key] = max(F(0),min(r,R)-max(l,L))/(r-l)
            term *= cached[key]
            if not term:
                break
        if term:
            likes += term
            for i,v in enumerate(w):
                accum[i] += term*v
    if not likes:
        raise ArithmeticError('sampled a zero-probability tail tuple')
    weights = [float(v*a/(likes*den*grid)) for v in accum]
    labels = [ids[j] for j in ranks]
    return (labels[::-1],weights[::-1]) if reverse else (labels,weights)
