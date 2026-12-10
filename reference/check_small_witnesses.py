"""Finite monotone examples exceeding 0.85/n² for the supplied C tables, n=4..8.

See large_budget.md for the policy construction and the posterior variance
calculation. The printed lower bounds are rounded down using integer arithmetic.
"""
import json
from fractions import Fraction
from itertools import accumulate
from math import gcd, prod
from pathlib import Path


COMMON_CUT = Fraction(2, 7)
TOP_ACTIONS = 64
SIZES = range(4, 9)
SCALE = 10**15


def component_boxes(doc, component, n, unit=1):
    cells = component['cell_count']
    rows, mass = {}, [0] * cells
    for p, locations, w in component['rows']:
        for loc in (tuple(locations), tuple(cells - 1 - j for j in locations)):
            count, moments = rows.setdefault(loc, [0, [0] * n])
            rows[loc][0] = count + p
            for i, (j, value) in enumerate(zip(loc, w)):
                moments[i] += p * value
                mass[j] += p * value
    # Scale the quantile axis up by a common denominator for all components.
    edges = [0, *(x * unit for x in accumulate(mass))]
    if edges[-1] != 2 * doc['row_total'] * doc['weight_total'] * unit:
        raise ValueError('invalid grid')
    boxes = []
    for loc, (count, moments) in rows.items():
        box = [(edges[j], edges[j + 1]) for j in loc]
        p = Fraction(count * component['mixture_mass'], 2 * doc['row_total'] * doc['mixture_total'])
        w = [Fraction(z, count * doc['weight_total']) for z in moments]
        density = p / prod(right - left for left, right in box)
        boxes.append((box, p, density, w))
    return boxes


def squared_error(box, w, cut, target):
    inside = [Fraction(max(0, min(right, cut) - left), right - left) for left, right in box]
    mean = sum(x * u for x, u in zip(w, inside))
    return (mean - target)**2 + sum(x*x*u*(1-u) for x, u in zip(w, inside))


def floor_scaled(x):
    return (SCALE * x.numerator) // x.denominator


def lower_bound(doc, n, k=TOP_ACTIONS):
    # The first k labels have mass 2/(7k) each. The next 5k have mass 1/(7k).
    s = COMMON_CUT
    grid = 2 * doc['row_total'] * doc['weight_total']
    unit = 7*k // gcd(7*k, grid)
    step = (grid * unit) // (7*k)
    cut = 2*k*step
    rows = [row for c in doc['strategies'][str(n)]['components']
            for row in component_boxes(doc, c, n, unit)]
    factor = n*n / (s * (1 - s))
    # Within each box, slot positions are independent and weights are fixed.
    result = sum(floor_scaled(factor * p * squared_error(box, w, cut, s))
                 for box, p, _, w in rows)

    def expand(l, r):
        dl = step * (2 if l < cut else 1)
        dr = step * (2 if r <= cut else 1)
        return (l // dl) * dl, ((r + dr - 1) // dr) * dr

    boxes = [([expand(l, r) for l, r in box], d, w) for box, _, d, w in rows]
    boxes.sort(key=lambda row: row[0][0][0])
    for j, (box, a, w) in enumerate(boxes):
        for i in range(j + 1, len(boxes)):
            other, b, z = boxes[i]
            if other[0][0] >= box[0][1]:
                break
            if not all(l < v and u < r for (l, r), (u, v) in zip(box, other)):
                continue
            intersection = [(max(l, u), min(r, v)) for (l, r), (u, v) in zip(box, other)]
            volume = prod(r - l for l, r in intersection)
            diff = [x - y for x, y in zip(w, z)]
            # Per-label densities are cell averages and cannot exceed a,b.
            loss = volume * (a*b/(a+b)) * squared_error(intersection, diff, cut, 0)
            result += floor_scaled(-factor * loss)
    return Fraction(result, SCALE)


if __name__ == '__main__':
    data = json.loads(Path(__file__).with_name('strategies.json').read_text(encoding='utf-8'))
    print(f'One policy on {6*TOP_ACTIONS} actions, f=1 on its first {TOP_ACTIONS} actions.')
    for n in SIZES:
        lower = lower_bound(data, n)
        if lower <= Fraction(17, 20):
            raise ArithmeticError(f'n={n}: witness no longer exceeds 0.85')
        digits = (lower.numerator * 10**8) // lower.denominator
        print(f'n={n}  cut={COMMON_CUT}  scaled ratio >= {digits // 10**8}.{digits % 10**8:08d}')
