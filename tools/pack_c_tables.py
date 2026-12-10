"""Round C candidates to integer tables and certify the smallest 8-decimal cap.

Usage: python tools/pack_c_tables.py candidates/*.npz --out strategies-new.json
Each npz contains cells (row by slot), weights, probs, and edges. The edges
only specify the grid size. The integer law determines the actual cell widths.
NumPy is needed for packing; independent verification uses the standard library.
"""
import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
from verify_bounds import component_moments, verify

SCALE = 10**8


def apportion(values, total):
    """Largest-remainder rounding with a stable tie break."""
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.min(values) < 0 or values.sum() <= 0:
        raise ValueError("invalid masses")
    scaled = (values / values.sum()) * total
    units = np.floor(scaled).astype(np.int64)
    remaining = total - int(units.sum())
    if not 0 <= remaining <= len(units):
        raise ValueError("roundoff exceeded one unit per row entry")
    units[np.argsort(-(scaled - units), kind="stable")[:remaining]] += 1
    return units.tolist()


def rounded_strategy(doc, path):
    with np.load(path, allow_pickle=False) as a:
        cells, weights = a["cells"], a["weights"]
        n = cells.shape[1]
        if cells.shape != weights.shape or len(a["probs"]) != len(cells):
            raise ValueError(f"inconsistent dimensions in {path}")
        rows = [[m, c.tolist(), apportion(w, doc["weight_total"])]
                for m, c, w in zip(apportion(a["probs"], doc["row_total"]), cells, weights)
                if m]
        part = dict(mixture_mass=doc["mixture_total"], cell_count=len(a["edges"]) - 1, rows=rows)
    edges, moment = component_moments(part, n, doc["row_total"], doc["weight_total"])

    # Between off-diagonal grid points the inequality is bilinear. In a
    # diagonal cell the diagonal second moment interpolates linearly, leaving
    # a convex quadratic gap whose only possible interior minimum is its vertex.
    knot_cap = max((moment[i][j] - s*t) / (s*(1-t))
                   for i, s in enumerate(edges[1:-1], start=1)
                   for j, t in enumerate(edges[i:-1], start=i))
    slopes = [(moment[j+1][j+1] - moment[j][j]) / (r-l)
              for j, (l, r) in enumerate(zip(edges, edges[1:]))]

    def diagonal_ok(cap):
        for i, slope in enumerate(slopes):
            v = (slope-cap) / (2*(1-cap))
            if edges[i] < v < edges[i+1]:
                if (1-cap)*v*v + cap*v < moment[i][i] + slope*(v-edges[i]):
                    return False
        return True

    lo = (knot_cap.numerator*SCALE - 1) // knot_cap.denominator
    hi = SCALE  # 1 is valid since these rows have nonnegative normalized weights.
    while hi-lo > 1:
        mid = (hi+lo)//2
        if diagonal_ok(Fraction(mid, SCALE)):
            hi = mid
        else:
            lo = mid
    bound = f"{hi//SCALE}.{hi%SCALE:08d}"
    return n, dict(variance_bound=bound, components=[part])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--base", type=Path, default=ROOT / "reference/strategies.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    doc = json.loads(args.base.read_text())
    selected = {}
    for path in args.candidates:
        n, strategy = rounded_strategy(doc, path)
        if n in selected and selected[n][0] <= strategy["variance_bound"]:
            continue
        selected[n] = (strategy["variance_bound"], path)
        doc["strategies"][str(n)] = strategy
    for n, (bound, path) in sorted(selected.items()):
        knots = verify(doc, n)
        print(f"n={n} bound={bound} knots={knots} source={path.name} PASS", flush=True)
    doc["strategies"] = {str(n): doc["strategies"][str(n)] for n in sorted(map(int, doc["strategies"]))}
    args.out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
