"""Verify the supplied table bounds using integers and fractions. Python 3.9+."""
import argparse
import json
from decimal import Decimal
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

try:
    from .branch_sampling import table_path
except ImportError:
    from branch_sampling import table_path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def component_moments(component, n, row_total, weight_total):
    k = component["cell_count"]
    mass = [0] * k
    second = [[0] * k for _ in range(k)]
    row_sum = 0
    for probability, cells, weights in component["rows"]:
        require(probability > 0 and len(cells) == len(weights) == n, "invalid row")
        require(len(set(cells)) == n and all(0 <= j < k for j in cells), "invalid cells")
        require(min(weights) > 0 and sum(weights) == weight_total, "invalid weights")
        row_sum += probability
        for locations in (cells, [k - 1 - j for j in cells]):
            for j, wj in zip(locations, weights):
                mass[j] += probability * wj
                for h, wh in zip(locations, weights):
                    second[j][h] += probability * wj * wh
    require(row_sum == row_total and min(mass) > 0, "invalid bin mass")
    mass_denominator = 2 * row_total * weight_total
    edges = [Fraction(0)]
    for value in mass:
        edges.append(edges[-1] + Fraction(value, mass_denominator))
    require(edges[-1] == 1, "total length differs from one")
    product_denominator = mass_denominator * weight_total
    moment = [[Fraction(0)] * (k + 1) for _ in range(k + 1)]
    for i, row in enumerate(second):
        cumulative = 0
        for j, value in enumerate(row):
            cumulative += value
            moment[i + 1][j + 1] = moment[i][j + 1] + Fraction(cumulative, product_denominator)
    require(moment[-1] == edges, "marginal identity failed")
    return edges, moment


def resample_tables(tables, grid):
    prepared = []
    for probability, edges, moment in tables:
        cells = [min(bisect_right(edges, t) - 1, len(edges) - 2) for t in grid]
        fractions = [(t - edges[i]) / (edges[i + 1] - edges[i]) for t, i in zip(grid, cells)]
        prepared.append((probability, cells, fractions, moment))
    return prepared


def second_moment_at(i, j, prepared):
    total = 0
    for probability, cells, fractions, p in prepared:
        a, b = cells[i], cells[j]
        u, v = fractions[i], fractions[j]
        if a == b:
            value = (1 - v) * p[a][a] + (v - u) * p[a][a + 1] + u * p[a + 1][a + 1]
        else:
            left = (1 - u) * p[a][b] + u * p[a + 1][b]
            right = (1 - u) * p[a][b + 1] + u * p[a + 1][b + 1]
            value = (1 - v) * left + v * right
        total += probability * value
    return total


def verify(doc, n):
    strategy = doc["strategies"][str(n)]
    cap = Fraction(strategy["variance_bound"])
    require(0 < cap < 1, "invalid bound")
    tables = []
    for component in strategy["components"]:
        probability = Fraction(component["mixture_mass"], doc["mixture_total"])
        require(probability > 0, "invalid mixture probability")
        edges, moment = component_moments(component, n, doc["row_total"], doc["weight_total"])
        tables.append((probability, edges, moment))
    require(sum(lam for lam, _, _ in tables) == 1, "mixture probabilities must sum to one")
    grid = sorted({t for _, edges, _ in tables for t in edges})
    prepared = resample_tables(tables, grid)
    diagonal = []
    for i, s in enumerate(grid):
        for j in range(i, len(grid)):
            t = grid[j]
            product = second_moment_at(i, j, prepared)
            require(product - s * t <= cap * s * (1 - t), f"failed grid pair {i},{j}")
            if i == j:
                diagonal.append(product)
    for j, left in enumerate(grid[:-1]):
        right = grid[j + 1]
        slope = (diagonal[j + 1] - diagonal[j]) / (right - left)
        vertex = (slope - cap) / (2 * (1 - cap))
        if left < vertex < right:
            gap = (1 - cap) * vertex**2 + cap * vertex - diagonal[j] - slope * (vertex - left)
            require(gap >= 0, f"failed within cell {j}")
    return len(grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="*", help="one or more sizes, default all tables")
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--max-scaled", type=Fraction, metavar="R",
                        help="also require size² × the certified bound <= R, using exact arithmetic")
    args = parser.parse_args()
    data = json.loads(args.tables.read_text(encoding="utf-8")) if args.tables else None
    sizes = args.n or (sorted(map(int, data["strategies"])) if data else range(2,21))
    for size in sizes:
        if args.tables is None:
            data = json.loads(table_path(size).read_text(encoding="utf-8"))
        grid_points = verify(data, size)
        bound = data["strategies"][str(size)]["variance_bound"]
        scaled = ""
        if args.max_scaled is not None:
            require(size**2 * Fraction(bound) <= args.max_scaled,
                    f"n={size} exceeds the requested scaled bound {args.max_scaled}")
            scaled = f"  n²U={size**2 * Decimal(bound)}"
        print(f"n={size}  bound={bound}{scaled}  knots={grid_points}  PASS", flush=True)
