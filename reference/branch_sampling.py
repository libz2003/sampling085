"""Exact C sampler for the budgets in strategies.json. Python 3.9+, standard library."""
import json
import math
import operator
import random
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

DEFAULT_TABLES = Path(__file__).with_name("strategies.json")


def table_path(n):
    name = ("small_budget_upper.json" if 6 <= n <= 8 else
            "phase_small_tables.json" if 17 <= n <= 20 else DEFAULT_TABLES.name)
    return DEFAULT_TABLES.with_name(name)


@dataclass
class Component:
    mixture_mass: int
    edges: list
    rows: list
    row_cumulative: list


class Sampler:
    """Action labels are original zero-based indices. Relative masses may be rational or decimal."""

    def __init__(self, n, p, tables=None, *, order=None):
        masses = [Fraction(str(value)) for value in p]
        total = sum(masses)
        if not masses or min(masses) < 0 or total <= 0:
            raise ValueError("Supply nonnegative masses with positive total.")
        if tables is None:
            tables = table_path(n)
        data = json.loads(Path(tables).read_text(encoding="utf-8"))
        if str(n) not in data["strategies"]:
            raise ValueError(f"No C table for n={n}.")
        self.n = n
        if order is None:
            self.order = sorted(range(len(masses)), key=lambda i: (-masses[i], i))
        else:
            self.order = list(map(operator.index, order))
            if sorted(self.order) != list(range(len(masses))):
                raise ValueError("order must be a permutation of the action IDs")
        probabilities = [masses[i] / total for i in self.order]
        strategy = data["strategies"][str(n)]
        self.variance_bound = Fraction(strategy["variance_bound"])
        self.mixture_total = data["mixture_total"]
        self.row_total = data["row_total"]
        self.weight_total = data["weight_total"]
        bin_denominator = 2 * self.row_total * self.weight_total
        # The shared integer grid makes the discrete sampling law exact.
        common = bin_denominator
        for prob in probabilities:
            common = math.lcm(common, prob.denominator)
        self.ends = list(accumulate(int(prob * common) for prob in probabilities))
        self.intervals = [None] * len(masses)
        left = 0
        for action, right in zip(self.order, self.ends):
            self.intervals[action] = (left, right)
            left = right
        self.components = []
        for item in strategy["components"]:
            k, rows = item["cell_count"], item["rows"]
            lengths = [0] * k
            for mass, cells, weights in rows:
                for j, weight in zip(cells, weights):
                    amount = mass * weight
                    lengths[j] += amount
                    lengths[k - 1 - j] += amount
            scale = common // bin_denominator
            edges = [0] + list(accumulate(v * scale for v in lengths))
            if edges[-1] != common or any(v <= 0 for v in lengths):
                raise ValueError("Invalid bin lengths.")
            self.components.append(Component(item["mixture_mass"], edges, rows,
                                             list(accumulate(row[0] for row in rows))))
        self.component_cumulative = list(accumulate(c.mixture_mass for c in self.components))

    def draw(self, rng=None, *, tuple_weights=False):
        """Return (action tuple, weight tuple). Set tuple_weights for weights determined by actions alone."""
        if rng is None:
            rng = random
        h = bisect_right(self.component_cumulative, rng.randrange(self.mixture_total))
        component = self.components[h]
        row = bisect_right(component.row_cumulative, rng.randrange(self.row_total))
        _, cells, weights = component.rows[row]
        if rng.randrange(2):
            cells = [len(component.edges) - 2 - j for j in cells]
        actions = []
        for j in cells:
            position = rng.randrange(component.edges[j], component.edges[j + 1])
            actions.append(self.order[bisect_right(self.ends, position)])
        actions = tuple(actions)
        if tuple_weights:
            return actions, self.tuple_rule(actions)[1]
        return actions, tuple(Fraction(w, self.weight_total) for w in weights)

    def tuple_rule(self, actions):
        """Exact (q(actions), conditional weights); return (0, None) for a zero-probability tuple."""
        actions = tuple(actions)
        if len(actions) != self.n or any(i not in range(len(self.order)) for i in actions):
            raise ValueError("Invalid action tuple.")
        intervals = [self.intervals[i] for i in actions]
        probability = Fraction(0)
        weighted = [Fraction(0) for _ in actions]
        for component in self.components:
            e = component.edges
            k = len(e) - 1
            overlaps = []
            for left, right in intervals:
                overlaps.append([Fraction(max(0, min(right, b) - max(left, a)), b - a)
                                 for a, b in zip(e, e[1:])])
            factor = Fraction(component.mixture_mass, 2 * self.mixture_total * self.row_total)
            for mass, cells, weights in component.rows:
                for reflected in (False, True):
                    joint = factor * mass
                    for j, by_cell in zip(cells, overlaps):
                        joint *= by_cell[k - 1 - j if reflected else j]
                        if joint == 0:
                            break
                    if joint:
                        probability += joint
                        for r, weight in enumerate(weights):
                            weighted[r] += joint * weight
        if not probability:
            return Fraction(0), None
        divisor = probability * self.weight_total
        return probability, tuple(v / divisor for v in weighted)


if __name__ == "__main__":
    rule = Sampler(2, ["1/2", "3/10", "1/5"])
    actions, weights = rule.draw(random.Random(17), tuple_weights=True)
    print("actions =", actions, "weights =", tuple(float(v) for v in weights))
    q, weights = rule.tuple_rule((0, 2))
    print("q(0,2) =", float(q), "w(0,2) =", tuple(float(v) for v in weights))
