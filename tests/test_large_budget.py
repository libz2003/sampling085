import json
import math
import random
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from reference import check_small_witnesses as small
from reference import large_budget as large
from reference.branch_sampling import Sampler as ExactTableSampler


class LargeBudgetTests(unittest.TestCase):
    def test_all_budget_certificate(self):
        s, q, intervals = large.verify_budget()
        self.assertLessEqual(F(s, q), F(99242, 100000))
        self.assertGreater(intervals, 0)

    def test_contiguous_exact_layout_and_local_risk(self):
        for n in [100_000, 100_001, 100_513, 103_471, 134_999, 135_000, 500_000]:
            last, used = F(0), 0
            for l, r, k in large.layout(n):
                self.assertEqual(l, last)
                self.assertGreater(r, l)
                last = r
                used += k + 1
                if k:
                    bound = (r - l)**2 / (12 * k*k * l * (1-r))
                else:
                    if 2*l >= 1:
                        l, r = 1-r, 1-l
                    product = l*r
                    root = F(math.isqrt(product.numerator), math.isqrt(product.denominator))
                    self.assertEqual(root**2, product)
                    bound = (l + r - 2*root) / (1-r)
                self.assertLessEqual(n*n * bound, F(17, 20))
            self.assertEqual((last, used), (1, n))

    def test_phase_posterior_and_unbiasedness(self):
        # These cut points correspond to phases 1/2, 1/4, 3/4 in slots 0,1,2.
        cuts = [F(1, 16), F(3, 8), F(63, 64)]
        edges = [0, *cuts, 1]
        ids = list(range(4))
        mass = [0.0] * 4
        for i in range(4):
            draw = lambda u: large._draw_block(F(0), F(1), 2, u, cuts, ids)
            u = (2*i + 1)/8
            actions, weights = draw(u)
            x = [u*u/4, 0.25 + u/2, 1 - (1-u)**2/4]
            self.assertEqual(actions, [sum(pos >= s for s in cuts) for pos in x])
            self.assertEqual(weights, [u/2, 0.5, (1-u)/2])
            self.assertEqual(draw(u + 1/32), (actions, weights))
            for a, w in zip(actions, weights):
                mass[a] += w/4
        self.assertEqual(mass, [r-l for l, r in zip(edges, edges[1:])])

    def test_draw_and_zero_probability(self):
        a, w = large.draw(100_000, [2, 0, 3, 1], order=[2, 3, 1, 0], rng=random.Random(57))
        self.assertEqual((len(a), len(w)), (100_000, 100_000))
        self.assertEqual(set(a), {0, 2, 3})
        self.assertGreater(min(w), 0)
        self.assertAlmostEqual(math.fsum(w), 1.0, places=15)

    def test_table_witnesses(self):
        path = Path(__file__).resolve().parents[1] / 'reference' / 'strategies.json'
        doc = json.loads(path.read_text(encoding='utf-8'))
        for n in small.SIZES:
            self.assertGreater(small.lower_bound(doc, n), F(17, 20))

    def test_witness_method_against_exact_label_enumeration(self):
        # Duplicate rows, reflected rows and two overlapping components.
        doc = {'row_total': 2, 'weight_total': 6, 'mixture_total': 4, 'strategies': {'2': {
            'variance_bound': '1', 'components': [
                {'mixture_mass': 3, 'cell_count': 2, 'rows': [[1, [0, 1], [5, 1]], [1, [0, 1], [2, 4]]]},
                {'mixture_mass': 1, 'cell_count': 3, 'rows': [[1, [0, 1], [4, 2]], [1, [2, 0], [3, 3]]]},
            ]}}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'toy.json'
            path.write_text(json.dumps(doc), encoding='utf-8')
            k, s = 2, small.COMMON_CUT
            sampler = ExactTableSampler(2, [2]*k + [1]*(5*k), tables=path)
            var = F(0)
            for actions in product(range(6*k), repeat=2):
                q, weights = sampler.tuple_rule(actions)
                if q:
                    value = sum(w for a, w in zip(actions, weights) if a < k)
                    var += q * (value-s)**2
            actual = 4*var/(s*(1-s))
            lower = small.lower_bound(doc, 2, k)
            self.assertLess(lower, actual)
            self.assertLess(actual - lower, F(1, 100))


if __name__ == '__main__':
    unittest.main()
