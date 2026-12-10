import json
import math
import random
import unittest
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory

from reference import phase_grid
from reference import small_budget_lower as four
from reference import small_budget_lower_5 as five


class SmallBudgetTests(unittest.TestCase):
    def test_four_support_positivity(self):
        a = [[100 if i == j else 7 for j in range(8)] for i in range(8)]
        self.assertEqual(four.check_four_supports(a), math.comb(8, 4))
        for i in range(4, 8):
            for j in range(4, 8):
                a[i][j] = 100 if i == j else -40
        with self.assertRaisesRegex(ValueError, "support"):
            four.check_four_supports(a)

    def test_translating_the_four_slot_witness(self):
        data = json.loads(four.FILE.read_text())
        tests = four.read_tests(data)
        self.assertGreater(16*four.translated_bound(data, tests), F("0.850873"))
        self.assertEqual(four.translated_bound(dict(data, new_cuts=data["base_cuts"],
                                                    new_denominator=data["base_denominator"]), tests),
                         F(data["baseline_bound"]))

    def test_five_support_positivity(self):
        a = [[10**9 if i == j else 37 for j in range(9)] for i in range(9)]
        with TemporaryDirectory() as tmp:
            exe = Path(tmp)/"small_supports"
            five.compile_checker(exe)
            self.assertEqual(five.check_with(exe, a), math.comb(9, 5))
            for i in range(4, 9):
                for j in range(4, 9):
                    a[i][j] = (31 if i == j else -8)*10**7
            with self.assertRaises(ValueError):
                five.check_with(exe, a)

    def test_five_slot_matrix_against_individual_test_functions(self):
        data = json.loads(five.FILE.read_text())
        q, x, b = data["denominator"], data["cuts"], data["centers"]
        m = len(x)
        singles = data["diagonal"].copy()
        tests = []
        for i, j, w in data["off_diagonal"]:
            tests.append(((i,j), w))
            singles[i] -= w
            singles[j] -= w
        tests.extend(((i,), w) for i, w in enumerate(singles))
        self.assertGreaterEqual(min(singles), 0)
        cap = F(data["target_scaled"])/25
        def entry(l, r):
            raw = var = 0
            for ids, w in tests:
                bv = sum(b[i] for i in ids)
                xv = sum(x[i] for i in ids)
                left = q*sum(l <= i for i in ids)-bv
                right = q*sum(r <= i for i in ids)-bv
                raw += w*(left*right-(xv-bv)**2)
                var += w*(q*sum(min(x[i],x[j]) for i in ids for j in ids)-xv*xv)
            return cap.denominator*raw-cap.numerator*var
        # All two-element principal blocks of the actual certificate are
        # positive, so its largest absolute entry is on the diagonal.
        norm = max(entry(i,i) for i in range(m+1))
        mat = five.certificate_matrix(data)
        for l,r in [(0,0),(0,m),(4,19),(m//2,m//2),(m//2,m-1),(m,m)]:
            self.assertEqual(mat[l][r], entry(l,r)*five.LIMIT//norm-(5 if l==r else 0))

    def test_new_tables_and_dispatch(self):
        tables = json.loads((five.HERE/"small_budget_upper.json").read_text())["strategies"]
        for n, cap in [(6,"0.84949704"),(7,"0.84922194"),(8,"0.84954176")]:
            self.assertEqual(n*n*F(tables[str(n)]["variance_bound"]), F(cap))
        for n in (6,7,8,9,16):
            labels, weights = phase_grid.draw(n,[3,0,1,2],order=[2,0,3,1],rng=random.Random(n))
            self.assertEqual(len(labels), n)
            self.assertEqual(len(weights), n)
            self.assertNotIn(1, labels)
            self.assertGreaterEqual(min(weights), 0)
            self.assertAlmostEqual(sum(weights), 1, places=13)
