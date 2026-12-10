"""Compare the native large-budget laws against the previous independent implementation."""
from collections import Counter
from fractions import Fraction as F
from math import fsum, isclose, sqrt
import heapq
import os
import unittest
from unittest.mock import patch

from reference import phase_fine, phase_grid
from reference.runtime import LargeSampler
from reference.runtime_rows import Policy, adjacent_rows
from sampling085 import Sampler


class NativeLargeTests(unittest.TestCase):
    def test_invalid_large_request_before_output_allocation(self):
        with Sampler(2**31 - 2, 41) as sampler:
            with self.assertRaises(ValueError):
                sampler.draw()
            with self.assertRaisesRegex(ValueError, "distinct"):
                sampler.step([1., 2.], "D", allow_repeats=False)
            with self.assertRaises(ValueError):
                sampler.draw_given_first(2)
            sampler.close()
            with self.assertRaises(ValueError):
                sampler.draw_given_first(0)

    def assert_law(self, native, oracle, a, mode):
        name = 'D' if mode & 1 else 'C'
        q, w = native.query(a, name, allow_repeats=not mode & 2)
        expected, posterior = oracle.query(a, mode)
        self.assertTrue(isclose(q, expected, rel_tol=4e-11, abs_tol=1e-319), (q,expected))
        for x,y in zip(w,posterior):
            self.assertTrue(isclose(x,y,rel_tol=4e-11,abs_tol=2e-16),(x,y))
        self.assertAlmostEqual(fsum(w),1.,places=12)

    def test_independent_likelihoods_in_both_directions(self):
        for n in (21, 82, 83, 139, 235, 659, 1329):
            p = [float(1+j%5) for j in range(n+3)]
            order = list(reversed(range(len(p))))
            old = LargeSampler(n,915)
            old.prepare(p,order)
            with self.subTest(n=n), Sampler(n,732) as new:
                new.prepare(p,order=order)
                for mode in range(4):
                    name = 'D' if mode&1 else 'C'
                    a,_ = new.draw(name,allow_repeats=not mode&2)
                    self.assert_law(new,old,a,mode)
                    a,_ = old.draw(mode)
                    self.assert_law(new,old,a,mode)

    def test_draw_frequencies_and_anchor_marginal(self):
        n=21
        # Group all nonzero IDs into one observation in the exact two-label law.
        # The production sampler sees n+1 positive actions and samples the row table.
        p=[21]+[1]*21
        reference=adjacent_rows(n)
        binary=Policy([1,1])
        expected={}
        for count in range(n+1):
            ((q,_),)=reference.evidence([0]*count+[1]*(n-count),binary)
            if q:
                expected[count]=float(q)
        with Sampler(n,540) as sampler:
            sampler.prepare(p,order=range(len(p)))
            for mode in ('C','D'):
                seen,first=Counter(),0
                draws=1800
                for _ in range(draws):
                    a,w=sampler.draw(mode)
                    seen[a.count(0)]+=1
                    first+=int(a[0]==0)
                self.assertFalse(set(seen)-set(expected))
                for count,q in expected.items():
                    self.assertLess(abs(seen[count]-draws*q),6*sqrt(draws*q*(1-q)+1))
                if mode=='D':
                    self.assertLess(abs(first-draws/2),6*sqrt(draws/4))

    def test_joint_tail_anchors_across_precision_changes(self):
        n = 83
        order = range(n + 5)
        with Sampler(n, 641) as sampler:
            for edge_mass in (1., 2.**-149, 1.):
                p = [edge_mass] + [1.] * (len(order) - 2) + [edge_mass]
                oracle = LargeSampler(n, 23)
                oracle.prepare(p, order)
                sampler.prepare(p, order=order)
                for first in (0, len(order) - 1):
                    a, w = sampler.draw_given_first(first, allow_repeats=False)
                    self.assertEqual(a[0], first)
                    self.assertGreater(w[0], 0.)
                    self.assert_law(sampler, oracle, a, 3)

    def test_rare_anchor_at_right_end_of_continuous_phase_group(self):
        n=659
        rows,_=phase_fine.records()
        _,_,*args=rows[0]
        grid,*_=phase_fine.prepared(*args)
        end=F(grid[-1],phase_grid.GRID)
        tiny=F(1,2**140)
        def powers(x):
            return [F(1<<j,x.denominator) for j in range(x.numerator.bit_length()) if x.numerator>>j&1]
        left=[-x for x in powers(end-tiny)]
        right=powers(1-end)
        heapq.heapify(left)
        while len(left)+len(right)+1<=n:
            half=heapq.heappop(left)/2
            heapq.heappush(left,half)
            heapq.heappush(left,half)
        anchor=len(left)
        p=[float(-x) for x in left]+[float(tiny)]+list(map(float,right))
        order=range(len(p))
        old=LargeSampler(n,13)
        old.prepare(p,order)
        with patch.dict(os.environ,{'SAMPLING085_PYTHON':'/missing/python'}),Sampler(n,458) as new:
            new.prepare(p,order=order)
            for repeats in (True,False):
                a,w=new.draw_given_first(anchor,allow_repeats=repeats)
                self.assertEqual(a[0],anchor)
                self.assertGreater(w[0],0)
                self.assert_law(new,old,a,1 if repeats else 3)

    def test_underflow_keeps_conditional_weights(self):
        # A large independent collection of phase blocks makes joint probabilities
        # underflow before any of the individual conditional weights do.
        n=100000
        p=[1+(i%7) for i in range(n+3)]
        with Sampler(n,772) as new:
            new.prepare(p)
            a,w=new.draw('D',allow_repeats=False)
            q,v=new.query(a,'D',allow_repeats=False)
            self.assertEqual(q,0.)
            self.assertEqual(w,v)
            self.assertEqual(len(set(a)),n)
            self.assertAlmostEqual(fsum(w),1.,places=12)
