"""Use an independent exact enumeration over rows, cell overlaps and D rotations."""
from array import array
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import isclose, isfinite
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"reference"))
from branch_sampling import Sampler as Reference
from sampling085 import Sampler


def enumerate_law(n, p):
    base = Reference(n, p)
    laws = [defaultdict(lambda: [F(0)]*(n+1)) for _ in range(2)]
    for c in base.components:
        options = []
        for left, right in zip(c.edges, c.edges[1:]):
            out = []
            for action, (lo, hi) in enumerate(base.intervals):
                width = min(right,hi)-max(left,lo)
                if width>0:
                    out.append((action,F(width,right-left)))
            options.append(out)
        for units, cells, weights in c.rows:
            row_p = F(units*c.mixture_mass, 2*base.row_total*base.mixture_total)
            w = [F(v,base.weight_total) for v in weights]
            for js in (cells, [len(options)-1-i for i in cells]):
                for choices in product(*(options[j] for j in js)):
                    a = tuple(i for i,_ in choices)
                    prob = row_p
                    for _, h in choices:
                        prob *= h
                    csum = laws[0][a]
                    csum[0] += prob
                    for t in range(n):
                        csum[t+1] += prob*w[t]
                    for k in range(n):
                        key = a[k:]+a[:k]
                        dsum = laws[1][key]
                        joint = prob*w[k]
                        dsum[0] += joint
                        for t in range(n):
                            dsum[t+1] += joint*w[(t+k)%n]
    return laws


class SamplingTest(unittest.TestCase):
    def assertClose(self,a,b):
        self.assertTrue(isclose(a,float(b),rel_tol=4e-12,abs_tol=5e-14),(a,b))

    def test_certificate_tuple_laws(self):
        masses=[3,8,5]
        for n in range(2,9):
            with self.subTest(n=n), Sampler(n,3170) as s:
                s.prepare(masses)
                laws=enumerate_law(n,masses)
                for mode,law in zip(("C","D"),laws):
                    total=0
                    representation=[0.]*3
                    first=[0.]*3
                    for a in product(range(3),repeat=n):
                        q,weights=s.query(a,mode)
                        exact=law.get(a)
                        if exact is None:
                            self.assertEqual((q,weights),(0.,(0.,)*n))
                            continue
                        self.assertClose(q,exact[0])
                        self.assertClose(sum(weights),1)
                        for j,w in enumerate(weights):
                            self.assertClose(w,exact[j+1]/exact[0])
                            representation[a[j]]+=q*w
                        total+=q
                        first[a[0]]+=q
                    self.assertClose(total,1)
                    for i,p in enumerate(masses):
                        self.assertClose(representation[i],p/sum(masses))
                        if mode=="D":
                            self.assertClose(first[i],p/sum(masses))
                    # Includes the actual generator, in addition to exhaustive q,w queries.
                    counts=Counter()
                    for _ in range(4000):
                        a,w=s.draw(mode)
                        self.assertIn(a,law)
                        self.assertEqual(w,s.query(a,mode)[1])
                        counts[a]+=1
                    for a,moment in law.items():
                        mu=4000*float(moment[0])
                        self.assertLessEqual(abs(counts[a]-mu),7*(mu+1)**.5)
                for i in range(3):
                    counts=Counter()
                    for _ in range(2500):
                        a,w=s.draw_given_first(i)
                        self.assertEqual(a[0],i)
                        self.assertEqual(w,s.query(a,"D")[1])
                        counts[a]+=1
                    for a,moment in laws[1].items():
                        if a[0]==i:
                            mu=2500*float(moment[0])*sum(masses)/masses[i]
                            self.assertLessEqual(abs(counts[a]-mu),7*(mu+1)**.5)

    def test_fraction_reference_on_larger_action_space(self):
        rng=random.Random(521)
        p=[rng.randrange(1,1000) for _ in range(100)]
        for n in range(2,9):
            r=Reference(n,p)
            with Sampler(n,91) as s:
                s.prepare(p)
                for a in (s.draw()[0],r.draw(rng)[0]):
                    q,w=s.query(a)
                    expect,weights=r.tuple_rule(a)
                    self.assertClose(q,expect)
                    for u,v in zip(w,weights):
                        self.assertClose(u,v)

    def test_large_float32_sort_and_fused_call(self):
        rng = random.Random(871)
        p = array("f", [0 if i%17==0 else rng.choice([1,3,7,18,107,8600]) for i in range(720)])
        for n in (2,5,8):
            ref = Reference(n,p)
            with Sampler(n,713) as fused, Sampler(n,713) as split:
                for mode in ("C","D"):
                    a,w = fused.step(p,mode)
                    self.assertEqual(split.prepare(p).draw(mode),(a,w))
                    if mode=="C":
                        actual,_ = fused.query(a)
                        q,weights = ref.tuple_rule(a)
                        self.assertGreater(q,0)
                        self.assertTrue(isclose(actual,float(q),rel_tol=1e-10))
                        for u,v in zip(w,weights):
                            self.assertClose(u,v)

    def test_general_and_single_slot(self):
        p=[3,1]
        for n in (1,9,10):
            with Sampler(n,192) as s:
                s.prepare(p)
                for mode in ("C","D"):
                    mass=first=mean=variance=0
                    for a in product(range(2),repeat=n):
                        q,w=s.query(a,mode)
                        out=sum(weight for action,weight in zip(a,w) if action==0)
                        mass+=q
                        first+=q*(a[0]==0)
                        mean+=q*out
                        variance+=q*(out-.75)**2
                    self.assertClose(mass,1)
                    self.assertClose(mean,.75)
                    self.assertLessEqual(variance,s.bound(mode)*.75*.25+1e-13)
                    if mode=="D":
                        self.assertClose(first,.75)
                    for _ in range(10):
                        a,w=s.draw(mode)
                        self.assertEqual(s.query(a,mode)[1],w)
                    self.assertEqual(s.draw_given_first(1)[0][0],1)
        with Sampler(512,8) as s:
            s.prepare([1,3,4])
            for mode in ("C","D"):
                a,w=s.draw(mode)
                self.assertEqual(len(a),512)
                self.assertClose(sum(w),1)

    def test_ties_zero_and_tiny_tails(self):
        for p in ([0,1,0], [0,1,1,1,0], array("f",[1.,0.,2.**-145,2.**-70])):
            rare=next(i for i in range(len(p)) if p[i]==min(x for x in p if x))
            for n in (1,2,3,4,5,6,7,8,16):
                with Sampler(n,71) as s:
                    s.prepare(p)
                    for _ in range(5):
                        a,w=s.draw_given_first(rare)
                        self.assertEqual(a[0],rare)
                        q,z=s.query(a,"D")
                        self.assertGreater(q,0)
                        self.assertTrue(all(isfinite(x) and x>=0 for x in w))
                        self.assertEqual(w,z)
                        self.assertClose(sum(w),1)
                    with self.assertRaises(ValueError):
                        s.draw_given_first(next(i for i,x in enumerate(p) if x==0))

    def test_invalid_and_rebind(self):
        for p in ([],[0,0],[-1,2],[float("nan")],[float("inf")]):
            with Sampler(3) as s:
                s.prepare([1,2])
                with self.assertRaises(ValueError):
                    s.prepare(p)
                with self.assertRaises(ValueError):
                    s.draw()
                s.prepare([2,0,1])
                a,w=s.draw()
                self.assertNotIn(1,a)
                self.assertClose(sum(w),1)
        with Sampler(2) as s:
            s.prepare([1,0])
            with self.assertRaises(ValueError):
                s.query([0,2])
            self.assertEqual(s.query([1,0]),(0.,(0.,0.)))
            with self.assertRaises(ValueError):
                s.draw("X")
