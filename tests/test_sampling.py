"""Use an independent exact enumeration over rows, cell overlaps and D rotations."""
from array import array
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from math import isclose, isfinite, pi, prod, sin
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"reference"))
from branch_sampling import Sampler as Reference
from sampling085 import Sampler


def enumerate_law(n, p, order=None, *, include_d=True):
    base = Reference(n, p, order=order)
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
                    if not include_d:
                        continue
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
        for n in range(2,17):
            r=Reference(n,p)
            with Sampler(n,91) as s:
                s.prepare(p)
                for a in (s.draw()[0],r.draw(rng)[0]):
                    q,w=s.query(a)
                    expect,weights=r.tuple_rule(a)
                    self.assertClose(q,expect)
                    for u,v in zip(w,weights):
                        self.assertClose(u,v)

    def test_certified_c_tables_and_anchored_d(self):
        p, order, f = [7, 0, 3, 11], [2, 1, 3, 0], [-3, 5, 9, 1]
        average = sum(w*y for w,y in zip(p,f))/sum(p)
        variance = sum(w*(y-average)**2 for w,y in zip(p,f))/sum(p)
        for n in range(9,21):
            with self.subTest(n=n), Sampler(n, 2913) as s:
                s.prepare(p, order=order)
                ref = Reference(n, p, order=order)
                self.assertEqual(s.bound(), float(ref.variance_bound))
                self.assertLessEqual(n*n*ref.variance_bound, F(17,20))
                self.assertLess(s.bound(), sin(pi/(2*n))**2)
                law = enumerate_law(n, p, order, include_d=False)[0]
                representation, risk = [0.]*len(p), 0.
                for a, (q, *numerators) in law.items():
                    prob, w = s.query(a)
                    self.assertClose(prob, q)
                    for label, v, numerator in zip(a, w, numerators):
                        self.assertClose(v, numerator/q)
                        representation[label] += prob*v
                    risk += prob*(sum(f[label]*v for label,v in zip(a,w))-average)**2
                self.assertLessEqual(risk, s.bound()*variance + 1e-13)
                self.assertClose(sum(item[0] for item in law.values()), 1)
                for represented, mass in zip(representation, p):
                    self.assertClose(represented, mass/sum(p))
                counts = Counter(s.draw()[0] for _ in range(1500))
                self.assertFalse(set(counts)-set(law))
                for a, (q, *_) in law.items():
                    mu = 1500*float(q)
                    self.assertLessEqual(abs(counts[a]-mu), 7*(mu+1)**.5)
                self.assertEqual(s.bound("D"), s.bound("C"))
                for label in (0,2,3):
                    a, w = s.draw_given_first(label)
                    self.assertEqual(a[0], label)
                    q, posterior = s.query(a, "D")
                    self.assertGreater(q, 0.)
                    self.assertEqual(w, posterior)
                    self.assertAlmostEqual(sum(w), 1)
                # D's masses follow by rotating each C term and weighting
                # the rotation by the conditional expected anchor weight.
                d_mass = defaultdict(float)
                for a,(q,*numerators) in law.items():
                    for k,mass in enumerate(numerators):
                        d_mass[a[k:]+a[:k]] += float(mass)
                first = [0.]*len(p)
                risk = 0.
                for a,expected in d_mass.items():
                    q,w=s.query(a,"D")
                    self.assertClose(q,expected)
                    first[a[0]]+=q
                    risk+=q*(sum(f[i]*v for i,v in zip(a,w))-average)**2
                self.assertLessEqual(risk,s.bound("D")*variance+1e-13)
                for actual,mass in zip(first,p):
                    self.assertClose(actual, mass/sum(p))

    def test_table_overlap_cache_after_reordering_and_collisions(self):
        n = 12
        p = [0.]*260
        for i, value in ((0, 1.), (256, 3.), (1, 4.), (257, 2.)):
            p[i] = value
        with Sampler(n, 34) as s:
            for order in (None, range(260), range(259, -1, -1), None):
                if order is not None:
                    p[256] = 2.**-144
                ref = Reference(n, p, order=order)
                s.prepare(p, order=order)
                for _ in range(3):
                    a, w = s.draw()
                    prob, actual = s.query(a)
                    q, expected = ref.tuple_rule(a)
                    self.assertClose(prob, q)
                    self.assertEqual(w, actual)
                    for u,v in zip(actual,expected):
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


class KnownOrderTest(unittest.TestCase):
    def test_all_tuples_and_variance_in_value_order(self):
        p, order, f = [6, 3, 1], [2, 0, 1], [2, -1, 5]
        mean = sum(v * mass for v, mass in zip(f, p)) / sum(p)
        variance = sum(mass * (v - mean)**2 for v, mass in zip(f, p)) / sum(p)
        for n in range(2, 9):
            laws = enumerate_law(n, p, order)
            with self.subTest(n=n), Sampler(n, 489) as s:
                s.prepare(p, order=order)
                for mode, law in zip(("C","D"), laws):
                    total = var = 0.
                    weighted = [0.]*len(p)
                    first = [0.]*len(p)
                    for a in product(range(len(p)), repeat=n):
                        q, w = s.query(a, mode)
                        if a not in law:
                            self.assertEqual((q,w), (0., (0.,)*n))
                            continue
                        ref = law[a]
                        self.assertTrue(isclose(q,float(ref[0]),rel_tol=4e-12))
                        for j,i in enumerate(a):
                            self.assertAlmostEqual(w[j],float(ref[j+1]/ref[0]),places=12)
                            weighted[i] += q*w[j]
                        first[a[0]] += q
                        total += q
                        var += q*(sum(v*f[i] for v,i in zip(w,a))-mean)**2
                    self.assertAlmostEqual(total,1.)
                    self.assertLessEqual(var,variance*s.bound(mode)+1e-13)
                    for i,mass in enumerate(p):
                        self.assertAlmostEqual(weighted[i],mass/sum(p))
                        if mode=="D":
                            self.assertAlmostEqual(first[i],mass/sum(p))
                    for _ in range(16):
                        a,w=s.draw(mode)
                        self.assertIn(a,law)
                        self.assertEqual(s.query(a,mode)[1],w)
                a,w=s.draw_given_first(2)
                self.assertEqual(a[0],2)
                self.assertEqual(w,s.query(a,"D")[1])

    def test_order_validation_and_legacy_equivalence(self):
        p = [0, 2, 2, 5, 1]
        descending = array("i",[3,1,2,4,0])
        for n in (1,2,5,8,17):
            with Sampler(n,17) as a, Sampler(n,17) as b:
                for mode in ("C","D"):
                    self.assertEqual(a.step(p,mode,order=descending),b.prepare(p).draw(mode))
                for bad in ([3,1,2,4],[3,1,2,4,4],[3,1,2,4,5],[3,1,2,4,-1],
                            [3,1,2.,4,0],[3,1,2,4,2**45]):
                    with self.assertRaises(ValueError):
                        a.step(p,order=bad)
                    with self.assertRaises(ValueError):
                        a.draw()
                a.prepare(p,order=(i for i in [0,1,2,3,4]))
                self.assertNotIn(0,a.draw("D")[0])
                with self.assertRaises(ValueError):
                    a.draw_given_first(0)

    def test_equal_probabilities_arbitrary_values_general_rule(self):
        p,order,f = [1,1,1],[1,2,0],[-2,7,3]
        mean=sum(f)/3
        variance=sum((v-mean)**2 for v in f)/3
        for n in (1,2,9):
            with Sampler(n,136) as s:
                s.prepare(p,order=order)
                for mode in ("C","D"):
                    total=mean_y=var=0.
                    first=[0.]*3
                    for a in product(range(3),repeat=n):
                        prob,w=s.query(a,mode)
                        est=sum(f[i]*v for i,v in zip(a,w))
                        total+=prob
                        mean_y+=prob*est
                        var+=prob*(est-mean)**2
                        first[a[0]]+=prob
                    self.assertAlmostEqual(total,1)
                    self.assertAlmostEqual(mean_y,mean)
                    self.assertLessEqual(var,variance*s.bound(mode)+1e-12)
                    if mode=="D":
                        for value in first:
                            self.assertAlmostEqual(value,1/3)

    def test_tiny_interior_action_crossing_half(self):
        tiny=F(1,2**149)
        order=[0,1,2]
        for n in (1,2,3,4,5,6,7,8,9,16):
            with self.subTest(n=n),Sampler(n,57) as s:
                s.prepare([1,float(tiny),1],order=order)
                for _ in range(10):
                    a,w=s.draw_given_first(1)
                    self.assertEqual(a[0],1)
                    q,z=s.query(a,"D")
                    self.assertGreater(q,0)
                    self.assertEqual(w,z)
                if n<=8:
                    first=sum(s.query((1,)+tail,"D")[0] for tail in product(range(3),repeat=n-1))
                    self.assertTrue(isclose(first,float(tiny/(2+tiny)),rel_tol=5e-12))
                if n in (2,4,8):
                    ref=Reference(n,[1,tiny,1],order=order)
                    # The middle action straddles the 1/2 grid knot.
                    for a in [(1,)+(0,)*(n//2)+(2,)*(n-1-n//2),s.draw_given_first(1)[0]]:
                        q,w=s.query(a)
                        expected,weights=ref.tuple_rule(a)
                        self.assertTrue(isclose(q,float(expected),rel_tol=5e-12))
                        if expected:
                            for u,v in zip(w,weights):
                                self.assertAlmostEqual(u,float(v),places=12)
                if n==1:
                    self.assertTrue(isclose(s.query((1,))[0],float(tiny/(2+tiny)),rel_tol=1e-14))

    def test_two_very_different_scales_and_rebinding(self):
        # The sum mixes an extreme normal float with the smallest subnormal.
        from struct import unpack
        largest=unpack(">f",bytes.fromhex("7f7fffff"))[0]
        p=array("f",[largest,0,2.**-149,largest,2.**-90])
        with Sampler(2,7) as s:
            s.prepare(p,order=range(len(p)))
            rare=sum(s.query((2,j),"D")[0] for j in range(len(p)))
            self.assertTrue(isclose(rare,p[2]/sum(p),rel_tol=4e-12))
            self.assertEqual(s.query((1,2),"D"),(0.,(0.,0.)))
            self.assertEqual(s.draw_given_first(2)[0][0],2)
            self.assertTrue(all(i in (0,1) for i in s.step([3,2],"D")[0]))
            s.prepare(p,order=range(len(p)))
            self.assertEqual(s.draw_given_first(4)[0][0],4)

    def test_posterior_when_tuple_probability_underflows(self):
        for n in (8, 16):
            with self.subTest(n=n):
                self.check_underflow(n)

    def check_underflow(self, n):
        ref = Reference(n,[1])
        component=ref.components[0]
        cells=component.rows[0][1]
        grid=2**18
        midpoints=[round(F(component.edges[j]+component.edges[j+1],
                           2*component.edges[-1])*grid) for j in cells]
        masses=[]
        prev=0
        for mid in midpoints:
            masses.extend([F(mid-prev,grid),F(1,2**149)])
            prev=mid
        masses.append(F(grid-prev,grid))
        order=list(range(len(masses)))
        a=tuple(range(1,len(masses),2))
        q_ref,w_ref=Reference(n,masses,order=order).tuple_rule(a)
        self.assertGreater(q_ref,0)
        self.assertEqual(float(q_ref),0)
        with Sampler(n,19) as s:
            s.prepare([float(x) for x in masses],order=order)
            for mode in (("C","D") if n==8 else ("C",)):
                q,w=s.query(a,mode)
                self.assertEqual(q,0)
                self.assertAlmostEqual(sum(w),1.)
                self.assertTrue(all(0<v<1 for v in w))
                if mode=="C":
                    for u,v in zip(w,w_ref):
                        self.assertAlmostEqual(u,float(v),places=12)


class DistinctTest(unittest.TestCase):
    def test_pair_law_and_forced_generator(self):
        p = [6, 3, 1, 0]
        for order in (None, [2, 0, 3, 1]):
            with Sampler(2, 57, allow_repeats=False) as s:
                s.prepare(p, order=order)
                for mode, law in zip(("C", "D"), enumerate_law(2, p, order)):
                    for i in range(3):
                        marginal = sum(v[0] for a, v in law.items() if a[0] == i)
                        off = sum(v[0] for a, v in law.items() if a[0] == i and a[1] != i)
                        keep = off / marginal
                        for j in range(len(p)):
                            pair = (i, j)
                            q, w = s.query(pair, mode)
                            if i == j or pair not in law:
                                self.assertEqual((q, w), (0., (0., 0.)))
                                continue
                            mass, _, second = law[pair]
                            self.assertAlmostEqual(q, float(mass / keep), places=12)
                            self.assertAlmostEqual(w[1], float(keep * second / mass), places=12)
                            self.assertEqual(sum(w), 1.)
                        if mode == "D":
                            counts = Counter()
                            for _ in range(600):
                                a, w = s.draw_given_first(i)
                                self.assertEqual(a[0], i)
                                self.assertNotEqual(*a)
                                self.assertEqual(w, s.query(a, mode)[1])
                                counts[a[1]] += 1
                            for j in range(3):
                                mu = 600 * s.query((i, j), mode)[0] / float(marginal)
                                self.assertLessEqual(abs(counts[j]-mu), 6*(mu+1)**.5)

    def test_repaired_table_against_all_original_paths(self):
        p, labels, order = [10, 3, 1, 2, 0], range(4), [2, 0, 4, 3, 1]
        n = 3
        with Sampler(n, 132, allow_repeats=False) as s:
            s.prepare(p, order=order)
            for mode, law in zip(("C", "D"), enumerate_law(n, p, order)):
                expected = defaultdict(lambda: [F(0)]*(n+1))
                for raw, moments in law.items():
                    paths = [((), F(1))]
                    for label in raw:
                        following = []
                        for prefix, mass in paths:
                            options = [label] if label not in prefix else [i for i in labels if i not in prefix]
                            following.extend((prefix+(i,), mass/len(options)) for i in options)
                        paths = following
                    for a, mass in paths:
                        entry = expected[a]
                        entry[0] += mass * moments[0]
                        for t, label in enumerate(raw):
                            entry[1+a.index(label)] += mass * moments[t+1]
                weighted, first = [0.]*4, [0.]*4
                for a in product(range(5), repeat=n):
                    q, w = s.query(a, mode)
                    if a not in expected:
                        self.assertEqual((q, w), (0., (0.,)*n))
                        continue
                    mass, *values = expected[a]
                    self.assertAlmostEqual(q, float(mass), places=12)
                    for label, actual, value in zip(a, w, values):
                        self.assertAlmostEqual(actual, float(value/mass), places=12)
                        weighted[label] += q * actual
                    first[a[0]] += q
                for i in labels:
                    self.assertAlmostEqual(weighted[i], p[i]/sum(p))
                    if mode == "D":
                        self.assertAlmostEqual(first[i], p[i]/sum(p))
                counts = Counter()
                for _ in range(1200):
                    a, w = s.draw(mode)
                    self.assertIn(a, expected)
                    self.assertEqual(w, s.query(a, mode)[1])
                    counts[a] += 1
                for a, values in expected.items():
                    mu = 1200 * float(values[0])
                    self.assertLessEqual(abs(counts[a]-mu), 6*(mu+1)**.5)

    def test_distinct_large_tables_against_rational_row_law(self):
        # With nonuniform masses some cells cross several returned labels.
        # Sum all raw-label possibilities for a given distinct tuple, row by row.
        p = [1 + (11*i % 23) for i in range(21)]
        order = [(4*i) % 21 for i in range(21)]
        for n,mode in ((9,"C"),(12,"C"),(16,"C"),(17,"C"),(17,"D"),(20,"D")):
            ref = Reference(n, p, order=order)
            with self.subTest(n=n), Sampler(n, 293, allow_repeats=False) as s:
                s.prepare(p, order=order)
                a, native = s.draw(mode)
                self.assertEqual(len(set(a)), n)
                q, numerators = F(0), [F(0)]*n
                for c in ref.components:
                    options = []
                    for lo, hi in zip(c.edges, c.edges[1:]):
                        options.append([F(max(0, min(hi,ref.intervals[i][1])-max(lo,ref.intervals[i][0])), hi-lo)
                                        for i in a])
                    for units, cells, weights in c.rows:
                        row_mass = F(units*c.mixture_mass, 2*ref.mixture_total*ref.row_total)
                        for js in (cells, [len(options)-1-j for j in cells]):
                            for start in range(n if mode=="D" else 1):
                                mass, post = row_mass * (F(weights[start],ref.weight_total) if mode=="D" else 1), [F(0)]*n
                                for t,j in enumerate(js[start:]+js[:start]):
                                    raw = options[j]
                                    paths = [v / (len(p)-t) for v in raw[:t]]+[raw[t]]
                                    total = sum(paths)
                                    mass *= total
                                    if not mass:
                                        break
                                    for k,v in enumerate(paths):
                                        post[k] += F(weights[(t+start)%n],ref.weight_total)*v/total
                                if mass:
                                    q += mass
                                    for k,v in enumerate(post):
                                        numerators[k] += mass*v
                observed, posterior = s.query(a,mode)
                self.assertTrue(isclose(observed, float(q), rel_tol=5e-12))
                self.assertEqual(native, posterior)
                for w, u in zip(posterior, numerators):
                    self.assertAlmostEqual(w, float(u/q), places=12)

    def test_support_switching_all_budgets_and_precision(self):
        with Sampler(3, 8, allow_repeats=False) as s:
            s.prepare([0, 2, 1])
            for call in (lambda: s.draw(), lambda: s.query([1, 1, 2], "D"),
                         lambda: s.draw_given_first(2), lambda: s.step([0, 2, 1], "D")):
                with self.assertRaisesRegex(ValueError, "positive-mass"):
                    call()
            a, w = s.draw("D", allow_repeats=True)
            self.assertEqual(w, s.query(a, "D", allow_repeats=True)[1])
            self.assertEqual(len(set(s.step([2, 1, 3])[0])), 3)
        for n in (*range(1, 18), 32, 512):
            p = [4.] + [0.03]*n + [0.]
            with self.subTest(n=n), Sampler(n, 12) as s, Sampler(n, 12) as original:
                s.prepare(p)
                original.prepare(p)
                for mode in ("C", "D"):
                    self.assertEqual(s.draw(mode, allow_repeats=True), original.draw(mode))
                for mode in ("C", "D"):
                    a, w = s.step(p, mode, allow_repeats=False)
                    self.assertEqual(len(set(a)), n)
                    self.assertNotIn(len(p)-1, a)
                    self.assertEqual(s.query(a, mode, allow_repeats=False)[1], w)
                    self.assertTrue(all(isfinite(x) and x >= 0 for x in w))
                    self.assertAlmostEqual(sum(w), 1.)
                a, w = s.draw_given_first(n, allow_repeats=False)
                self.assertEqual(a[0], n)
                self.assertEqual(len(set(a)), n)
                self.assertEqual(s.query(a, "D", allow_repeats=False)[1], w)
        tiny = 2.**-149
        with Sampler(2, 23, allow_repeats=False) as s:
            p = [1., tiny, 2.**-100]
            s.prepare(p, order=[2, 1, 0])
            for mode in ("C", "D"):
                mass = [0.]*3
                for a in permutations(range(3), 2):
                    q, w = s.query(a, mode)
                    for label, weight in zip(a, w):
                        mass[label] += q*weight
                for actual, value in zip(mass, p):
                    self.assertTrue(isclose(actual, value/sum(p), rel_tol=1e-12))
            for _ in range(10):
                self.assertNotEqual(*s.draw_given_first(0)[0])
