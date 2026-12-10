"""Regression tests for certified dispatch, size-biased anchors and tuple-only weights."""
import ctypes as ct
import itertools
import math
import random
import unittest
from collections import Counter, defaultdict
from fractions import Fraction as F

from reference import adjacent_bins, phase_chain as pc
from reference.runtime import Spelling, repeated_order, read_repeated_order
from reference.runtime_chain import Chain, Transition
from reference.runtime_grid import ContinuousBlock, D
from reference.runtime_rows import Policy, RowLaw, Rows, Scale, adjacent_rows
from sampling085 import Sampler, _lib


class PublishedTests(unittest.TestCase):
    def test_bound_in_every_mode_and_range(self):
        for n in [*range(6,660), 1328,1329,99999,100000,135000,10**8,2**31-2]:
            bounds=[_lib.s85_bound(n,mode) for mode in range(4)]
            self.assertEqual(bounds,[bounds[0]]*4)
            self.assertLessEqual(n*n*bounds[0],0.85+2e-16)

    def test_distinct_encoding_and_constant_layout_markers(self):
        rng=random.Random(283)
        for n in [*range(21,70),139,659,1329]:
            codes=n-3 if n>=659 else 1
            spelling=Spelling(n,codes)
            counts=Counter(rng.randrange(n//3) for _ in range(n))
            t=sorted(counts.elements())
            for anchor in (None,t[-1]):
                for code in {0,codes-1}:
                    a=spelling.encode(counts,code,anchor)
                    self.assertEqual(len(set(a)),n)
                    self.assertEqual(spelling.decode(a,anchor is not None),(t,code))
                    if anchor is not None:
                        self.assertEqual(a[0],anchor)
            m=n-1
            for t in [[4]*m, sorted(rng.randrange(4) for _ in range(m))]:
                for c in (0,m-4,m-3,m-2,m-1):
                    a=repeated_order(t,c,7)
                    self.assertEqual(read_repeated_order(a,7,m),(t,c))

    def test_adjacent_law_against_independent_exact_reference(self):
        n=21
        original=adjacent_bins.Sampler(adjacent_bins.load(n),[1,2],order=[0,1])
        law=adjacent_rows(n)
        policy=Policy([1,2])
        total=mean=second=F(0)
        first=[F(0),F(0)]
        for j in range(n+1):
            t=[0]*j+[1]*(n-j)
            (q,mom),=law.evidence(t,policy)
            probability=weighted=F(0)
            for a in {tuple(t),tuple(reversed(t))}:
                old,w=original.tuple_rule(a)
                probability+=old
                if old:
                    weighted+=old*sum(v for rank,v in zip(a,w) if rank==0)
            self.assertEqual(q,probability)
            self.assertEqual(sum(mom[:j]),weighted)
            if q:
                self.assertEqual(sum(mom),q)
                total+=q
                mean+=weighted
                second+=weighted**2/q
                first[0]+=weighted
                first[1]+=q-weighted
        self.assertEqual((total,mean,first),(1,F(1,3),[F(1,3),F(2,3)]))
        self.assertLessEqual(second-mean**2,F(849857,10**6*n*n)*mean*(1-mean))

    def test_chain_joint_and_conditional_generation_by_enumeration(self):
        # Two end strata and two central transitions with two reversible phases.
        m=[pc.Q//4,pc.Q//2,3*pc.Q//4]
        u=[0,pc.Q//32,0]
        h=[None,F(1),None]
        chain=Chain.__new__(Chain)
        chain.k,chain.m=2,1
        chain.edges=[F(x,pc.Q) for x in m]
        law=RowLaw([(1,[0],[1])],[F(0),F(1)],1,1)
        scale=Scale(F(1,4))
        chain.tail=Rows([law,law],[scale,scale])
        chain.transitions=[Transition(2,m[i],m[i+1],u[i],u[i+1],h[i],h[i+1]) for i in range(2)]
        p=Policy([3,4,2])
        reverse=Policy([2,4,3])
        def observation(lo,hi):
            return [(i,max(0,min(hi,r)-max(lo,l))/(hi-lo)) for i,(l,r) in enumerate(zip(p.edges,p.edges[1:]))
                    if min(hi,r)>max(lo,l)]
        oracle=defaultdict(lambda:[F(0)]*5)
        for path in itertools.product(range(2),repeat=3):
            prob=F(1,2)
            w=[F(1,4)]
            options=[observation(0,F(1,4))]
            for i,t in enumerate(chain.transitions):
                j,entry=next((j,e) for j,group in enumerate(t.groups) for e in group if e[:2]==path[i:i+2])
                prob*=F(entry[2],t.T)
                w.append(F(entry[3],pc.Q))
                options.append(observation(*t.edges[j:j+2]))
            options.append(observation(F(3,4),1))
            w.append(F(1,4))
            for obs in itertools.product(*options):
                a,v=zip(*obs)
                mass=prob*math.prod(v)
                oracle[a][0]+=mass
                for i,x in enumerate(w,1):
                    oracle[a][i]+=mass*x
        self.assertEqual(sum(row[0] for row in oracle.values()),1)
        for a,(q,*mom) in oracle.items():
            actual,weights=chain.evidence(a,p,reverse)
            self.assertAlmostEqual(float(actual),float(q),places=14)
            for x,y in zip(weights,mom):
                self.assertAlmostEqual(float(x),float(y/q),places=14)
        rng=random.Random(473)
        for z in (0,1,2):
            draws=900
            obs=Counter(tuple(chain.draw(p,reverse,rng,(z,p.point(z,rng,chain.partition)))) for _ in range(draws))
            self.assertFalse(set(obs)-set(oracle))
            pz=p.edges[z+1]-p.edges[z]
            for t,(q,*mom) in oracle.items():
                prob=sum(w for r,w in zip(t,mom) if r==z)/pz
                expected=draws*float(prob)
                self.assertLessEqual(abs(obs[t]-expected),6*math.sqrt(expected*(1-float(prob))+1))

    def test_continuous_phase_inverse_and_posterior(self):
        block=ContinuousBlock([D(0),D(1)])
        edges=[D(0),D('0.125'),D('0.875'),D(1)]
        self.assertEqual(block.evidence([0,1],edges),(D('.5'),[D('.25'),D('.75')]))
        self.assertEqual(block.evidence([1,2],edges),(D('.5'),[D('.75'),D('.25')]))
        self.assertEqual(block.evidence([0,2],edges),(0,None))

    def test_tiny_external_action_across_large_budget_families(self):
        for n in (21,83,139,659):
            p=[1.]*(n+2)
            tiny=n//2
            p[tiny]=2.**-149
            with self.subTest(n=n),Sampler(n,78) as sampler:
                sampler.prepare(p,order=range(len(p)))
                for repeats in (True,False):
                    a,w=sampler.draw_given_first(tiny,allow_repeats=repeats)
                    q,v=sampler.query(a,'D',allow_repeats=repeats)
                    self.assertEqual(a[0],tiny)
                    self.assertEqual(v,w)
                    self.assertGreater(q,0)
                    self.assertGreaterEqual(min(w),0)
                    self.assertAlmostEqual(sum(w),1,places=12)
                    self.assertTrue(repeats or len(set(a))==n)

    def test_degenerate_phase_layout_and_fresh_handle_query(self):
        n=659
        p=[1.]+[2.**-149]*n
        with Sampler(n,246) as s,Sampler(n,1) as other:
            s.prepare(p)
            other.prepare(p)
            for mode in ('C','D'):
                a,w=s.draw() if mode=='C' else s.draw_given_first(n)
                q,ww=other.query(a,mode)
                self.assertEqual(w,ww)
                self.assertGreater(q,0)
                self.assertAlmostEqual(sum(w),1,places=13)
                self.assertLessEqual(len(set(a)),3)
                self.assertTrue(all(x==0 or i in (0,n) for i,x in zip(a,w)))

    def test_large_c_abi_matches_python_and_invalidates_after_error(self):
        for n in (21,83,659):
            p=[float(1+j%7) for j in range(n+2)]
            size=len(p)
            ranks=list(reversed(range(size)))
            masses=(ct.c_float*size)(*p)
            order=(ct.c_int32*size)(*ranks)
            a=(ct.c_int32*n)()
            w=(ct.c_double*n)()
            q=ct.c_double()
            handle=_lib.s85_create(n,482)
            self.assertTrue(handle)
            try:
                with Sampler(n,482) as s:
                    s.prepare(p,order=ranks)
                    self.assertEqual(_lib.s85_prepare_ranked(handle,masses,size,order),0)
                    for mode in range(4):
                        name='D' if mode&1 else 'C'
                        repeats=not mode&2
                        expected=s.draw(name,allow_repeats=repeats)
                        self.assertEqual(_lib.s85_draw(handle,mode,a,w),0)
                        self.assertEqual((tuple(a),tuple(w)),expected)
                        self.assertEqual(_lib.s85_query(handle,mode,a,ct.byref(q),w),0)
                        self.assertEqual((q.value,tuple(w)),s.query(a,name,allow_repeats=repeats))
                    expected=s.draw_given_first(n,allow_repeats=False)
                    self.assertEqual(_lib.s85_draw_given_first_distinct(handle,n,a,w),0)
                    self.assertEqual((tuple(a),tuple(w)),expected)
                    self.assertEqual(_lib.s85_prepare(handle,masses,1),0)
                    self.assertEqual(_lib.s85_draw(handle,3,a,w),-2)
                    self.assertEqual(_lib.s85_prepare(handle,None,0),-1)
                    self.assertEqual(_lib.s85_draw(handle,0,a,w),-1)
            finally:
                _lib.s85_destroy(handle)
