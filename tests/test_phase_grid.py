import math
import random
import unittest
from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate

from reference import phase_fine as fine
from reference import phase_grid as pg
from reference import phase_tail as tail


class PhaseGridTests(unittest.TestCase):
    def test_contiguous_ranges_and_representative_certificates(self):
        coarse,_=pg._records()
        refined,_=fine.records()
        previous=refined[0][0]-1
        for lo,hi,*_ in refined+coarse:
            self.assertEqual(lo,previous+1)
            self.assertGreaterEqual(hi,lo)
            previous=hi
        self.assertEqual(previous+1,pg.large_budget.MIN_CERTIFIED)
        for lo,hi,t,c,a,b,i in [refined[0],refined[len(refined)//2],refined[-1]]:
            self.assertGreaterEqual(t,hi)
            self.assertIsNotNone(fine.layout(t,c,a,b,limit=lo,preselected=i))
        for lo,t,c in [coarse[0],coarse[len(coarse)//2],coarse[-1]]:
            self.assertLessEqual(pg._layout_search(t,c)[0],lo)
        self.assertTrue(all(k*k*u<1 for k,u in tail.verify_tables().items()))

    def test_unequal_width_phase_mean_and_posterior(self):
        q=pg.GRID
        grid=[0,q//8,5*q//8,q]
        phases=[F(1,4),F(3,4),F(1,2),F(1,4)]
        widths=[0]+[r-l for l,r in zip(grid,grid[1:])]+[0]
        cut2=[2*y-widths[j]*(1-v)**2+widths[j+1]*v*v
              for j,(y,v) in enumerate(zip(grid,phases))]
        ids=list(range(5))
        received=[0.0]*5
        for k in range(4):
            v=F(2*k+1,8)
            a,w=pg._draw_group(grid,float(v),cut2,ids)
            a2,w2=pg._draw_group(grid,float(v+F(1,32)),cut2,ids)
            self.assertEqual((a,w),(a2,w2))
            exact_x=[2*y-widths[j]*(1-v)**2+widths[j+1]*v*v for j,y in enumerate(grid)]
            self.assertEqual(a,[bisect_right(cut2,x) for x in exact_x])
            expected=[float((l*(1-v)+r*v)/q) for l,r in zip(widths,widths[1:])]
            for reported, exact in zip(w, expected):
                self.assertAlmostEqual(reported,exact,places=15)
            for i,mass in zip(a,w):
                received[i]+=mass/4
        ends=[0,*cut2,2*q]
        for v,l,r in zip(received,ends,ends[1:]):
            self.assertAlmostEqual(v,float((r-l)/(2*q)),places=15)

    def test_systematic_cuts(self):
        H=[F(2,5),F(3,5),F(1),F(9,5),F(11,5)]
        T=64
        ticks=[0,*accumulate(T-math.floor(T*a/b) for a,b in zip(H,H[1:]))]
        for i in range(len(H)):
            for j in range(i,len(H)):
                same=sum((v+ticks[i])//T==(v+ticks[j])//T for v in range(T))
                self.assertEqual(same,max(0,T-ticks[j]+ticks[i]))
                self.assertLessEqual(F(same,T),H[i]/H[j])

    def test_refined_product_bound_against_direct_phase_integrals(self):
        # Direct finite enumeration on equal-width cells. Both possible inverse
        # phases at these half-cell positions are rational.
        T=16
        H=[F(2,5),F(3,5),F(1),F(9,5),F(11,5)]
        z=[0,*accumulate(T-math.floor(T*a/b) for a,b in zip(H,H[1:]))]
        cuts=[]
        for i in range(1,4):
            for left in (True,False):
                for v in (F(1,4),F(3,4)):
                    y=F(i if left else i+1)
                    s=y+(1 if left else -1)*v*v/2
                    gf=math.sqrt(4*v**3-3*v**4)
                    A=gf*float(H[i])+(1-gf)*float(H[i-1]) if left else float(H[i])
                    B=1/float(H[i]) if left else gf/float(H[i])+(1-gf)/float(H[i+1])
                    cuts.append((s,i,left,v,y,A,B))
        def profile(c,groups):
            s,i,left,v,y,_,_=c
            neighbor=i-1 if left else i+1
            broken=groups[i]!=groups[neighbor]
            l,r=(0,1) if broken and left else (1,0) if broken else (1,1)
            u=(v if left else 1-v) if broken else F(1,2)+s-y
            return s,y,l,r,u
        def aff(p,in_left):
            s,y,l,r,_=p
            return (y-s,r) if in_left else (y-s-l,l)
        for c in cuts:
            for d in cuts:
                if c[0]>d[0]: continue
                cov=F(0)
                for shift in range(T):
                    groups=[(shift+t)//T for t in z]
                    if groups[c[1]]!=groups[d[1]]: continue
                    a,b=profile(c,groups),profile(d,groups)
                    ends=sorted({F(0),a[-1],b[-1],F(1)})
                    for x,y in zip(ends,ends[1:]):
                        mid=(x+y)/2
                        A,B=aff(a,mid<a[-1])
                        C,D=aff(b,mid<b[-1])
                        cov+=(A*C*(y-x)+(A*D+B*C)*(y*y-x*x)/2+B*D*(y**3-x**3)/3)/T
                self.assertLessEqual(float(cov),c[-2]*d[-1]/12+1e-15)

    def test_rotation_and_label_only_weights(self):
        q=pg.GRID
        g=[q//8,q//4,3*q//8,5*q//8,7*q//8]
        ticks=[0,pg.TICKS//4,pg.TICKS//2,3*pg.TICKS//4]
        codes=sorted({(-x)%pg.TICKS for x in ticks})
        ids=[2,3,1,0]
        cuts=[F(q,3),F(q,1),F(13*q,8)]
        seen={}
        duplicates=0
        for seed in range(350):
            rng=random.Random(seed)
            code=bisect_right(codes,random.Random(seed).randrange(pg.TICKS))-1
            a,w=pg._sample(9,(g,ticks,1,codes),cuts,ids,rng)
            ranks=[ids.index(x) for x in a]
            desc=[i for i in range(len(a)) if ranks[i]<ranks[i-1]]
            self.assertEqual(desc,[code])
            self.assertAlmostEqual(math.fsum(w),1)
            if tuple(a) in seen:
                self.assertEqual(w,seen[tuple(a)])
                duplicates+=1
            seen[tuple(a)]=w
        self.assertGreater(duplicates,100)

    def test_tail_table_conditioning(self):
        # Independently enumerate all row contributions to the observed tuple.
        m=3 if '3' in tail.data()['tables'] else min(map(int, tail.data()['tables']))
        den,edges,rows,_=tail._law(m)
        a=pg.GRID//4
        pos=[F(a,5),F(2*a,7),F(2*a,3)]
        tails=[0,*pos,a]
        ids=list(range(4))
        for reflect in (False,True):
            cuts=[2*x for x in pos] if not reflect else [2*(pg.GRID-x) for x in pos[::-1]]
            obs,weights=tail.sample(m,a,reflect,cuts,ids,random.Random(55),pg.GRID)
            indexes=obs if not reflect else [3-z for z in obs[::-1]]
            z=F(0)
            totals=[F(0)]*m
            for mass,loc,w in rows:
                p=F(mass)
                for j,k in zip(loc,indexes):
                    l,r=F(edges[j]*a,den**2),F(edges[j+1]*a,den**2)
                    p*=max(0,min(r,tails[k+1])-max(l,tails[k]))/(r-l)
                z+=p
                for i,u in enumerate(w):
                    totals[i]+=p*u
            expected=[float(v*a/(pg.GRID*den*z)) for v in totals]
            self.assertEqual(weights,expected[::-1] if reflect else expected)

    def test_real_draws_and_constant_tuple(self):
        low=fine.records()[0][0][0]
        for n in (low,low+1,1328,1329,1400):
            a,w=pg.draw(n,[0,3,4,5],order=[1,3,0,2],rng=random.Random(11))
            self.assertEqual((len(a),len(w)),(n,n))
            self.assertEqual(set(a),{1,2,3})
            self.assertGreaterEqual(min(w),0)
            self.assertAlmostEqual(math.fsum(w),1,places=14)
        a,w=pg.draw(low,[0,3,0],rng=random.Random(5))
        self.assertEqual((a,w),([1]*low,[1/low]*low))


if __name__=='__main__':
    unittest.main()
