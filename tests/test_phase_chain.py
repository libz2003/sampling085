import itertools
import math
import random
import unittest
from fractions import Fraction as F
from reference import phase_chain as chain, phase_dilated as dilated


class PhaseChainTests(unittest.TestCase):
    def test_kernel_and_contraction(self):
        for k in (4,9):
            for rho in (F(0),F(2,7),F(11,12),F(1)):
                t,p=chain.kernel(k,rho)
                for i,row in enumerate(p):
                    self.assertEqual(sum(row),t)
                    self.assertEqual(row,[r[i] for r in p])
                    self.assertEqual(sum(F(j*x,t) for j,x in enumerate(row)),
                                     (1-rho)*F(k-1,2)+rho*i)

    def test_prefix_formula_independent_finite_enumeration(self):
        k=4
        t,p,L,R,groups=chain.slot(k,21,41,2,3,F(3,5),F(4,5))
        rows=[(a,b,F(v,k*t),w,i) for i,g in enumerate(groups) for a,b,v,w in g]
        knots=[sum(prob*w for _,_,prob,w,i in rows if i<j)
               for j in range(len(groups)+1)]
        for s,tau in ((F(1,3),F(2,3)),(F(1,3),F(5,6)),(F(1,2),F(1,2))):
            s*=20
            tau*=20
            def part(x,i):
                return max(F(0),min(F(1),(x-knots[i])/(knots[i+1]-knots[i])))
            mean=direct=alternate=0
            for a,b,prob,w,i in rows:
                u,v=part(s,i),part(tau,i)
                la,rb=L[a],R[b]
                mean+=prob*(la+w*u)
                direct+=prob*((1-v)*la*la+(v-u)*la*rb+u*rb*rb)
                alternate+=prob*(la*la+w*(rb*u+la*v))
            self.assertEqual(mean,s)
            self.assertEqual(direct,alternate)

    def test_posterior_against_exhaustive_paths(self):
        # Transition and observation likelihoods have already been combined.
        mats=[[(0,0,3,2),(0,1,2,4),(1,0,1,1),(1,1,4,3)],
              [(0,0,1,4),(0,1,3,6),(1,0,4,2),(1,1,1,4)],
              [(0,0,5,3),(0,1,1,3),(1,0,2,1),(1,1,3,1)]]
        Z=0
        total=[0]*3
        for x in itertools.product(range(2),repeat=4):
            path=[next((p,w) for a,b,p,w in mat if (a,b)==x[i:i+2])
                  for i,mat in enumerate(mats)]
            pr=math.prod(p for p,w in path)
            Z+=pr
            for i,(_,w) in enumerate(path):
                total[i]+=pr*w
        self.assertEqual(chain._posterior(mats,2),[F(w,Z*chain.Q) for w in total])

    def test_positive_and_negative_certificates(self):
        first=chain.records()[0][0]
        self.assertTrue(chain.certify(chain.design_for(first)))
        self.assertFalse(chain.certify((100,8,16,530,997,500,-25,0)))
        with self.assertRaises(ValueError):
            chain.verify_cover([],658)

    def test_small_reference_sampler(self):
        from reference.phase_grid import draw
        for n in range(17,21):
            labels,weights=draw(n,[0,3,2,7],order=[2,1,0,3],rng=random.Random(n))
            self.assertEqual(len(labels),n)
            self.assertEqual(len(weights),n)
            self.assertNotIn(0,labels)
            self.assertGreaterEqual(min(weights),0)
            self.assertAlmostEqual(sum(weights),1,places=13)
        with self.assertRaisesRegex(ValueError,'no verified rule'):
            draw(5,[1,1],rng=random.Random(5))

    def test_random_boundary_inverse_and_envelope(self):
        ys=[3,5,9,13]
        physical=[F(0),F(2),F(13,3),F(9),F(13)]
        cuts=[sum(min(x,y) for y in ys)/len(ys) for x in physical]
        self.assertEqual(dilated.physical_cuts(ys,cuts),physical)
        for m in (int(next(iter(dilated.data()['tables'])).split('-')[0]),):
            self.assertLess(dilated.rate(m)[0],dilated.rate(m)[1])
        self.assertFalse(dilated.nonnegative_quadratic(1,-1,1))

    def test_dilated_covariance_against_table_moments(self):
        from bisect import bisect_right
        from reference import phase_tail
        doc=dilated.data();tab=doc['tables']['4'];den=doc['den']
        ed,mom=phase_tail.moments(tab,den)
        e=[F(x,den**2) for x in ed]
        def base(u,v):
            i=min(len(e)-2,bisect_right(e,u)-1);j=min(len(e)-2,bisect_right(e,v)-1)
            p=(u-e[i])/(e[i+1]-e[i]);q=(v-e[j])/(e[j+1]-e[j])
            if i==j:
                x=(1-q)*mom[i][i]+(q-p)*mom[i][i+1]+p*mom[i+1][i+1]
            else:
                x=(1-p)*((1-q)*mom[i][j]+q*mom[i][j+1])+p*((1-q)*mom[i+1][j]+q*mom[i+1][j+1])
            return x/den**3-u*v
        from reference import phase_profile
        by_v=phase_profile.bands(4,16)
        for j in range(1,32):
            v=F(j,32)
            for u in (v/7,v/2,v):
                self.assertLessEqual(base(u,v),u*F(by_v[min(15,int(16*v))],phase_profile.S))
        lam,beta,alpha=dilated.rate(4)
        ys=[F(x) for x in [7,9,11,13]]
        for z in [F(3),F(9),F(21,2),F(13)]:
            ez=sum(min(z,y) for y in ys)/4
            dz=sum(max(0,min(lam*(y-alpha*z),beta*(y-z))) for y in ys)/4
            vz=sum((min(z,y)-ez)**2 for y in ys)/4
            for x in [z/4,z*3/4,z]:
                ex=sum(min(x,y) for y in ys)/4
                actual=sum(y*y*base(min(x/y,1),min(z/y,1))+
                           (min(x,y)-ex)*(min(z,y)-ez) for y in ys)/4
                upper=x*dz+sum((min(x,y)-ex)*(min(z,y)-ez) for y in ys)/4
                self.assertLessEqual(actual,upper)
                self.assertLessEqual(upper/ex,(z*dz+vz)/ez)

    def test_conditioning_with_tail_observations(self):
        m=4
        # All actions identical. Conditional labels have unit probability
        # and the unnormalized weights must sum to the realized terminal mass.
        ys=[chain.Q//6,chain.Q//4,chain.Q//3]
        label,like,w=dilated.tail_observation(m,ys,1,[],[5],random.Random(5))
        self.assertEqual(label,[5]*m)
        self.assertEqual(like,[1,1,1])
        self.assertEqual([sum(row) for row in w],[F(y,chain.Q) for y in ys])
        f=[F(3,5),F(1,2),F(1,6)]
        out=dilated.tail_weights(like,w,f)
        self.assertEqual(sum(out),sum(y*x for y,x in zip(ys,f))/(chain.Q*sum(f)))

    def test_draws_and_observable_weights(self):
        n=chain.records()[0][0]
        a,w=chain.draw(n,[0,3,2,7],rng=random.Random(123),order=[2,1,0,3])
        self.assertEqual(len(a),n)
        self.assertEqual(len(w),n)
        self.assertNotIn(0,a)
        self.assertGreaterEqual(min(w),0)
        self.assertAlmostEqual(sum(w),1,places=13)
        x=chain.draw(n,[2],rng=random.Random(123))
        y=chain.draw(n,[2],rng=random.Random(913))
        self.assertEqual(x,y)
        self.assertEqual(x[0],[0]*n)
