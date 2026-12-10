import itertools
import random
import unittest
from fractions import Fraction as F
from reference import adjacent_bins as adj, joint_chain as joint, phase_chain as pc
from reference.phase_grid import draw


def toy():
    # Some slots hit the same bin. One slot straddles a bin edge in each row.
    return dict(slots=2, bins=3, probability_total=5, weight_total=7, offset_total=4,
                reflect=True, rows=[[2,[1,3],[2,5]],[3,[4,7],[4,3]]])


def direct_prefix(doc,s,t):
    e=adj.integral_edges(doc)
    e=[F(z,e[-1]) for z in e]
    def cdf(x,j):
        return max(F(0),min(F(1),(x-e[j])/(e[j+1]-e[j]))) if e[j+1]>e[j] else F(0)
    out=0
    for prior,loc,w in doc["rows"]:
        for z in (loc,[(doc["bins"]-1)*4-v for v in loc]):
            def bin_choices(v):
                j,r=divmod(v,4)
                return [(j,F(4-r,4))]+([(j+1,F(r,4))] if r else [])
            for pair in itertools.product(*(bin_choices(v) for v in z)):
                prob=F(prior,10)*pair[0][1]*pair[1][1]
                for i, (a,_) in enumerate(pair):
                    for j, (b,_) in enumerate(pair):
                        factor=cdf(min(s,t),a) if i==j else cdf(s,a)*cdf(t,b)
                        out+=prob*F(w[i]*w[j],49)*factor
    return out


class GapTests(unittest.TestCase):
    def test_second_moments_and_common_jitter_envelope(self):
        doc=toy()
        e,m,noise,total,q=adj.moments(doc,2)
        edge=[F(t,total) for t in e]
        def moment(i,j):
            raw=sum(sum(r[:j]) for r in m[:i])+(noise[i] if i==j else 0)
            return F(q*raw,total**2)
        for i,j in itertools.combinations_with_replacement(range(4),2):
            self.assertEqual(moment(i,j),direct_prefix(doc,edge[i],edge[j]))
        for i in range(3):
            u,v=F(1,3),F(2,3)
            s=edge[i]+u*(edge[i+1]-edge[i])
            t=edge[i]+v*(edge[i+1]-edge[i])
            upper=(1-v)*moment(i,i)+(v-u)*moment(i,i+1)+u*moment(i+1,i+1)
            self.assertLessEqual(direct_prefix(doc,s,t),upper)

    def test_conditional_weights_against_independent_prefixes(self):
        smp=adj.Sampler(toy(),[2,0,1],order=[0,1,2])
        mass=mean=second=0
        for a in itertools.product((0,2),repeat=2):
            p,w=smp.tuple_rule(a)
            mass+=p
            if p:
                self.assertEqual(sum(w),1)
                x=sum(v for l,v in zip(a,w) if l==0)
                mean+=p*x
                second+=p*x*x
        self.assertEqual((mass,mean),(1,F(2,3)))
        self.assertLessEqual(second,direct_prefix(toy(),F(2,3),F(2,3)))

    def test_signed_vectors_and_broken_certificates(self):
        doc=adj.load(61)
        cap=F(doc["scaled_bound"])
        self.assertEqual(adj.verify(doc,61,cap),doc["bins"]+1)
        plain=dict(doc)
        plain.pop("features")
        with self.assertRaisesRegex(ValueError,"prefix pair"):
            adj.verify(plain,61,F(17,20))
        edges,mat,_,total,q=adj.moments(doc,61)
        i,j=1,941
        raw=sum(sum(row[:j]) for row in mat[:i])
        ratio=F(61**2*(q*raw-edges[i]*edges[j]),edges[i]*(total-edges[j]))
        self.assertTrue(F(34188,10000)<ratio<F(3419,1000))
        bad=dict(doc,features=[[1]*len(doc["features"][0]),*doc["features"][1:]])
        with self.assertRaisesRegex(ValueError,"correction"):
            adj.verify(bad,61,cap)

    def test_joint_endpoint_likelihoods(self):
        tab=dict(slots=1,bins=2,weight_total=3,offset_total=2,probability_total=5,
                 states=[[[5,[1],[3]]], [[1,[0],[3]],[4,[2],[3]]]])
        ys=[pc.Q//8,pc.Q//4]
        # This action cut is strictly inside the first physical bin.
        cut=F(pc.Q,32)
        e=F(ys[0],4)+F(ys[1],10)
        first=[F(1,2)*cut/e,F(1,5)*cut/e]
        for st in range(2):
            for seed in range(6):
                a,like,weighted=joint.tail_observation(tab,ys,st,[cut],[2,3],random.Random(seed))
                want=first if a==[2] else [1-v for v in first]
                self.assertEqual(like,want)
                self.assertEqual([r[0] for r in weighted],[p*y/pc.Q for p,y in zip(want,ys)])
        broken=dict(tab,states=[[[5,[1],[2]]],tab["states"][1]])
        with self.assertRaisesRegex(ValueError,"endpoint row"):
            joint.verify_tail(broken,ys,5,F(1),F(8499,10000))

    def test_budget_coverage_and_sampler_boundaries(self):
        for n in range(21,139):
            self.assertEqual(int((adj.ROOT/f"{n}.json.gz").is_file())+
                             int((joint.ROOT/f"{n}.json.gz").is_file()),1)
        for n in (21,58,59,82,83,138):
            a,w=draw(n,[0,3,7,2],order=[1,0,3,2],rng=random.Random(n))
            self.assertEqual((len(a),len(w)),(n,n))
            self.assertLessEqual(set(a),{1,2,3})
            self.assertGreaterEqual(min(w),0)
            self.assertAlmostEqual(sum(w),1,places=13)
