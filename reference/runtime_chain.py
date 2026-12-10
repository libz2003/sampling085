"""Conditional generation and likelihoods for the certified finite phase chains."""
from bisect import bisect_right
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import accumulate
from math import lcm

from . import joint_chain, phase_chain as pc, phase_dilated
from .runtime_rows import between, decimal, end_rows, pick_weighted


class Transition:
    def __init__(self,k,mean,next_mean,left,right,h,g):
        T,P,_,_,groups=pc.slot(k,mean,next_mean,left,right,h,g)
        self.T,self.groups=T,groups
        self.cumulative=[list(accumulate(row)) for row in P]
        self.both=bool(left and right)
        self.use_right=bool(right)
        sums=[sum(p*w for _,_,p,w in group) for group in groups]
        self.edges=[F(z,k*T*pc.Q) for z in accumulate(sums,initial=k*T*mean)]

    def sample_state(self,a,rng):
        # All certified transition kernels are symmetric and doubly stochastic.
        return bisect_right(self.cumulative[a],rng.randrange(self.T))
    def sample(self,a,b,policy,rng):
        j=a+b if self.both else b if self.use_right else a
        return between(self.edges[j],self.edges[j+1],policy,rng)
    def anchor(self,x,rng):
        j=bisect_right(self.edges,x)-1
        return pick_weighted([(p*w,(a,b)) for a,b,p,w in self.groups[j] if w],rng)
    def observations(self,label,policy):
        lo,hi=policy.edges[label:label+2]
        vals=[(max(0,min(hi,r)-max(lo,l))/(r-l) if r>l else F(lo<=l<hi))
              for l,r in zip(self.edges,self.edges[1:])]
        den=lcm(*(F(v).denominator for v in vals))
        entries=[(a,b,p*int(v*den),w) for group,v in zip(self.groups,vals) if v for a,b,p,w in group]
        return entries,den*self.T


class Chain:
    def __init__(self,n):
        tail_name=tilt=None
        if n<=138:
            doc=joint_chain.load(n)
            m,k,M,U,H=joint_chain.validate_geometry(n,doc)
            tail_name=doc['tail']
        else:
            design=pc.design_for(n)
            if design[1]=='dilated':
                _,_,m,k,*param=design
                M,U,H=phase_dilated.geometry(n,m,k,*param)
                tilt=param[7] if len(param)>7 else 0
            else:
                _,m,k,*_=design
                M,U,H=pc.geometry(*design)
        self.k,self.m=k,m
        self.edges=[F(x,pc.Q) for x in M]
        self.transitions=[Transition(k,M[i],M[i+1],U[i],U[i+1],H[i],H[i+1]) for i in range(len(M)-1)]
        self.tail=end_rows(m,[F(M[0]+v,pc.Q) for v in pc.offsets(k,U[0])],tail_name,tilt)

    def partition(self,x):
        i=bisect_right(self.edges,x)-1
        if i<0:
            return i,self.tail.partition(x)
        if i==len(self.transitions):
            return i,self.tail.partition(1-x)
        return i,bisect_right(self.transitions[i].edges,x)

    def draw(self,policy,reverse,rng,anchor=None):
        count=len(self.transitions)
        states=[None]*(count+1)
        left=right=None
        forced_slot=-1
        if anchor is None:
            states[0]=rng.randrange(self.k)
            start=stop=0
        else:
            label,x=anchor
            i=bisect_right(self.edges,x)-1
            if i<0:
                states[0],left=self.tail.anchor(x,rng)
                start=stop=0
            elif i==count:
                state,right=self.tail.anchor(1-x,rng)
                states[-1]=self.k-1-state
                start=stop=count
            else:
                states[i],states[i+1]=self.transitions[i].anchor(x,rng)
                start,stop,forced_slot=i,i+1,i
        for j in range(start-1,-1,-1):
            states[j]=self.transitions[j].sample_state(states[j+1],rng)
        for j in range(stop,count):
            states[j+1]=self.transitions[j].sample_state(states[j],rng)
        labels=self.tail.draw(states[0],policy,rng,left)
        if left is not None:
            labels[left[1]]=label
        labels.extend(label if j==forced_slot else t.sample(states[j],states[j+1],policy,rng)
                      for j,t in enumerate(self.transitions))
        end=self.tail.draw(self.k-1-states[-1],reverse,rng,right)
        top=len(policy.edges)-2
        if right is not None:
            end[right[1]]=top-label
        labels.extend(top-r for r in reversed(end))
        return labels

    def evidence(self,labels,policy,reverse):
        """All likelihood factors are nonnegative. Bounded-precision messages avoid
        multiplying integers whose bit lengths grow with the number of observations.
        Bin intersections and endpoint evidence are computed as exact rationals.
        """
        with localcontext() as ctx:
            ctx.prec=48
            return self._messages(labels,policy,reverse)

    def _messages(self,labels,policy,reverse):
        m,k=self.m,self.k
        top=len(policy.edges)-2
        le=self.tail.evidence(labels[:m],policy)
        re=self.tail.evidence([top-r for r in reversed(labels[-m:])],reverse)[::-1]
        ll=[decimal(v) for v,_ in le]
        rr=[decimal(v) for v,_ in re]
        if not any(ll) or not any(rr):
            return 0,None
        fw=[ll]
        matrices=[]
        for t,a in zip(self.transitions,labels[m:-m]):
            entries,normalizer=t.observations(a,policy)
            v=[0]*k
            for i,j,h,_ in entries:
                v[j]+=fw[-1][i]*h
            if not any(v):
                return 0,None
            unit=Decimal(1)/normalizer
            fw.append([x*unit for x in v])
            matrices.append((entries,unit))
        p=sum(v*r for v,r in zip(fw[-1],rr))/k
        if not p:
            return 0,None
        back=rr
        middle=[]
        for j in range(len(matrices)-1,-1,-1):
            v=[0]*k
            z=moment=0
            entries,unit=matrices[j]
            for a,b,h,w in entries:
                term=h*back[b]
                v[a]+=term
                mass=term*fw[j][a]
                z+=mass
                moment+=mass*w
            middle.append(moment/(z*pc.Q))
            back=[x*unit for x in v]
        def endpoint(evidence,message):
            norm=sum(decimal(p)*v for (p,_),v in zip(evidence,message))
            return [sum(decimal(w)*v for w,v in zip(col,message))/norm for col in zip(*(w for _,w in evidence))]
        return p,endpoint(le,back)+middle[::-1]+endpoint(re,fw[-1])[::-1]
