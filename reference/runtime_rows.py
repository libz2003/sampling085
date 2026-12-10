"""Finite row laws used by the published sampler, including size-biased draws."""
from bisect import bisect_right
from decimal import Decimal
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from math import lcm

from . import adjacent_bins, joint_chain, phase_chain, phase_dilated, phase_tail


def decimal(x):
    return Decimal(x.numerator)/Decimal(x.denominator) if isinstance(x,F) else Decimal(x)


class Policy:
    """Positive ranks in the caller's target order, with exact float32 mass ratios."""
    def __init__(self, masses):
        den = max(v.as_integer_ratio()[1] for v in masses)
        units = [int(F(v)*den) for v in masses]
        self.total = sum(units)
        self.cuts = [0, *accumulate(units)]
        self.edges = [F(v, self.total) for v in self.cuts]

    def label(self, x):
        return min(len(self.cuts)-2, bisect_right(self.cuts, x*self.total)-1)

    def choose(self, rng):
        return bisect_right(self.cuts, rng.randrange(self.total))-1

    def point(self, i, rng, partition=None):
        lo,hi=self.edges[i:i+2]
        if partition is None:
            return lo+(hi-lo)*F(2*rng.getrandbits(448)+1,1<<449)
        # Refine a genuinely uniform quantile until every discrete decision
        # used by the size-biased generator is identical throughout the interval.
        while True:
            width=(hi-lo)/(1<<32)
            lo+=width*rng.getrandbits(32)
            hi=lo+width
            if partition(lo)==partition(hi):
                return (lo+hi)/2


def between(lo, hi, policy, rng):
    """Sample the correct action probabilities on a rational uniform interval."""
    if lo == hi:
        return policy.label(lo)
    unit = lcm(lo.denominator, hi.denominator, policy.total)
    return policy.label(F(rng.randrange(int(lo*unit), int(hi*unit)), unit))


def pick_weighted(entries, rng):
    unit = lcm(*(F(w).denominator for w, _ in entries))
    ends = list(accumulate(int(w*unit) for w, _ in entries))
    return entries[bisect_right(ends, rng.randrange(ends[-1]))][1]


class RowLaw:
    """A row selects one of two adjacent bins per slot. Edges are in local coordinates."""
    def __init__(self, rows, edges, offset, weight_total):
        self.rows, self.edges, self.offset, self.weight_total = rows, edges, offset, weight_total
        self.priors = list(accumulate(row[0] for row in rows))
        self.n = len(rows[0][1])
        self.anchors = [[] for _ in edges[:-1]]
        for r, (prior, pos, weights) in enumerate(rows):
            if sum(weights) != weight_total or min(weights) < 0:
                raise ValueError('invalid row weights')
            last = -1
            for h, (z, w) in enumerate(zip(pos, weights)):
                j, rem = divmod(z, offset)
                if j <= last:
                    raise ValueError('overlapping slot supports cannot be sorted by index')
                last = j + bool(rem)
                for cell, chance in ((j, offset-rem), (j+1, rem)):
                    if chance and w:
                        self.anchors[cell].append((prior*w*chance, (r,h)))
        self.anchor_mass = [sum(w for w,_ in entries) for entries in self.anchors]

    def draw(self, rng, policy, mapping, selected=None):
        r, h = selected if selected is not None else (
            bisect_right(self.priors, rng.randrange(self.priors[-1])), -1)
        result = []
        for slot, z in enumerate(self.rows[r][1]):
            if slot == h:
                result.append(None)
                continue
            j, rem = divmod(z, self.offset)
            j += bool(rem and rng.randrange(self.offset) < rem)
            # The map can be piecewise affine inside a bin. Sample in the
            # native coordinate, whose distribution is uniform before mapping.
            lo, hi = self.edges[j:j+2]
            if mapping.linear:
                result.append(between(mapping.global_at(lo), mapping.global_at(hi), policy, rng))
            else:
                cutmap = mapping.local_at
                left = policy.label(mapping.global_at(lo))
                right = policy.label(mapping.global_at(hi))
                if left == right:
                    result.append(left)
                    continue
                cuts = [lo, *(cutmap(x) for x in policy.edges[left+1:right+1]), hi]
                unit = lcm(*(v.denominator for v in cuts))
                pos = rng.randrange(int(lo*unit), int(hi*unit))
                result.append(left+bisect_right(cuts, F(pos,unit))-1)
        return result

    def evidence(self, labels, policy, mapping):
        edges = self.edges
        @lru_cache(None)
        def overlap(a,j):
            left,right=edges[j:j+2]
            lo,hi=map(mapping.local_at,policy.edges[a:a+2])
            return max(0,min(right,hi)-max(left,lo))/(right-left) if left<right else 0
        @lru_cache(None)
        def like(a,z):
            j,r=divmod(z,self.offset)
            if not r:
                return overlap(a,j)
            return ((self.offset-r)*overlap(a,j)+r*overlap(a,j+1))/self.offset
        probability = 0
        weighted = [0]*self.n
        for prior, pos, raw in self.rows:
            joint = prior
            for a,z in zip(labels,pos):
                v = like(a,z)
                if not v:
                    joint=0
                    break
                if v!=1:
                    joint*=v
            if joint:
                probability+=joint
                for j,w in enumerate(raw):
                    weighted[j]+=joint*w
        return (F(probability,self.priors[-1]),
                [F(w,self.priors[-1]*self.weight_total)*mapping.mass for w in weighted])


class Scale:
    linear = True
    def __init__(self, extent, mass=None):
        self.extent = extent
        self.mass = extent if mass is None else mass
    def global_at(self,x):
        return self.extent*x
    def local_at(self,x):
        return x/self.extent
    def derivative(self,x):
        return 1/self.extent


class Dilation:
    linear = False
    def __init__(self, levels):
        self.levels = levels
        self.knots = [F(0),*sorted(set(levels))]
        self.quantiles = [self.forward(v) for v in self.knots]
    def forward(self,v):
        return sum(min(v,y) for y in self.levels)/len(self.levels)
    @lru_cache(8192)
    def inverse(self,s):
        if s>=self.quantiles[-1]:
            return self.knots[-1], F(0)
        j=bisect_right(self.quantiles,s)-1
        slope=(self.knots[j+1]-self.knots[j])/(self.quantiles[j+1]-self.quantiles[j])
        return self.knots[j]+(s-self.quantiles[j])*slope,slope


class DilatedScale:
    linear = False
    def __init__(self, transform, y):
        self.transform, self.mass = transform,y
    def global_at(self,x):
        return self.transform.forward(x*self.mass)
    def local_at(self,s):
        return min(F(1),self.transform.inverse(s)[0]/self.mass)
    def derivative(self,s):
        return self.transform.inverse(s)[1]/self.mass


class Rows:
    def __init__(self, laws, maps):
        self.laws,self.maps=laws,maps
        self.n=laws[0].n
    def draw(self, state, policy, rng, selected=None):
        return self.laws[state].draw(rng,policy,self.maps[state],selected)
    def partition(self,x):
        return tuple(bisect_right(law.edges,mapping.local_at(x)) for law,mapping in zip(self.laws,self.maps))
    def anchor(self,x,rng):
        candidates=[]
        for state,(law,mapping) in enumerate(zip(self.laws,self.maps)):
            j=bisect_right(law.edges,mapping.local_at(x))-1
            if 0<=j<len(law.anchor_mass) and law.anchor_mass[j]:
                density=F(law.anchor_mass[j],law.priors[-1]*law.weight_total*law.offset)
                density*=mapping.mass*mapping.derivative(x)/(law.edges[j+1]-law.edges[j])
                candidates.append((density,(state,j)))
        state,j=pick_weighted(candidates,rng)
        return state,pick_weighted(self.laws[state].anchors[j],rng)
    def evidence(self,labels,policy):
        if all(law is self.laws[0] and mapping is self.maps[0]
               for law,mapping in zip(self.laws,self.maps)):
            return [self.laws[0].evidence(labels,policy,self.maps[0])]*len(self.laws)
        return [law.evidence(labels,policy,mapping) for law,mapping in zip(self.laws,self.maps)]


def adjacent_rows(n):
    d=adjacent_bins.load(n)
    u=d['offset_total']
    rows=list(d['rows'])
    if d['reflect']:
        top=(d['bins']-1)*u
        rows += [(p,[top-j for j in reversed(z)],w[::-1]) for p,z,w in d['rows']]
    e=adjacent_bins.integral_edges(d)
    return Rows([RowLaw(rows,[F(x,e[-1]) for x in e],u,d['weight_total'])],[Scale(F(1))])


def end_rows(m, levels, joint=None, tilt=None):
    k=len(levels)
    if joint is not None:
        d=joint_chain.load(joint)
        u,p,w=(d[key] for key in ('offset_total','probability_total','weight_total'))
        first=[0]*d['bins']
        for y,rows in zip(levels,d['states']):
            for prior,z,weights in rows:
                mass,_=adjacent_bins.row_events(z,weights,u,d['bins'])
                for j,v in mass.items():
                    first[j]+=prior*y*v
        edges=list(accumulate(first,initial=0))
        extent=sum(levels)/k
        e=[F(x,edges[-1]) for x in edges]
        return Rows([RowLaw(rows,e,u,w) for rows in d['states']],[Scale(extent,y) for y in levels])
    if tilt is None:
        den,e,rows,_=phase_tail._law(m)
        maps=[Scale(levels[0])]*k
    else:
        den,e,rows,_=phase_dilated.raw_law(m,tilt)
        transform=Dilation(levels)
        maps=[DilatedScale(transform,y) for y in levels]
    law=RowLaw(rows,[F(v,den**2) for v in e],1,den)
    return Rows([law]*k,maps)
