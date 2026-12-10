"""Draw and condition the independent continuous phase blocks in a certified layout."""
from bisect import bisect_left, bisect_right
from decimal import Decimal as D
from fractions import Fraction as F
from functools import lru_cache

from . import large_budget, phase_fine, phase_grid as pg
from .runtime_rows import decimal, end_rows

ZERO, ONE, TWO=D(0),D(1),D(2)


def uniform(rng):
    return D(2*rng.getrandbits(448)+1)/D(1<<449)


class ContinuousBlock:
    """X(v) increases from lo to hi and X'(v) is the raw slot weight."""
    def __init__(self,nodes):
        ds=[b-a for a,b in zip(nodes,nodes[1:])]
        self.slots=[(y-l/TWO,y+r/TWO,l,r) for y,l,r in zip(nodes,[ZERO,*ds],[*ds,ZERO])]
    @classmethod
    def stratum(cls,lo,hi):
        obj=cls.__new__(cls)
        obj.slots=[(lo,hi,hi-lo,hi-lo)]
        return obj
    @staticmethod
    def inverse(x,lo,hi,l,r):
        if x<=lo:
            return ZERO
        if x>=hi:
            return ONE
        delta=TWO*(x-lo)
        if l==r:
            return delta/(TWO*l)
        # Evaluate the radicand from the closer stable endpoint.
        rad=l*l+(r-l)*delta if r>=l else r*r+(l-r)*TWO*(hi-x)
        return delta/(l+rad.sqrt())
    def draw(self,edges,rng,anchor):
        v=uniform(rng)
        anchored_slot=-1
        if anchor is not None:
            a,x=anchor
            for i,(lo,hi,l,r) in enumerate(self.slots):
                if lo<=x<hi:
                    anchored_slot=i
                    v=self.inverse(x,lo,hi,l,r)
                    break
        labels=[]
        for i,(lo,hi,l,r) in enumerate(self.slots):
            x=lo+v*(l+(r-l)*v/TWO)
            labels.append(a if i==anchored_slot else min(len(edges)-2,bisect_right(edges,x)-1))
        return labels
    def evidence(self,labels,edges):
        lower,upper=ZERO,ONE
        for a,(lo,hi,l,r) in zip(labels,self.slots):
            left,right=edges[a:a+2]
            if right<=lo or left>=hi:
                return ZERO,None
            if left>lo:
                lower=max(lower,self.inverse(left,lo,hi,l,r))
            if right<hi:
                upper=min(upper,self.inverse(right,lo,hi,l,r))
            if lower>=upper:
                return ZERO,None
        v=(lower+upper)/TWO
        return upper-lower,[l+(r-l)*v for _,_,l,r in self.slots]


class Layout:
    def __init__(self,n,parts,tail=None,pad=0):
        self.parts,self.tail,self.pad=parts,tail,pad
        self.m=tail.n if tail else 0
        if sum(len(p.slots) for p in parts)+2*self.m+pad != n:
            raise ValueError('wrong certified layout size')
    def draw(self,policy,reverse,rng,anchor):
        labels=[]
        part_anchor=None if anchor is None else (anchor[0],decimal(anchor[1]))
        if self.tail:
            extent=self.tail.maps[0].extent
            left = right = None
            if anchor is not None:
                a,x=anchor
                if x<extent:
                    _,left=self.tail.anchor(x,rng)
                elif x>=1-extent:
                    _,right=self.tail.anchor(1-x,rng)
            labels=self.tail.draw(0,policy,rng,left)
            if left is not None:
                labels[left[1]]=a
        for part in self.parts:
            in_part=(part_anchor is not None and part.slots[0][0]<=part_anchor[1]<part.slots[-1][1])
            labels.extend(part.draw(policy.decimals,rng,part_anchor if in_part else None))
        if self.tail:
            last=self.tail.draw(0,reverse,rng,right)
            top=len(policy.edges)-2
            if right is not None:
                last[right[1]]=top-a
            labels.extend(top-i for i in reversed(last))
        if self.pad:
            labels[:0]=[labels[0]]*self.pad
        return labels
    def evidence(self,labels,policy,reverse):
        if self.pad:
            if any(a!=labels[0] for a in labels[1:self.pad+1]):
                return ZERO,None
            labels=labels[self.pad:]
        q,weights=ONE,[]
        m=self.m
        if self.tail:
            top=len(policy.edges)-2
            for right in (False,True):
                obs=[top-i for i in reversed(labels[-m:])] if right else labels[:m]
                (p,mom),=self.tail.evidence(obs,reverse if right else policy)
                if not p:
                    return ZERO,None
                q*=decimal(p)
                w=[decimal(v/p) for v in mom]
                if right:
                    last=w[::-1]
                else:
                    weights=w
        i=m
        for part in self.parts:
            j=i+len(part.slots)
            p,w=part.evidence(labels[i:j],policy.decimals)
            if not p:
                return ZERO,None
            q*=p
            weights.extend(w)
            i=j
        if self.tail:
            weights.extend(last)
        if self.pad:
            weights[:1]=[weights[0]/(self.pad+1)]*(self.pad+1)
        return q,weights


class Grids:
    def __init__(self,n):
        self.n=n
        self.codes=[0]
        if n<large_budget.MIN_CERTIFIED:
            rows,upper=pg._records()
            if n<rows[0][0]:
                rows,upper=phase_fine.records()
                _,_,*args=rows[bisect_left(upper,n)]
                data=phase_fine.prepared(*args)
            else:
                _,t,v=rows[bisect_left(upper,n)]
                data=pg._prepared(t,v)
            self.grid,self.ticks,self.m,self.codes=data[:4]
            self.table=data[4] if len(data)>4 else 0
        # Layouts can contain 100,000 slots. Cache only the most recent per handle.
        self.plan=lru_cache(maxsize=1)(self._plan)
    def choose(self,rng):
        return bisect_right(self.codes,rng.randrange(pg.TICKS))-1
    def probability(self,code):
        end=self.codes[code+1] if code+1<len(self.codes) else pg.TICKS
        return F(end-self.codes[code],pg.TICKS)
    def _plan(self,code):
        n=self.n
        if n>=large_budget.MIN_CERTIFIED:
            parts=[]
            for lo,hi,k in large_budget.layout(n):
                if not k:
                    parts.append(ContinuousBlock.stratum(decimal(lo),decimal(hi)))
                else:
                    nodes=[decimal(lo+(hi-lo)*j/k) for j in range(k+1)]
                    parts.append(ContinuousBlock(nodes))
            return Layout(n,parts)
        g,ticks,m=self.grid,self.ticks,self.m
        shift=self.codes[code]
        cuts=[j for j in range(1,len(ticks)) if (ticks[j]+shift)//pg.TICKS!=(ticks[j-1]+shift)//pg.TICKS]
        spare=n-(len(g)+len(cuts)+2*m)
        if spare<0:
            raise ValueError('negative certified slot slack')
        a=F(g[0],pg.GRID)
        def square(count,reverse):
            e=[a*j*j/(count*count) for j in range(count+1)]
            if reverse:
                e=[1-x for x in reversed(e)]
            return [ContinuousBlock.stratum(decimal(x),decimal(y)) for x,y in zip(e,e[1:])]
        tail=end_rows(m,[a]) if self.table else None
        parts=[] if tail else square(m+spare,False)
        start=0
        for end in [*cuts,len(ticks)]:
            parts.append(ContinuousBlock([D(x)/pg.GRID for x in g[start:end+1]]))
            start=end
        if not tail:
            parts.extend(square(m,True))
        return Layout(n,parts,tail,spare if tail else 0)
