"""Published large-budget C/D rules. Actions, including an external anchor, use original IDs."""
from bisect import bisect_right
from collections import Counter
from decimal import Context, MAX_EMAX, MIN_EMIN, localcontext
from functools import lru_cache
from math import factorial, isfinite
from random import Random

from .runtime_chain import Chain
from .runtime_grid import Grids, decimal
from .runtime_rows import Policy, adjacent_rows

# Float32 masses span 277 binary orders of magnitude. Preserve an interior
# interval even after normalization, phase inversion and conditional weighting.
PRECISION=Context(prec=160,Emin=MIN_EMIN,Emax=MAX_EMAX)
FACT=[factorial(s) for s in range(21)]


def chunks(n):
    count=(n+19)//20
    base,extra=divmod(n,count)
    return [base+(j<extra) for j in range(count)]


def permute(pool,number):
    pool=pool.copy()
    out=[]
    while pool:
        digit,number=divmod(number,FACT[len(pool)-1])
        out.append(pool.pop(digit))
    return out


def rank_permutation(pool,order):
    pool=pool.copy()
    number=0
    for x in order:
        if x not in pool:
            return None
        j=pool.index(x)
        number+=j*FACT[len(pool)-1]
        pool.pop(j)
    return number


class Spelling:
    """A reversible way to carry multiplicities and a random layout in an ordered tuple.

    Every contributing rank stays in the returned tuple. Added ranks carry zero weight.
    Permutations of groups of at most 20 ranks encode the counts in linear time.
    """
    def __init__(self,n,codes):
        self.n=n
        self.codebits=(codes-1).bit_length()
        self.codes=codes
    @staticmethod
    def fill(counts,size):
        pool=set(counts)
        rank=0
        while len(pool)<size:
            pool.add(rank)
            rank+=1
        return sorted(pool)
    def encode(self,counts,code,first):
        pool=self.fill(counts,self.n)
        bits=bytearray((code>>j)&1 for j in range(self.codebits))
        for a in pool:
            bits.extend(bytes([1])*counts.get(a,0))
            bits.append(0)
        if first is not None:
            pool.remove(first)
        out=[] if first is None else [first]
        start=i=0
        for size in chunks(len(pool)):
            width=FACT[size].bit_length()-1
            number=sum(b<<h for h,b in enumerate(bits[i:i+width]))
            out.extend(permute(pool[start:start+size],number))
            start+=size
            i+=width
        if i<len(bits):
            raise ArithmeticError('insufficient permutation capacity')
        return out
    def decode(self,a,anchored):
        pool=sorted(set(a))
        if len(pool)!=self.n:
            return None
        seq=a
        first=seq[0] if anchored else None
        free=[x for x in pool if x!=first]
        off=int(anchored)
        bits=bytearray()
        begin=0
        for size in chunks(len(free)):
            width=FACT[size].bit_length()-1
            value=rank_permutation(free[begin:begin+size],seq[off+begin:off+begin+size])
            if value is None or value>=1<<width:
                return None
            bits.extend((value>>j)&1 for j in range(width))
            begin+=size
        code=sum(b<<i for i,b in enumerate(bits[:self.codebits]))
        pos=self.codebits
        counts={}
        for x in pool:
            end=bits.find(0,pos)
            if end<0:
                return None
            if end>pos:
                counts[x]=end-pos
            pos=end+1
        if (code>=self.codes or sum(counts.values())!=self.n or any(bits[pos:]) or
            (anchored and first not in counts) or self.fill(counts,len(pool))!=pool):
            return None
        return [r for r,num in counts.items() for _ in range(num)],code


def marker_rank(rank,first):
    return next(r for r in range(3) if r!=rank and r!=first)


def marker_positions(size,code):
    # Two isolated copies of a zero-weight rank create two cyclic descents.
    # A rotation of any nonconstant sorted tuple has just one cyclic descent.
    if code<size-3:
        return 0,code+2
    return 1,code-(size-3)+3


def repeated_order(seq,code,first):
    if seq[0]!=seq[-1]:
        return seq[-code:]+seq[:-code] if code else seq
    result=seq.copy()
    left,right=marker_positions(len(seq),code)
    result[left]=result[right]=marker_rank(seq[0],first)
    return result


def read_repeated_order(seq,first,codes):
    size=len(seq)
    drops=[j for j in range(size) if seq[j-1]>seq[j]]
    if len(drops)==1:
        code=drops[0]
        return (seq[code:]+seq[:code],code) if code<codes else None
    if len(drops)!=2:
        return None
    counts=Counter(seq)
    if len(counts)!=2:
        return None
    rank,count=counts.most_common(1)[0]
    if count!=size-2:
        return None
    mark=marker_rank(rank,first)
    if counts[mark]!=2:
        return None
    left,right=[j for j,r in enumerate(seq) if r==mark]
    code=right-2 if left==0 else size-3+right-3
    if not 0<=code<codes or marker_positions(size,code)!=(left,right):
        return None
    return [rank]*size,code


class LargeSampler:
    def __init__(self,n,seed):
        self.n=n
        self.rng=Random(seed)
        self.plan=None
        self.ids=[]
    def prepare(self,p,order=None):
        self.ids=[]
        if not p or any(x<0 or not isfinite(x) for x in p) or not any(p):
            raise ValueError('invalid policy')
        if order is None:
            order=sorted(range(len(p)),key=lambda a:(-p[a],a))
        elif sorted(order)!=list(range(len(p))):
            raise ValueError('invalid order')
        ids=[a for a in order if p[a]]
        self.rank={a:j for j,a in enumerate(ids)}
        masses=[p[a] for a in ids]
        self.policy,self.reverse=Policy(masses),Policy(masses[::-1])
        with localcontext(PRECISION):
            self.policy.decimals=(list(map(decimal,self.policy.edges))
                                  if self.n>=659 and len(ids)>self.n else None)
        self.m=len(ids)
        self.ids=ids
        self.count=len(p)
    def setup(self):
        if self.plan is None:
            self.plan=(adjacent_rows(self.n) if self.n<=82 else
                       Chain(self.n) if self.n<=658 else Grids(self.n))
            self.codes=len(self.plan.codes) if isinstance(self.plan,Grids) else 1
            self.spelling=Spelling(self.n,self.codes)
    def census(self,first):
        labels=[0]*(self.n-self.m)+list(range(self.m))
        if first is not None:
            labels.remove(first)
            labels.insert(0,first)
        return labels
    def probabilities(self):
        e=self.policy.edges
        return [b-a for a,b in zip(e,e[1:])]
    def raw_draw(self,c,anchor):
        if self.n<=82:
            selected=None if anchor is None else self.plan.anchor(anchor[1],self.rng)[1]
            t=self.plan.draw(0,self.policy,self.rng,selected)
            if selected is not None:
                t[selected[1]]=anchor[0]
            return t
        plan=self.plan if self.n<=658 else self.plan.plan(c)
        return plan.draw(self.policy,self.reverse,self.rng,anchor)
    def raw_evidence(self,t,c):
        if self.n<=82:
            (q,mom),=self.plan.evidence(t,self.policy)
            return (q,[v/q for v in mom]) if q else (0,None)
        if self.n<=658:
            return self.plan.evidence(t,self.policy,self.reverse)
        q,w=self.plan.plan(c).evidence(t,self.policy,self.reverse)
        return q*decimal(self.plan.probability(c)),w
    def output(self,t,c,first,distinct):
        if distinct:
            return self.spelling.encode(Counter(t),c,first)
        remaining=t.copy()
        if first is not None:
            remaining.remove(first)
        if self.codes>1:
            remaining=repeated_order(remaining,c,first)
        return remaining if first is None else [first,*remaining]
    def decode(self,a,anchored,distinct):
        if distinct:
            return self.spelling.decode(a,anchored)
        first=a[0] if anchored else None
        remaining=a[1:] if anchored else a
        code=0
        if self.codes>1:
            parsed=read_repeated_order(remaining,first,self.codes)
            if parsed is None:
                return None
            remaining,code=parsed
        elif any(x>y for x,y in zip(remaining,remaining[1:])):
            return None
        if anchored:
            pos=bisect_right(remaining,first)
            remaining=remaining[:pos]+[first]+remaining[pos:]
        return remaining,code
    def score(self,a,anchored,t,c):
        q,w=self.raw_evidence(t,c)
        if not q:
            return 0.,[0.]*self.n
        totals={}
        for rank,v in zip(t,w):
            totals[rank]=totals.get(rank,0)+v
        if anchored:
            q*=totals.get(a[0],0)
            if not q:
                return 0.,[0.]*self.n
        counts=Counter(a)
        weights={r:float(v/counts[r]) for r,v in totals.items()}
        return float(q),[weights.get(r,0.) for r in a]
    def check(self,mode):
        if not self.ids:
            raise ValueError('prepare a valid policy first')
        if mode&2 and self.m<self.n:
            raise ValueError('distinct sampling requires at least n positive-mass actions')
    def draw(self,mode,forced=-1):
        self.check(mode)
        if forced>=0 and forced not in self.rank:
            raise ValueError('first must be a valid positive-mass action')
        with localcontext(PRECISION):
            anchored,distinct=bool(mode&1),bool(mode&2)
            first=None
            if anchored:
                first=self.policy.choose(self.rng) if forced<0 else self.rank[forced]
            if self.m<=self.n:
                a=self.census(first)
                totals=self.probabilities()
                count=Counter(a)
                w=[float(totals[r]/count[r]) for r in a]
            else:
                self.setup()
                c=self.plan.choose(self.rng) if isinstance(self.plan,Grids) else 0
                partition=self.plan.partition if self.n<=658 else None
                anchor=None if first is None else (first,self.policy.point(first,self.rng,partition))
                t=self.raw_draw(c,anchor)
                a=self.output(t,c,first,distinct)
                _,w=self.score(a,anchored,t,c)
                if not any(w):
                    raise ArithmeticError('a generated tuple had zero likelihood')
            return [self.ids[r] for r in a],w
    def query(self,actions,mode):
        self.check(mode)
        if len(actions)!=self.n or any(a<0 or a>=self.count for a in actions):
            raise ValueError('invalid action tuple')
        with localcontext(PRECISION):
            if any(a not in self.rank for a in actions):
                return 0.,[0.]*self.n
            a=[self.rank[x] for x in actions]
            anchored,distinct=bool(mode&1),bool(mode&2)
            if self.m<=self.n:
                if a!=self.census(a[0] if anchored else None):
                    return 0.,[0.]*self.n
                p=self.probabilities()
                count=Counter(a)
                return float(p[a[0]]) if anchored else 1.,[float(p[r]/count[r]) for r in a]
            self.setup()
            result=self.decode(a,anchored,distinct)
            if result is None:
                return 0.,[0.]*self.n
            return self.score(a,anchored,*result)
