"""Phase chains with a finite conditional row law in each tail."""
from bisect import bisect_right
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from math import lcm
from pathlib import Path
import gzip
import json

try:
    from . import adjacent_bins as adj, phase_chain as pc
except ImportError:
    import adjacent_bins as adj, phase_chain as pc

ROOT = Path(__file__).with_name("joint_tables")


@lru_cache(maxsize=4)
def load(name):
    with gzip.open(ROOT / (str(name)+".json.gz"), "rt", encoding="utf-8") as stream:
        return json.load(stream)


def validate_geometry(n, design):
    m,k = design["tail_slots"],design["phases"]
    M,O,H = design["means"],design["offsets"],[F(v) for v in design["separators"]]
    if (n!=design["slots"] or len(M)!=n-2*m+1 or len(O)!=len(M) or len(H)!=len(M)
            or k<2 or m<1 or len(M)<2):
        raise ValueError("invalid chain dimensions")
    for j,x in enumerate(M):
        if type(x) is not int or not 0<x<pc.Q or H[j]<=0:
            raise ValueError("invalid node")
        pc.offsets(k,O[j])
        if x+M[-1-j]!=pc.Q or O[j]!=[-v for v in reversed(O[-1-j])] or H[j]*H[-1-j]!=1:
            raise ValueError("invalid reflection")
        if j and not (M[j-1]<x and H[j-1]<H[j]):
            raise ValueError("invalid ordering of nodes")
    return m,k,M,O,H


def verify_tail(tab, levels, n, h0, cap):
    k=len(levels);bins,p,d,u=(tab[a] for a in ("bins","probability_total","weight_total","offset_total"))
    m=tab["slots"]
    if min(levels)<=0 or max(levels)>=pc.Q or len(tab["states"])!=k or min(bins,p,d,u,m)<1:
        raise ValueError("invalid endpoint table")
    phase_first=[]
    second=[[0]*bins for _ in range(bins)]
    noise=[0]*(bins+1)
    for y,rows in zip(levels,tab["states"]):
        first=[0]*bins
        if sum(prior for prior,_,_ in rows)!=p:
            raise ValueError("endpoint phase probabilities do not sum to one")
        for mass,z,w in rows:
            if type(mass) is not int or mass<=0 or len(w)!=m or len(z)!=m or sum(w)!=d:
                raise ValueError("invalid endpoint row")
            v,extra=adj.row_events(z,w,u,bins)
            for j,value in v.items():
                first[j]+=mass*y*value
                r=second[j];f=mass*y*y*value
                for i,b in v.items():
                    r[i]+=f*b
            for j,value in extra.items():
                noise[j]+=mass*y*y*value
        phase_first.append([0,*accumulate(first)])
    e=list(map(sum,zip(*phase_first)))
    a=F(sum(levels),k*pc.Q)
    if e[-1]!=sum(levels)*p*d*u:
        raise ValueError("invalid total tail mass")
    adj.verify_moments(e,second,noise,e[-1],k*p,n,cap,a)
    num=cap.denominator*n*n*h0.numerator**2
    den=cap.numerator*k*h0.denominator**2
    for j,x in enumerate(e):
        if num*sum((k*f[j]-x)**2 for f in phase_first)>den*x*x:
            raise ValueError(f"tail projection failed at knot {j}")
    return len(e)


def verify(n, design=None):
    design=load(n) if design is None else design
    m,k,M,O,H=validate_geometry(n,design)
    cap=F(design["scaled_bound"])
    if not 0<cap<F(17,20):
        raise ValueError("invalid strict bound")
    tab=load(design["tail"])
    if tab["slots"]!=m:
        raise ValueError("wrong terminal table")
    verify_tail(tab,[M[0]+v for v in O[0]],n,H[0],cap)
    for i in range(len(M)-1):
        if not pc.check_slot(n,k,M[i],M[i+1],O[i],O[i+1],H[i],H[i+1],cap):
            raise ValueError(f"joint chain failed at {n}, middle slot {i}")
    return cap


def tail_observation(tab, levels, state, coordinates, ids, rng):
    """Generate one tail tuple and its likelihood and weighted likelihood in every phase."""
    m=tab["slots"]
    k=len(levels)
    p,d,u=(tab[key] for key in ("probability_total","weight_total","offset_total"))
    first=[0]*tab["bins"]
    for y, rows in zip(levels,tab["states"]):
        for prior,z,w in rows:
            v,_=adj.row_events(z,w,u,tab["bins"])
            for i,a in v.items():
                first[i]+=y*prior*a
    # Coordinates passed by the middle sampler are in units of 1/Q.
    den=k*p*d*u
    unit=lcm(den,*(v.denominator for v in coordinates))
    edges=[v*(unit//den) for v in accumulate(first,initial=0)]
    cuts=[int(v*unit) for v in coordinates]
    rows=tab["states"][state]
    row=rows[bisect_right(list(accumulate(r[0] for r in rows)),rng.randrange(p))]
    ranks=[]
    for z in row[1]:
        i,r=divmod(z,u)
        if r and rng.randrange(u)<r:
            i+=1
        ranks.append(bisect_right(cuts,rng.randrange(edges[i],edges[i+1])))
    bounds=[0,*cuts,pc.Q*unit]
    @lru_cache(None)
    def overlap(i,t):
        width=edges[i+1]-edges[i]
        return F(max(0,min(edges[i+1],bounds[t+1])-max(edges[i],bounds[t])),width) if width else F(0)
    @lru_cache(None)
    def likelihood(z,t):
        return adj.slot_likelihood(z,u,lambda j:overlap(j,t))
    like=[]
    weighted=[]
    for y,rows in zip(levels,tab["states"]):
        prob=0
        weights=[0]*m
        for prior,z,w in rows:
            joint=prior
            for a,t in zip(z,ranks):
                v=likelihood(a,t)
                if not v:
                    joint=0
                    break
                if v!=1:
                    joint*=v
            if joint:
                prob+=joint
                for j,value in enumerate(w):
                    weights[j]+=joint*value
        like.append(F(prob,p))
        weighted.append([F(v*y,p*d*pc.Q) for v in weights])
    return [ids[t] for t in ranks],like,weighted


def draw(n, masses, *, order=None, rng=None):
    doc=load(n)
    m,k,M,O,H=validate_geometry(n,doc)
    tab=load(doc["tail"])
    def observe(ys,state,cuts,ids,rng):
        return tail_observation(tab,ys,state,cuts,ids,rng)
    return pc.draw_geometry(n,m,k,M,O,H,masses,order,rng,observe)
