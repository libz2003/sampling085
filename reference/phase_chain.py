"""Integer certificate for C quadrature with one sample at each phase transition."""
from bisect import bisect_right
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from math import comb, gcd, isqrt, sin, asin, sqrt, tan, log, pi
from operator import index
import json
from pathlib import Path
import random

try:
    from . import phase_tail as tail
except ImportError:
    import phase_tail as tail

Q = 1 << 54
HUNIT = 1 << 28
COVER = Path(__file__).with_name('phase_chain_cover.json')


@lru_cache(None)
def bases(k):
    """Uniform reversible phase kernels with certified centred L2 contraction."""
    out = []
    for h in range(k):
        z = comb(k-1,h)
        v = [[comb(a,j)*comb(k-1-a,h-j) if 0 <= j <= a and 0 <= h-j <= k-1-a else 0
              for j in range(h+1)] for a in range(k)]
        den = k*z*z
        arr = [[(h+1)*sum(x*y for x,y in zip(a,b)) for b in v] for a in v]
        g = gcd(den, *(x for row in arr for x in row))
        den //= g
        arr = [[x//g for x in row] for row in arr]
        rho = F(h*(k+1), (h+2)*(k-1))
        if any(sum(row)!=den or min(row)<0 for row in arr):
            raise ValueError('nonstochastic phase kernel')
        for i in range(k-1):
            tails = list(accumulate((b-a for a,b in zip(arr[i][::-1],arr[i+1][::-1]))))
            if min(tails)<0 or sum(tails)*rho.denominator != den*rho.numerator:
                raise ValueError('phase contraction test failed')
        out.append((rho,den,arr))
    return out


def kernel(k,rho):
    base = bases(k)
    j = next(i for i,x in enumerate(base) if rho<=x[0])
    hi,dh,B = base[j]
    if rho==hi:
        return dh,B
    lo,dl,A = base[j-1]
    p = (rho-lo)/(hi-lo)
    x,y = (p.denominator-p.numerator)*dh, p.numerator*dl
    g = gcd(x,y)
    return p.denominator*dl*dh//g, [[(x*a+y*b)//g for a,b in zip(u,v)] for u,v in zip(A,B)]


def geometry(n, m, k, warp, scale, span, skew, shift=0, odd=0, even=0):
    """Generate candidate integer centres, spreads and separation factors.
    The transcendental functions only propose integers. Every integer law is checked.
    Parameter integers encode quantities in thousandths.
    """
    cap = F(tail.data()['tables'][str(m)]['cap'])
    a = (17*Q*cap.denominator)//(17*cap.denominator+20*n*n*cap.numerator)
    ang = asin(sqrt(a/Q))
    b = warp/(1000*n)
    def clock(x):
        return x+b*log(tan(x))
    count = n-2*m
    if count<4:
        raise ValueError('too few central slots')
    lengths = [0]*count
    for j in range((count+1)//2):
        off=shift/1000
        target = clock(ang)+(clock(pi/2-ang)-clock(ang))*(j+off)/(count-1+2*off)
        z = ang+(pi/2-2*ang)*j/(count-1)
        for _ in range(12):
            z -= (clock(z)-target)/(1+2*b/sin(2*z))
        lengths[j] = min(Q//2,round(Q*sin(z)**2))
        lengths[-1-j] = Q-lengths[j]
    if shift==0:
        lengths[0],lengths[-1] = a,Q-a
    if count%2:
        lengths[count//2]=Q//2
    M=[a]+[(l+r)//2 for l,r in zip(lengths,lengths[1:])]+[Q-a]
    U=[0]
    H=[None]
    for i,(l,r) in enumerate(zip(lengths,lengths[1:]),1):
        s=M[i]/Q
        gain=scale/1000*(1+span/(1000*n*sqrt(s*(1-s))))
        u=round((r-l)*gain/(2*k))
        U.append(u)
        z=M[i]+(skew*(2*M[i]-Q)*(2*k*u))//(1000*Q)
        H.append(F(isqrt(HUNIT**2*z//(Q-z)),HUNIT))
    U.append(0)
    H.append(None)
    # Reflect exactly, including odd last-bit rounding at a central vertex.
    for i in range(1,(count+1)//2):
        M[-1-i],U[-1-i],H[-1-i]=Q-M[i],U[i],1/H[i]
    if count%2==0:
        M[count//2]=Q//2
        H[count//2]=F(1)
    if not (all(l<r for l,r in zip(M,M[1:])) and min(U[1:-1])>0 and
            all(l<r for l,r in zip(H[1:-2],H[2:-1]))):
        raise ValueError('invalid central geometry')
    if odd or even:
        for i in range(1,count//2+1):
            s=M[i]/Q
            u=U[i]
            f=2*k*u/(1000*n*sqrt(s*(1-s)))
            bo=round(f*odd/(8*k**3))
            be=round(f*even*(1-2*s)/(12*k*k))
            U[i]=(u,bo,be)
            U[-1-i]=(u,bo,-be)
    return M,U,H


def offsets(k,spec):
    if isinstance(spec,list):
        if len(spec)!=k or any(type(v) is not int for v in spec) or sum(spec):
            raise ValueError("invalid explicit phase levels")
        return spec
    u,o,e=spec if isinstance(spec,tuple) else (spec,0,0)
    values=[t*u+t*(k*k-t*t)*o+(3*t*t-k*k+1)*e for t in range(1-k,k,2)]
    if sum(values)!=0:
        raise ArithmeticError('phase offsets must have mean zero')
    return values


def slot(k,m0,m1,u0,u1,h0,h1):
    rho=F(0) if h0 is None or h1 is None else h0/h1
    T,P=kernel(k,rho)
    L=offsets(k,u0)
    R=[m1-m0+v for v in offsets(k,u1)]
    groups=[[] for _ in range(2*k-1 if u0 and u1 else k)]
    for a in range(k):
        for b,p in enumerate(P[a]):
            if p:
                w=R[b]-L[a]
                if w<0:
                    raise ValueError('negative quadrature weight')
                j=a+b if u0 and u1 else (b if u1 else a)
                groups[j].append((a,b,p,w))
    return T,P,L,R,groups


def check_slot(n,k,m0,m1,u0,u1,h0,h1,cap=F(17,20)):
    T,P,L,R,groups=slot(k,m0,m1,u0,u1,h0,h1)
    D=T*k
    C=cap.numerator
    N=cap.denominator*n*n
    a0=m0*D
    top=Q*D
    lf=[T*y for y in L]
    rf=[sum(P[a][b]*L[a] for a in range(k)) for b in range(k)]
    l2=T*sum(x*x for x in L)
    e=fl=fr=0
    knots=[]
    def vertex():
        x=a0+e
        if h1 is not None:
            h,j=h1.numerator,h1.denominator
            if N*h*h*sum((k*z-e)**2 for z in rf)>C*k*(j*x)**2:
                return False
        if h0 is not None:
            h,j=h0.numerator,h0.denominator
            if N*j*j*sum((k*z-e)**2 for z in lf)>C*k*(h*(top-x))**2:
                return False
        gap=C*x*(top-x)-N*(D*(l2+fl+fr)-e*e)
        if gap<0:
            return False
        if knots:
            last,_,_,g=knots[-1]
            quad=(N-C)*(e-last)**2
            peak=quad+g-gap
            if 0<peak<2*quad and 4*quad*g<peak*peak:
                return False
        knots.append((e,fl,fr,gap))
        return True
    if not vertex():
        return False
    for group in groups:
        de=0
        for a,b,p,w in group:
            pw=p*w
            de+=pw
            fl+=pw*L[a]
            fr+=pw*R[b]
            lf[a]+=pw
            rf[b]+=pw
        if de:
            e+=de
            if not vertex():
                return False
    if e!=(m1-m0)*D:
        raise ArithmeticError('wrong mass of a slot')
    # The minimum over each off-diagonal rectangle is at a vertex.
    for i,(x,_,rr,_) in enumerate(knots):
        slope=N*x-C*(a0+x)
        const=C*(a0+x)*(top-a0)-N*D*(l2+rr)
        if any(const+slope*y<N*D*ll for y,ll,_,_ in knots[i+1:]):
            return False
    return True


def dilated_module():
    try:
        from . import phase_dilated
    except ImportError:
        import phase_dilated
    return phase_dilated


def certify(design, upper=None):
    if design[1]=='dilated':
        n,_,m,k,*param=design
        target=n if upper is None else upper
        mod=dilated_module()
        M,U,H=mod.geometry(n,m,k,*param)
        return (mod.verify_end(target,m,k,M[0],U[0],H[0],param[7] if len(param)>7 else 0,param[9] if len(param)>9 else 0) and
                all(check_slot(target,k,M[i],M[i+1],U[i],U[i+1],H[i],H[i+1])
                    for i in range(len(M)//2)))
    n,m,k,*param=design
    target=n if upper is None else upper
    M,U,H=geometry(*design)
    cap=F(tail.data()['tables'][str(m)]['cap'])
    if (20*target*target*M[0]*cap.numerator >
        17*(Q-M[0])*cap.denominator):
        return False
    # Geometry and same-slot tests are invariant under joint reflection.
    # The weight, accumulated column, and accumulated row tests interchange.
    return all(check_slot(target,k,M[i],M[i+1],U[i],U[i+1],H[i],H[i+1])
               for i in range((len(M))//2))


@lru_cache(maxsize=1)
def records():
    return json.loads(COVER.read_text(encoding='utf-8'))


def design_for(n):
    for lo,hi,*params in records():
        if lo<=n<=hi:
            return (n,*params)
    raise ValueError(f'no phase-chain certificate for {n} slots')


def verify_cover(rows, end):
    tail.verify_tables()
    if not rows:
        raise ValueError('empty certificate')
    start=expected=rows[0][0]
    for lo,hi,*params in rows:
        if lo!=expected or hi<lo:
            raise ValueError('gap or overlap in phase-chain coverage')
        for n in range(lo,hi+1):
            if not certify((n,*params)):
                raise ValueError(f'phase-chain certificate failed at {n}')
        expected=hi+1
    if expected!=end+1:
        raise ValueError('wrong end of phase-chain coverage')
    return start


def _primitive(vec):
    g=gcd(*vec)
    if g==0:
        raise ArithmeticError('zero likelihood for the generated labels')
    return [v//g for v in vec] if g!=1 else vec


def _posterior(matrices,k,initial=None,terminal=None,with_messages=False):
    """Exact forward/backward smoothing. Matrices depend only on the labels."""
    from math import lcm
    def likelihood(v):
        if v is None:
            return [1]*k
        den=lcm(*(F(x).denominator for x in v))
        return _primitive([int(x*den) for x in v])
    fw=[likelihood(initial)]
    for entries in matrices:
        v=[0]*k
        for a,b,h,w in entries:
            v[b]+=fw[-1][a]*h
        fw.append(_primitive(v))
    back=likelihood(terminal)
    means=[]
    for i in reversed(range(len(matrices))):
        v=[0]*k
        z=moment=0
        for a,b,h,w in matrices[i]:
            term=h*back[b]
            v[a]+=term
            mass=term*fw[i][a]
            z+=mass
            moment+=mass*w
        means.append(F(moment,z*Q))
        back=_primitive(v)
    out=list(reversed(means))
    return (out,back,fw[-1]) if with_messages else out


def draw(n, masses, *, order=None, rng=None):
    """Finite chain interval only. Ideal posterior weights, returned as floats."""
    from math import lcm
    n=index(n)
    design=design_for(n)
    is_open=design[1]=='dilated'
    if is_open:
        _,_,m,k,*params=design
        mod=dilated_module()
        M,U,H=mod.geometry(n,m,k,*params)
    else:
        _,m,k,*_=design
        M,U,H=geometry(*design)
    if is_open:
        tilt=params[7] if len(params)>7 else 0
        def observe(ys,state,coordinates,ids,rng):
            return mod.tail_observation(m,ys,state,coordinates,ids,rng,tilt)
    else:
        observe=None
    return draw_geometry(n,m,k,M,U,H,masses,order,rng,observe)


def draw_geometry(n,m,k,M,U,H,masses,order,rng,observe):
    from math import lcm
    is_open = observe is not None
    rng=random if rng is None else rng
    prob=[F(str(x)) for x in masses]
    if not prob or min(prob)<0 or sum(prob)<=0:
        raise ValueError('supply nonnegative masses with positive sum')
    if order is None:
        ids=sorted(range(len(prob)),key=lambda i:(-prob[i],i))
    else:
        ids=[index(i) for i in order]
        if sorted(ids)!=list(range(len(prob))):
            raise ValueError('order must list each action ID exactly once')
    ids=[i for i in ids if prob[i]]
    if len(ids)==1:
        return [ids[0]]*n,[1/n]*n
    unit=lcm(*(prob[i].denominator for i in ids))
    weights=[int(prob[i]*unit) for i in ids]
    tot=sum(weights)
    cuts=list(accumulate(weights))[:-1]
    cuts2=[F(2*Q*z,tot) for z in cuts]
    chain_state=rng.randrange(k)
    if is_open:
        ys=[M[0]+v for v in offsets(k,U[0])]
        coord=[F(Q*x,tot) for x in cuts]
        left,ll,wwl=observe(ys,chain_state,coord,ids,rng)
    else:
        left,lw=tail.sample(m,M[0],False,cuts2,ids,rng,Q,integer_draw=True)
        right,rw=tail.sample(m,M[0],True,cuts2,ids,rng,Q,integer_draw=True)
    mid=[]
    observed=[]
    for i in range(len(M)-1):
        T,P,L,R,groups=slot(k,M[i],M[i+1],U[i],U[i+1],H[i],H[i+1])
        new=bisect_right(list(accumulate(P[chain_state])),rng.randrange(T))
        chosen=(chain_state+new if U[i] and U[i+1] else new if U[i+1] else chain_state)
        chain_state=new
        D=k*T
        edges=list(accumulate((sum(p*w for _,_,p,w in group) for group in groups),initial=D*M[i]))
        if edges[chosen]==edges[chosen+1]:
            # An all-zero-weight bin has no preferred position; assign its
            # observations to a quantile point in the slot without affecting unbiasedness.
            pos=edges[chosen]*tot
        else:
            pos=rng.randrange(edges[chosen]*tot,edges[chosen+1]*tot)
        scale=D*Q
        # Bisect exact action coordinates without converting any quantiles to floats.
        rank=bisect_right(cuts,pos//scale)
        mid.append(ids[rank])
        lo=(cuts[rank-1] if rank else 0)*scale
        hi=(cuts[rank] if rank<len(cuts) else tot)*scale
        likes=[]
        for x,y in zip(edges,edges[1:]):
            l,r=x*tot,y*tot
            likes.append(F(max(0,min(r,hi)-max(l,lo)),r-l) if r>l else F(lo<=l<hi))
        den=lcm(*(v.denominator for v in likes))
        entries=[(a,b,p*int(v*den),w) for group,v in zip(groups,likes) if v
                 for a,b,p,w in group]
        observed.append(entries)
    if is_open:
        right,rr,wwr=observe(ys,k-1-chain_state,[Q-x for x in coord[::-1]],ids[::-1],rng)
        right=right[::-1]
        mw,back,forward=_posterior(observed,k,ll,rr[::-1],True)
        mod=dilated_module()
        lw=mod.tail_weights(ll,wwl,back)
        rw=mod.tail_weights(rr,wwr,forward[::-1])[::-1]
        if sum(lw)+sum(mw)+sum(rw)!=1:
            raise ArithmeticError('posterior weights do not telescope')
        lw,rw=list(map(float,lw)),list(map(float,rw))
    else:
        mw=_posterior(observed,k)
        if sum(mw)!=F(M[-1]-M[0],Q):
            raise ArithmeticError('posterior weights do not telescope')
    labels=left+mid+right
    return (labels,[1/n]*n) if len(set(labels))==1 else (labels,lw+[float(v) for v in mw]+rw)


if __name__=='__main__':
    start=verify_cover(records(),658)
    print(f'Exact phase-chain certificates for each integer from {start} through 658.')
