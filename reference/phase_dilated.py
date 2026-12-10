"""Random terminal masses for the two ends of a finite phase chain."""
from bisect import bisect_right
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
import json
from math import asin, isqrt, lcm, log, pi, sin, sqrt, tan

try:
    from . import phase_chain as pc, phase_tail as tail
except ImportError:
    import phase_chain as pc, phase_tail as tail

Q=pc.Q


@lru_cache(None)
def data():
    return json.loads(Path(__file__).with_name('phase_dilated_tables.json').read_text(encoding='utf-8'))


@lru_cache(None)
def raw_law(m,tilt=0):
    doc=data()
    tab=doc['tables'][str(m) if not tilt else f'{m}-{tilt}']
    den=doc['den']
    e,_=tail.moments(tab,den)
    rows=tab['rows']
    return den,e,rows,list(accumulate(r[0] for r in rows))


def nonnegative_quadratic(g0,gm,g1):
    if min(g0,g1)<0:
        return False
    a=2*(g0+g1-2*gm)
    b=g1-g0-a
    return not (a>0 and -2*a<b<0 and b*b>4*a*g0)


@lru_cache(None)
def rate(m,tilt=0):
    table=data()['tables'][str(m) if not tilt else f'{m}-{tilt}']
    den=data()['den']
    if table['slots']!=m:
        raise ValueError('wrong tail budget')
    e,z=tail.moments(table,den)
    lam=F(table['cap'])
    alpha=F(table.get('alpha','0'))
    if not (0<=alpha<1 and 0<lam<1 and 0<F(table['relative_cap'])<1):
        raise ValueError('invalid tail caps')
    beta=F(table['relative_cap'])
    if alpha==0 and not tail.verifies(e,z,den,lam):
        raise ValueError('one-sided tail bound failed')
    if alpha and not tilted_ok(e,z,den,lam,alpha):
        raise ValueError('tilted tail bound failed')
    if not tilted_ok(e,z,den,beta,F(1)):
        raise ValueError('relative tail bound failed')
    return lam,beta,alpha


def tilted_ok(e,z,den,cap,alpha):
    a,b=cap.numerator,cap.denominator
    f,h=alpha.numerator,alpha.denominator
    top=den*den
    dg=[]
    for i,x in enumerate(e):
        for j in range(i,len(e)):
            y=e[j]
            gap=a*x*(h*top-f*y)-b*h*(den*z[i][j]-x*y)
            if gap<0:
                return False
            if i==j:
                dg.append(gap)
    for i,(x,y) in enumerate(zip(e,e[1:])):
        q=(b*h-a*f)*(y-x)**2
        if not nonnegative_quadratic(dg[i],F(dg[i]+dg[i+1],2)-F(q,4),dg[i+1]):
            return False
    return True


def geometry(n,m,k,warp,scale,span,skew,odd,even,endscale,tilt=0,mass_gain=9998,bands=0):
    # Centres are placed directly between the two random terminal nodes.
    tab=data()['tables'][str(m) if not tilt else f'{m}-{tilt}']
    lam=F(tab['cap']);alpha=F(tab.get('alpha','0'));cap=F(17,20*n*n)
    aq=F(mass_gain,10000)*Q*min(cap/lam,cap/(lam*(1-alpha)+cap))
    a=aq.numerator//aq.denominator
    ang=asin(sqrt(a/Q)); b=warp/(1000*n)
    def clock(z):
        return z+b*log(tan(z))
    count=n-2*m
    if count<2:
        raise ValueError('too few middle slots')
    arc=clock(pi/2-ang)-clock(ang)
    gain=scale/(1_000_000 if scale>10000 else 1000)
    M=[0]*(count+1); U=[None]*(count+1); H=[None]*(count+1)
    for i in range(count//2+1):
        target=clock(ang)+arc*i/count
        z=ang+(pi/2-2*ang)*i/count
        for _ in range(14):
            z-=(clock(z)-target)/(1+2*b/sin(2*z))
        x=a if i==0 else round(Q*sin(z)**2)
        if 2*i==count:
            x=Q//2
        s=x/Q; h=n*sqrt(s*(1-s))
        d=arc/count/(1+2*b/sin(2*z))*sin(2*z)*gain*(1+span/(1000*h))
        if not i and endscale>0:
            A=n*n*s
            d=sqrt(12*.83*A)*(1-.20/sqrt(A))*endscale/(1000*n*n)
        u=round(Q*d/(2*k))
        o=round(2*k*u*odd/(1000*h*8*k**3))
        ee=round(2*k*u*even*(1-2*s)/(1000*h*12*k*k))
        xh=x+skew*(2*x-Q)*(2*k*u)//(1000*Q)
        factor=F(isqrt(pc.HUNIT**2*xh//(Q-xh)),pc.HUNIT) if x!=Q//2 else F(1)
        M[i],M[-1-i]=x,Q-x
        U[i],U[-1-i]=(u,o,ee),(u,o,-ee)
        H[i],H[-1-i]=factor,1/factor
    if not all(x<y for x,y in zip(M,M[1:])) or not all(x<y for x,y in zip(H,H[1:])):
        raise ValueError('invalid middle geometry')
    return M,U,H


def verify_end(n,m,k,mean,u,h,tilt=0,bands=0):
    lam,beta,alpha=rate(m,tilt)
    ys=[mean+v for v in pc.offsets(k,u)]
    if min(ys)<=0 or max(ys)>=Q:
        return False
    # Every cut in the tail has smaller relative conditional variance than
    # the terminal node. Its left-to-right projection test suffices.
    if 20*n*n*h*h*sum((y-mean)**2 for y in ys)>17*k*mean**2:
        return False
    if bands:
        try:
            from . import phase_profile
        except ImportError:
            import phase_profile
        return phase_profile.verifies(n,m,ys,bands,tilt)
    if not 0<lam<beta:
        raise ValueError('tail envelopes must intersect inside the support')
    pts=sorted({F(0),*map(F,ys),*(F(y)*(beta-lam)/(beta-alpha*lam) for y in ys)})
    def gap(x):
        truncated=[min(x,y) for y in ys]
        mean=sum(truncated,F(0))/k
        cond=sum(max(0,min(lam*(y-alpha*x),beta*(y-x))) for y in ys)/k
        var=sum(v*v for v in truncated)/k-mean*mean
        return F(17,20*n*n)*mean*(Q-mean)-x*cond-var
    a=gap(pts[0])
    for x,y in zip(pts,pts[1:]):
        b=gap(y)
        if not nonnegative_quadratic(a,gap((x+y)/2),b):
            return False
        a=b
    return True


def physical_cuts(ys,cuts):
    """Invert s=mean(min(x,Y)) for quantile coordinates measured in Q units."""
    size=len(ys)
    knots=[0,*sorted(set(ys))]
    ss=[F(sum(min(x,y) for y in ys),size) for x in knots]
    out=[]
    for t in cuts:
        if t>=ss[-1]:
            out.append(F(knots[-1]))
        else:
            j=bisect_right(ss,t)-1
            out.append(knots[j]+(t-ss[j])*(knots[j+1]-knots[j])/(ss[j+1]-ss[j]))
    return out


def tail_observation(m,ys,state,cuts,ids,rng,tilt=0):
    """Draw action labels given the terminal phase; return likelihoods for all phases."""
    den,edges,rows,cum=raw_law(m,tilt)
    ce=[F(e,den**2) for e in edges]
    xs=physical_cuts(ys,cuts)
    def bounds(y):
        return [min(F(1),x/y) for x in xs]
    ends=bounds(ys[state]); unit=lcm(den**2,*(z.denominator for z in ends))
    E=[int(s*unit) for s in ends]; B=[int(s*unit) for s in ce]
    row=rows[bisect_right(cum,rng.randrange(den))]
    ranks=[bisect_right(E,rng.randrange(B[j],B[j+1])) for j in row[1]]
    likes=[];weighted=[]
    for y in ys:
        e=[F(0),*bounds(y),F(1)]
        ov={}
        like=F(0);v=[F(0)]*m
        for prior,c,w in rows:
            joint=F(prior,den)
            for j,r in zip(c,ranks):
                key=(j,r)
                if key not in ov:
                    ov[key]=max(0,min(ce[j+1],e[r+1])-max(ce[j],e[r]))/(ce[j+1]-ce[j])
                joint*=ov[key]
                if not joint:
                    break
            if joint:
                like+=joint
                for i,ww in enumerate(w):
                    v[i]+=joint*ww
        likes.append(like)
        weighted.append([val*y/(den*Q) for val in v])
    return [ids[r] for r in ranks],likes,weighted


def tail_weights(likes,weighted,other):
    den=sum(l*x for l,x in zip(likes,other))
    return [sum(v*x for v,x in zip(column,other))/den for column in zip(*weighted)]
