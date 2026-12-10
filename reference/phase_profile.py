"""Sharper exact one-sided covariance envelopes for selected boundary tables."""
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt

S=10**9


def ceilq(x):
    return -(-x.numerator//x.denominator)


@lru_cache(None)
def bands(m,J,tilt=0):
    try:
        from . import phase_dilated as pd,phase_tail as tail
    except ImportError:
        import phase_dilated as pd,phase_tail as tail
    doc=pd.data();den=doc['den']
    table=doc['tables'][str(m) if not tilt else f'{m}-{tilt}']
    e,z=tail.moments(table,den);E=den*den
    edges=[F(x,E) for x in e]
    grid=sorted({*edges,*(F(i,J) for i in range(J+1))})
    out=[0]*J
    for l,r in zip(grid,grid[1:]):
        j=min(len(e)-2,bisect_right(edges,l)-1)
        w=e[j+1]-e[j]
        slope=F(z[j+1][j+1]-z[j][j],den*w)
        intercept=F(z[j][j],den**3)-slope*edges[j]
        best=0
        for v in (l,r):
            # For fixed v, the maximum over the first cut is at a native
            # knot, on the diagonal, or at the limiting first cut.
            x,y=v.numerator,v.denominator
            p=x*E-e[j]*y
            if j:
                for i in range(1,j+1):
                    num=z[i][j]*w*y+(z[i][j+1]-z[i][j])*p-x*w*den*e[i]
                    div=den*e[i]*w*y
                    best=max(best,-(-S*num//div))
            diag=slope+(intercept/v if v else 0)-v
            best=max(best,ceilq(S*diag))
        if intercept<0 and l*l < -intercept < r*r:
            # max(slope + intercept/v - v) = slope - 2 sqrt(-intercept).
            q=-intercept
            best=max(best,ceilq(S*slope)-2*isqrt(S*S*q.numerator//q.denominator))
        b=(l*J).__floor__()
        out[b]=max(out[b],best)
    return out


def verifies(n,m,ys,J,tilt=0):
    try:
        from . import phase_dilated as pd
    except ImportError:
        import phase_dilated as pd
    _,beta,_=pd.rate(m,tilt)
    if (S*beta).denominator!=1:
        raise ValueError('relative cap is off the profile lattice')
    b=int(S*beta);upper=bands(m,J,tilt)
    ev=defaultdict(lambda:[0,0,0,0,0])
    for y in ys:
        old0=old1=0
        def change(t,c,d):
            nonlocal old0,old1
            if (c,d)!=(old0,old1):
                v=ev[t];v[0]+=c-old0;v[1]+=d-old1
                old0,old1=c,d
        for j,u in enumerate(upper):
            lo,hi=F(j*y,J),F((j+1)*y,J)
            cut=F(y*(b-u),b)
            if cut<=lo:
                change(lo,b*y,-b)
            else:
                change(lo,u*y,0)
                if cut<hi:
                    change(cut,b*y,-b)
        change(F(y),0,0)
        v=ev[F(y)];v[2]-=1;v[3]+=y;v[4]+=y*y
    # Check both one-sided values at a jump of the tabulated envelope.
    k=h=len(ys);N=20*n*n;D0=D1=y0=y2=0
    Q=pd.Q
    pts=sorted(ev)
    for l,r in zip(pts,pts[1:]):
        dc,ds,dh,d0,d2=ev[l]
        D0+=dc;D1+=ds;h+=dh;y0+=d0;y2+=d2
        a=(N-17)*S*h*h-N*k*(S*h+D1)
        b=17*Q*k*S*h+2*(N-17)*S*y0*h-N*k*D0
        c=17*Q*k*S*y0+(N-17)*S*y0*y0-N*k*S*y2
        for t in (l,r):
            x,y=t.numerator,t.denominator
            if a*x*x+b*x*y+c*y*y<0:
                return False
        if a>0 and -b*l.denominator>2*a*l.numerator and -b*r.denominator<2*a*r.numerator and b*b>4*a*c:
            return False
    return True
