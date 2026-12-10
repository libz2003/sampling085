"""Exact local variance tests for the short-budget shifted phase grids."""
from functools import lru_cache
from fractions import Fraction
from math import isqrt
import json
from pathlib import Path

try:
    from . import phase_grid as pg, phase_tail as tail
except ImportError:
    import phase_grid as pg, phase_tail as tail

Q, P, J = pg.GRID, 1 << 36, 512
COVER = Path(__file__).with_name('phase_fine_cover.json')


@lru_cache(maxsize=1)
def _rates():
    return [(int(m), Fraction(t['cap'])) for m,t in tail.data()['tables'].items()]


def _tail_choice(x,n):
    m = pg._ceil_sqrt(20*n*n*x,17*(Q-x))
    out = (m, 0)
    for k,cap in _rates():
        if 20*n*n*x*cap.numerator <= 17*(Q-x)*cap.denominator:
            out = min(out,(k,k))
    return out


def _grid(n,centered,alpha,beta):
    # d² <= (51/(5n²)) (l+alpha*d/100)(1-r+alpha*d/100).
    A = 5*n*n*10000+51*alpha*(100-alpha)
    x = Q//2
    if centered:
        lo, hi = 0, x
        while lo<hi:
            d=(lo+hi+1)//2
            if 5*n*n*(200*d)**2 <= 51*(100*x-(100-2*alpha)*d)**2:
                lo=d
            else:
                hi=d-1
        x-=lo
    h=[x]
    while 20*n*n*x>4*(Q-x):
        b=5100*((100-alpha)*Q-100*x)
        d=(isqrt(b*b+4*A*510000*x*(Q-x))-b)//(2*A)
        if d <= 0:
            raise ArithmeticError('grid is too coarse')
        if d >= x:
            break
        x-=d
        h.append(x)
    left=h[::-1]
    e=left+[Q-y for y in (h if centered else h[1:])]
    ds=[r-l for l,r in zip(e,e[1:])]
    K=len(ds)
    H=[]
    for i,(l,r) in enumerate(zip(e,e[1:])):
        if 2*i+1<K:
            a=100*Q*(r+l)-2*beta*(Q-r-l)*(r-l)
            H.append((isqrt(P*P*a//(200*Q*Q-a)),P))
        elif 2*i+1==K:
            H.append((1,1))
        else:
            H.append(H[K-1-i][::-1])
    ticks=[0]
    for (a,b),(c,d) in zip(H,H[1:]):
        if a*d>b*c:
            raise ValueError('separation factors must be increasing')
        ticks.append(ticks[-1]+pg.TICKS-(pg.TICKS*a*d//(b*c)))
    return e,ds,H,ticks


@lru_cache(maxsize=J+1)
def _edge_ratio(j):
    # Upper bound for sqrt(4v³-3v⁴) on a half-cell at v=sqrt(j/J).
    if j==0:
        return 0
    v=pg._ceil_sqrt(P*P*j,J)
    return pg._ceil_sqrt(v**3*(4*P-3*v),P*P)


def _full_sd(L,R,C):
    # C/J = 2(s-y)+L. Round the inverse phase toward the larger variance.
    d=R-L
    if d==0:
        return L
    root=isqrt((L*J)**2+d*C*J)
    if d>0:
        u=min(P,(C*P+L*J+root-1)//(L*J+root))
    else:
        u=max(0,C*P//(L*J+root+1))
    val=L*L*P**4+2*L*d*u*u*(3*P-2*u)*P+d*d*u**3*(4*P-3*u)
    return pg._ceil_sqrt(val,P**4)


def _half_ok(n,y,M,L,R,hi,other,left,outer):
    # For the left endpoint of a pair of cuts bound (a*f+b*g)/s.
    # For the right endpoint bound (a*f+b*g)/(1-s). f,g are sqrt(12 Var)
    # with the adjoining phase shared and separated respectively.
    h,i=hi
    v,w=other
    if left:
        a,b,c=v*i,h*w-v*i,w*i
        d,e,k=i,0,h
    else:
        a,b,c=h,0,i
        d,e,k=w*h,i*v-w*h,h*v
    cache={}
    def bounds(j):
        if j not in cache:
            g=(M*_edge_ratio(j)+P-1)//P
            f=g if outer else _full_sd(L,R,L*J+(M*j if left else -M*j))
            cache[j]=f,g
        return cache[j]
    todo=[(0,J)]
    while todo:
        j0,j1=todo.pop()
        f=max(bounds(j0)[0],bounds(j1)[0])
        g=bounds(j1)[1]
        low=2*J*y+(M*j0 if left else -M*j1)
        high=2*J*(Q-y)+(-M*j1 if left else M*j0)
        if (5*(2*J*n*(a*f+b*g))**2 <= 51*(c*low)**2
                and 5*(2*J*n*(d*f+e*g))**2 <= 51*(k*high)**2):
            continue
        if j1-j0==1:
            return False
        mid=(j0+j1)//2
        todo.extend(((j0,mid),(mid,j1)))
    return True


def _cell(n,e,ds,H,i,edge=False):
    m=ds[i]
    # Symmetry lets us verify just the cells on and to the left of the centre.
    left=ds[i-1] if i else 0
    right=ds[i+1] if i+1<len(ds) else 0
    return (_half_ok(n,e[i],m,left,m,H[i],H[i] if edge else H[i-1],True,edge)
            and _half_ok(n,e[i+1],m,m,right,H[i],H[i+1],False,False))


def layout(n,centered,alpha,beta,*,limit=None,materialize=False,preselected=None):
    e,ds,H,t=_grid(n,centered,alpha,beta)
    K=len(ds)
    choices=[]
    for i in range((K-1)//2):
        if preselected is not None and i!=preselected:
            continue
        m,law=_tail_choice(e[i],n)
        if m>35:
            break
        b=(t[K-i-1]-t[i]+pg.TICKS-1)//pg.TICKS
        cost=2*m+K-2*i+1+b
        if limit is None or cost<=limit:
            choices.append((cost,i,m,law))
    choices.sort()
    done=(K-1)//2+1
    failed=-1
    for cost,i,m,law in choices:
        if i<failed:
            continue
        for j in range(done-1,i,-1):
            if not _cell(n,e,ds,H,j):
                failed=j
                break
            done=j
        if i<failed or not _cell(n,e,ds,H,i,True):
            continue
        if materialize:
            tt=t[i:K-i]
            return cost,e[i:K-i+1],[z-tt[0] for z in tt],m,law
        return cost,i,m,law
    return None


def make_cover(top, low=17):
    alphas = (32,36,38,34,30,28,24,40)
    betas = (10,12,8,14,6)
    t=top
    rows=[]
    while t>=low:
        found=None
        for delta in (0,1,2):
            for b in betas:
                for a in alphas:
                    for c in (0,1):
                        p=layout(t+delta,c,a,b,limit=t)
                        if p is not None:
                            found=[p[0],t,t+delta,c,a,b,p[1]]
                            break
                    if found: break
                if found: break
            if found: break
        if not found: break
        rows.append(found)
        t=found[0]-1
        if len(rows)%50==0:
            print(f'{len(rows)} fine intervals, reached {t+1}',flush=True)
    return list(reversed(rows)),t


@lru_cache(maxsize=1)
def records():
    rows=json.loads(COVER.read_text(encoding='utf-8'))
    return rows,[r[1] for r in rows]


def verify_cover(rows,top):
    tail.verify_tables()
    for lo,hi,t,c,a,b,i in reversed(rows):
        if not (0<lo<=hi==top and t>=hi and c in (0,1) and 0<=a<50 and 0<=b<50):
            raise ValueError('invalid fine interval')
        law=layout(t,c,a,b,limit=lo,preselected=i)
        if law is None:
            raise ArithmeticError(f'fine certificate failed at {t}')
        top=lo-1
    return top+1


@lru_cache(maxsize=6)
def prepared(target,c,a,b,i):
    _,e,t,m,law=layout(target,c,a,b,materialize=True,preselected=i)
    return e,t,m,sorted({(-v)%pg.TICKS for v in t}),law
