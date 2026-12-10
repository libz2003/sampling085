"""Search for a one-sided tail table and export a rationally certified candidate.

With NumPy and SciPy installed, run the search from the repository root.
    python tools/search_phase_tail.py 12 --out /tmp/phase-tail-12.json
The output is a standalone candidate and does not overwrite the sampler's tables.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference.phase_tail import moments, verifies


def candidates(m, k, count, rng):
    grid=(np.arange(k+1)/k)**2
    nsub=k//m
    stratum=grid[::nsub]
    cdf=np.diff(grid).reshape(m,nsub).cumsum(axis=1)/np.diff(stratum)[:,None]
    cuts=np.unique(np.r_[0,cdf[:,:-1].ravel(),1])
    u=(cuts[1:]+cuts[:-1])/2
    base=np.stack([np.searchsorted(row,u) for row in cdf],axis=1)+np.arange(m)*nsub
    base_w=np.tile(np.diff(stratum),(len(u),1))
    t=np.linspace(0,1,m)
    amplitude=rng.uniform(.01,1.1,(count,1))
    phases=(1-t)*rng.uniform(-.3,1.2,(count,1))+t*rng.uniform(-.2,1.2,(count,1))
    for j in range(1,6):
        phases+=amplitude*rng.normal(size=(count,1))*np.sin(np.pi*j*t)/j**1.15
    phases+=rng.normal(size=(count,m))*rng.uniform(0,.15,(count,1))
    cells=np.sort(np.clip(((np.arange(m)+phases)*nsub).astype(int),0,k-1),axis=1)
    cells=cells[(np.diff(cells,axis=1)>0).all(axis=1)]
    x=(cells+.5)/k
    centre=(x[:,1:]+x[:,:-1])/2
    arithmetic=(x[:,1:]**2+x[:,:-1]**2)/2
    levels=centre**2+(arithmetic-centre**2)*rng.uniform(-1,2,(len(centre),1))
    levels+=rng.normal(size=centre.shape)*rng.uniform(0,.08,(len(centre),1))*centre/m
    weights=np.diff(np.c_[np.zeros(len(levels)),levels,np.ones(len(levels))],axis=1)
    good=weights.min(axis=1)>0
    return grid,np.vstack((base,cells[good])),np.vstack((base_w,weights[good]))


def solve(grid, cells, weights):
    k=len(grid)-1
    nr,m=cells.shape
    mass=np.zeros((nr,k))
    mass[np.arange(nr)[:,None],cells]=weights
    dev=np.c_[np.zeros(nr),mass.cumsum(axis=1)]-grid
    eq=np.vstack(((mass/np.diff(grid))[:,:-1].T,np.ones(nr)))
    cuts={}
    def pair(i,j):
        cuts[i,j]=(m*m*dev[:,i]*dev[:,j]/grid[i],0.)
    def diagonal(i,u):
        x=(1-u)*grid[i]+u*grid[i+1]
        gap=grid[i+1]-grid[i]
        cuts[i,'d',round(u,6)]=(m*m*((1-u)*dev[:,i]**2+u*dev[:,i+1]**2)/x,
                               m*m*u*(1-u)*gap**2/x)
    cuts['edge']=(m*m*dev[:,1]**2/grid[1],m*m*grid[1])
    for i in range(1,k): pair(i,i)
    for i in range(k): diagonal(i,.5)
    for _ in range(16):
        a=np.array([v for v,_ in cuts.values()])
        b=-np.array([v for _,v in cuts.values()])
        sol=linprog(np.r_[np.zeros(nr),1],A_ub=csc_matrix(np.c_[a,-np.ones(len(a))]),
                    b_ub=b,A_eq=csc_matrix(np.c_[eq,np.zeros(k)]),b_eq=np.ones(k),
                    method='highs', options={'primal_feasibility_tolerance':1e-8})
        if not sol.success:
            raise RuntimeError(sol.message)
        q=sol.x[:-1]
        use=q>1e-11
        cov=(dev[use].T*q[use])@dev[use]
        risk=sol.fun/(m*m)
        violation=np.triu(cov[1:k,1:k]/grid[1:k,None])-risk
        pairs=np.argwhere(violation>1e-7)
        before=len(cuts)
        for i,j in sorted(pairs,key=lambda z:violation[tuple(z)],reverse=True)[:75]:
            pair(int(i)+1,int(j)+1)
        for i in range(1,k):
            gap=grid[i+1]-grid[i]
            v0,v1=cov[i,i],cov[i+1,i+1]
            slope=(v1-v0)/gap+grid[i+1]+grid[i]
            x=np.sqrt(max(0,slope*grid[i]-v0-grid[i]**2))
            if grid[i]<x<grid[i+1]:
                u=(x-grid[i])/gap
                if ((1-u)*v0+u*v1+gap**2*u*(1-u))/x>risk+1e-7:
                    diagonal(i,u)
        if len(cuts)==before: break
    return cells[use],weights[use],q[use]


def round_mass(x, den):
    scaled=den*x/x.sum()
    ints=scaled.astype(np.int64)
    ints[np.argsort(ints-scaled)[:den-int(ints.sum())]]+=1
    return list(map(int,ints))


def pack(k,c,w,q):
    den=10**11
    m=c.shape[1]
    table={'slots':m,'cells':k,'rows':[[p,list(map(int,u)),round_mass(v,den)]
           for p,u,v in zip(round_mass(q,den),c,w) if p]}
    e,z=moments(table,den)
    lo,hi=0,10**9
    while lo<hi:
        mid=(lo+hi)//2
        if verifies(e,z,den,Fraction(mid,10**9)): hi=mid
        else: lo=mid+1
    cap=Fraction(lo,10**9)
    if not verifies(e,z,den,cap):
        raise RuntimeError('no valid rounded certificate')
    table['cap']=str(cap)
    return {'den':den,'tables':{str(m):table}},cap


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('slots',type=int)
    p.add_argument('--subdivisions',type=int,default=8)
    p.add_argument('--candidates',type=int,default=2400)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--seed',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if min(a.slots,a.subdivisions,a.candidates,a.rounds)<1: p.error('counts must be positive')
    seed=123+62*a.slots if a.seed is None else a.seed
    k=a.slots*a.subdivisions
    carry=None
    for r in range(a.rounds):
        g,c,w=candidates(a.slots,k,a.candidates,np.random.default_rng(seed+r))
        if carry is not None:
            c,w=np.vstack((c,carry[0])),np.vstack((w,carry[1]))
        carry=solve(g,c,w)
    doc,cap=pack(k,*carry)
    a.out.write_text(json.dumps(doc,separators=(',',':'))+'\n',encoding='utf-8')
    print(f'{a.slots} slots, certified one-sided coefficient {cap}, scaled {float(cap)*a.slots**2:.9f}')
