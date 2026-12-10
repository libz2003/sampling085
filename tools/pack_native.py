"""Freeze the certified laws into deterministic, indexed integer data for C++.

The shared library embeds the resulting files. Normal builds do not run Python.
"""
from bisect import bisect_left
from fractions import Fraction as F
from pathlib import Path
import argparse
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference import adjacent_bins as adj, joint_chain, phase_chain as pc
from reference import phase_dilated, phase_fine, phase_grid as pg, phase_tail


class Record(bytearray):
    def integer(self, x):
        if x < 0:
            raise ValueError("negative unsigned field")
        while x >= 128:
            self.append((x & 127) | 128)
            x >>= 7
        self.append(x)

    def signed(self, x):
        self.integer(2*x if x >= 0 else -2*x-1)

    def differences(self, values, order):
        # Smooth integer grids have small higher differences on each half.
        state = [0]*order
        for value in values:
            d = value
            for i in range(order):
                d, state[i] = d-state[i], d
            self.signed(d)


def row_record(groups, slots, bins, offset, total, reflect=False):
    r = Record()
    for x in (slots,bins,offset,total,int(reflect),len(groups)):
        r.integer(x)
    for rows in groups:
        r.integer(len(rows))
        for prior, positions, weights in rows:
            r.integer(prior)
            for z,w in zip(positions,weights):
                r.integer(z)
                r.integer(w)
    return r


def basis_record(k):
    r = Record()
    for _,den,matrix in pc.bases(k):
        r.integer(den)
        for i,row in enumerate(matrix):
            for x in row[:i+1]:
                r.integer(x)
    return r


def chain_record(n):
    if n <= 138:
        d = joint_chain.load(n)
        m,k,means,offsets,seps = joint_chain.validate_geometry(n,d)
        tail = 0
    else:
        design = pc.design_for(n)
        if design[1] == 'dilated':
            _,_,m,k,*params = design
            means,offsets,seps = phase_dilated.geometry(n,m,k,*params)
            tail = 2000 + m  # the released designs use tilt=0
            assert len(params)<=7 or params[7]==0
        else:
            _,m,k,*_ = design
            means,offsets,seps = pc.geometry(*design)
            tail = 1000 + m
    r = Record()
    for x in (m,k,tail,len(means)):
        r.integer(x)
    for x,off in zip(means,offsets):
        r.integer(x)
        if isinstance(off,list):
            r.integer(2)
            for v in off:
                r.signed(v)
        elif isinstance(off,tuple):
            r.integer(1)
            for v in off:
                r.signed(v)
        else:
            r.integer(0)
            r.signed(off)
    rates = [b[0] for b in pc.bases(k)]
    for left,right in zip(seps,seps[1:]):
        rho = F(0) if left is None or right is None else left/right
        h = bisect_left(rates,rho)
        fraction = F(1) if rho == rates[h] else (rho-rates[h-1])/(rates[h]-rates[h-1])
        for x in (h,fraction.numerator,fraction.denominator):
            r.integer(x)
    return r


def grid_record(data):
    e,t,m,_ = data[:4]
    assert all(x+y == pg.GRID for x,y in zip(e,reversed(e)))
    r = Record()
    for x in (len(e),m,data[4] if len(data)>4 else 0):
        r.integer(x)
    r.differences(e[:(len(e)+1)//2],4)
    r.differences(t,3)
    return r


def write_records(path, records, check):
    records = sorted(records,key=lambda p:p[0])
    header = bytearray(b'S85PACK1') + struct.pack('<I',len(records))
    pos = len(header)+len(records)*8
    for key,data in records:
        header.extend(struct.pack('<II',key,pos))
        pos += len(data)
    if check:
        with path.open('rb') as stream:
            if stream.read(len(header)) != header:
                raise ValueError(f"{path.name} has a different index")
            for key,data in records:
                if stream.read(len(data)) != data:
                    raise ValueError(f"{path.name} differs at record {key}")
            if stream.read(1):
                raise ValueError(f"{path.name} has extra data")
    else:
        with path.open('wb') as stream:
            stream.write(header)
            for _,data in records:
                stream.write(data)
    print(path.name, pos, "bytes verified" if check else "bytes written", flush=True)


def finite(check):
    entries = []
    for n in range(21,83):
        d = adj.load(n)
        entries.append((n,row_record([d['rows']],n,d['bins'],d['offset_total'],d['weight_total'],d['reflect'])))
    joint = joint_chain.load('tail8-phase24')
    entries.append((1000,row_record(joint['states'],joint['slots'],joint['bins'],
                                    joint['offset_total'],joint['weight_total'])))
    for mod,base in [(phase_tail,2000),(phase_dilated,3000)]:
        d=mod.data()
        for name,t in d['tables'].items():
            if name.isdigit():
                entries.append((base+int(name), row_record([t['rows']],int(name),t['cells'],1,d['den'])))
    ks = {joint_chain.load(n)['phases'] for n in range(83,139)}
    ks.update(design[4] if design[2]=='dilated' else design[3] for design in pc.records())
    entries += [(4000+k,basis_record(k)) for k in sorted(ks)]
    entries += [(n,chain_record(n)) for n in range(83,659)]
    write_records(ROOT/'data'/'finite.s85',entries,check)


def grids(check):
    records = []
    for _,hi,*args in phase_fine.records()[0]:
        records.append((hi,grid_record(phase_fine.prepared(*args))))
    for _,hi,c in pg._records()[0]:
        records.append((hi,grid_record(pg._prepared(hi,c))))
    write_records(ROOT/'data'/'grids.s85',records,check)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='compare against the released binary data')
    parser.add_argument('sections',nargs='*',metavar='finite|grids')
    args=parser.parse_args()
    sections=args.sections or ['finite','grids']
    for section in sections:
        if section not in ('finite','grids'):
            parser.error(f'unknown section {section}')
        (finite if section=='finite' else grids)(args.check)
