"""Private binary RPC for standalone C clients of the certified large-budget engine."""
from array import array
from decimal import localcontext
from pathlib import Path
import struct
import sys

# The C library resolves this script relative to itself and launches Python in isolated mode.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference.runtime import LargeSampler, PRECISION

HEADER=struct.Struct('=iii')
STATUS=struct.Struct('=i')
PROB=struct.Struct('=d')


def receive(stream,code,n):
    raw=stream.read(4*n)
    if len(raw)!=4*n:
        raise EOFError
    out=array(code)
    out.frombytes(raw)
    return out


def main():
    n,seed=map(int,sys.argv[1:])
    sampler=LargeSampler(n,seed)
    source,sink=sys.stdin.buffer,sys.stdout.buffer
    sink.write(STATUS.pack(0))
    sink.flush()
    while True:
        head=source.read(HEADER.size)
        if not head:
            return
        op,mode,arg=HEADER.unpack(head)
        try:
            if op==0:
                p=receive(source,'f',arg)
                order=receive(source,'i',arg) if mode else None
                with localcontext(PRECISION):
                    sampler.prepare(p,order)
                payload=()
            else:
                actions=receive(source,'i',n) if op==2 else None
                if op==2 and any(a<0 or a>=sampler.count for a in actions):
                    raise ValueError('invalid ID')
                if mode&2 and sampler.m<n:
                    sink.write(STATUS.pack(-2))
                    sink.flush()
                    continue
                if op==1:
                    a,w=sampler.draw(mode,arg)
                    payload=(array('i',a),array('d',w))
                elif op==2:
                    q,w=sampler.query(actions,mode)
                    payload=(PROB.pack(q),array('d',w))
                else:
                    raise ValueError('unknown operation')
        except (ValueError,KeyError,ArithmeticError,MemoryError):
            sink.write(STATUS.pack(-1))
        else:
            sink.write(STATUS.pack(0))
            for part in payload:
                sink.write(part)
        sink.flush()


if __name__=='__main__':
    main()
