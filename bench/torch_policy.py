"""CPU batch-one PyTorch end-to-end benchmark; sampling returns host action labels."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter_ns
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sampling085 import Sampler


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(863071)
    net = nn.Sequential(nn.Linear(args.input,args.hidden),nn.ReLU(),
                        nn.Linear(args.hidden,args.hidden),nn.ReLU(),
                        nn.Linear(args.hidden,args.actions),nn.Softmax(dim=-1)).eval()
    for layer in net:
        if isinstance(layer,nn.Linear):
            scale=math.sqrt(6/layer.in_features)
            layer.weight.uniform_(-scale,scale)
            layer.bias.uniform_(-.01,.01)
    observations=list(torch.empty(1024,args.input).uniform_(-math.sqrt(3),math.sqrt(3)).unbind())
    methods=("mlp","one","iid","c","d")
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["n","input","hidden","actions","steps","rounds"]+
                    [f"{m}_{stat}_us" for m in methods for stat in ("median","p25","p75")])
    for n in args.n or range(2,9):
        with Sampler(n,14711+n) as sampler:
            def measure(method,count,offset):
                start=perf_counter_ns()
                for j in range(count):
                    p=net(observations[(j+offset)%len(observations)])
                    if method=="one" or method=="iid":
                        torch.multinomial(p,1 if method=="one" else n,replacement=True).tolist()
                    elif method=="c" or method=="d":
                        sampler.step(p.numpy(), "C" if method=="c" else "D")
                return (perf_counter_ns()-start)/(1000*count)
            times={m:[] for m in methods}
            for m in methods:
                measure(m,min(args.steps,150),0)
            for r in range(args.rounds):
                order=(r+n)%len(methods)
                for m in methods[order:]+methods[:order]:
                    times[m].append(measure(m,args.steps,67*r))
            row=[n,args.input,args.hidden,args.actions,args.steps,args.rounds]
            for m in methods:
                q1,_,q3=quantiles(times[m],n=4,method="inclusive")
                row+=list(map(lambda v: round(v,4),(median(times[m]),q1,q3)))
            writer.writerow(row)
            sys.stdout.flush()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k,v in (("input",64),("hidden",128),("actions",100),("steps",900),("rounds",9)):
        parser.add_argument("--"+k,type=int,default=v)
    parser.add_argument("--n",type=int,action="append")
    args=parser.parse_args()
    if min(args.input,args.hidden,args.actions,args.steps)<=0 or args.rounds<2 or any(n<=0 for n in args.n or []):
        parser.error("dimensions, n and steps must be positive; rounds must be at least 2")
    run(args)
