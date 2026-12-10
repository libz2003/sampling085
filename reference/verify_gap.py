"""Check every budget in 21..138 from its declared rational sampling law."""
from fractions import Fraction as F
try:
    from . import adjacent_bins as adj, joint_chain as joint
except ImportError:
    import adjacent_bins as adj, joint_chain as joint


def verify_budget(n):
    row_table=(adj.ROOT/f"{n}.json.gz").is_file()
    chain_table=(joint.ROOT/f"{n}.json.gz").is_file()
    if row_table==chain_table:
        raise ValueError(f"expected exactly one certificate for n={n}")
    if row_table:
        doc=adj.load(n)
        bound=F(doc["scaled_bound"])
        adj.verify(doc,n,bound)
    else:
        bound=joint.verify(n)
    if not 0<bound<=F(8499,10000):
        raise ValueError(f"budget {n} exceeds the published bound")
    return bound


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budgets",type=int,nargs="*",help="default: all 118 budgets")
    args=parser.parse_args()
    budgets=args.budgets or list(range(21,139))
    if any(n not in range(21,139) for n in budgets):
        parser.error("budgets must lie between 21 and 138")
    checked={n:verify_budget(n) for n in budgets}
    for lo,hi in ((21,58),(59,82),(83,138)):
        sub={n:c for n,c in checked.items() if lo<=n<=hi}
        if sub:
            n=max(sub,key=sub.get)
            print(f"{len(sub)} budgets in [{lo}, {hi}]. Largest declared bound {sub[n]} ({float(sub[n]):.6f}), attained in the list at n={n}.",flush=True)
    print(f"Exact verification passed for {len(checked)} budgets.")
