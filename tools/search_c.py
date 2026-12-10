"""Offline candidate search for finite C budgets. NumPy, SciPy and CPU PyTorch.

python tools/search_c.py 12 --work /tmp/candidates
python tools/pack_c_tables.py /tmp/candidates/final-12.npz --out /tmp/strategies.json

The search is numerical. Only the integer certificate emitted by pack_c_tables
establishes a bound. No optimization library is needed to build or run the sampler.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix


def seed_rows(n, subdivisions, count, seed):
    k = n * subdivisions
    edges = np.sin(np.pi * np.arange(k+1) / (2*k))**2
    edges[-1] = 1
    rng = np.random.default_rng(seed)
    # A common quantile across ordinary Fisher strata provides a feasible
    # starting mixture for the exact marginal constraints of the linear program.
    strata = edges[::subdivisions]
    cdf = np.diff(edges).reshape(n, subdivisions).cumsum(axis=1) / np.diff(strata)[:, None]
    phases = np.unique(np.r_[0., cdf[:, :-1].ravel(), 1.])
    u = (phases[1:]+phases[:-1])/2
    base = np.vstack([np.searchsorted(p, u) for p in cdf]).T + np.arange(n)*subdivisions
    base_weights = np.tile(np.diff(strata), (len(u), 1))
    # Smooth perturbations in angular coordinates give alternative cell sets.
    i = np.linspace(0, 1, n)
    ends = rng.uniform(.005, 1.05, (count, 2))
    amplitude = rng.uniform(0, .85, (count, 1))
    phase = ends[:, 0, None] + (1-ends[:, 1, None]-ends[:, 0, None])*i
    for j in range(1, 6):
        phase += rng.normal(0, 1, (count, 1))*np.sin(np.pi*j*i)*amplitude/j**1.15
    phase += rng.normal(0, 1, (count, n))*rng.uniform(0, .10, (count, 1))
    cells = np.sort(np.clip(((np.arange(n)+phase)*subdivisions).astype(int), 0, k-1), axis=1)
    cells = cells[(np.diff(cells, axis=1)>0).all(axis=1)]
    v = (cells+.5)/k
    center = (v[:, 1:]+v[:, :-1])*.5
    mass = (1-np.cos(np.pi*v))*.5
    midpoint = (1-np.cos(np.pi*center))*.5
    arith = .5*(mass[:, 1:]+mass[:, :-1])
    levels = midpoint+(arith-midpoint)*rng.uniform(-.45, 1.25, (len(cells), 1))
    jitter = rng.normal(0, 1, (len(cells), n-1))*rng.uniform(0, .035, (len(cells), 1))
    levels += jitter*np.sin(np.pi*center)/n
    w = np.diff(np.column_stack([np.zeros(len(cells)), levels, np.ones(len(cells))]), axis=1)
    keep = w.min(axis=1)>0
    return edges, np.vstack([base, cells[keep]]), np.vstack([base_weights, w[keep]])


class GridProgram:
    """Restricted linear program with separation of prefix covariance inequalities."""

    def __init__(self, n, subdivisions, *, cell_count=None):
        self.n, self.k = n, n*subdivisions if cell_count is None else cell_count
        k = self.k
        self.edges = (1-np.cos(np.pi*np.arange(k+1)/k))*.5
        self.half = k//2
        self.keys = dict.fromkeys([("tail", 1, 1)] +
                                  [("pair", i, i) for i in range(1, self.half+1)] +
                                  [("diag", i, .5) for i in range(self.half)])

    def terms(self, key):
        kind, i, j = key
        e = self.edges
        if kind == "tail":
            return [(1, 1, 1/e[1])], e[1]
        if kind == "pair":
            return [(i, j, 1/(e[i]*(1-e[j])))], 0.
        u = j
        x = (1-u)*e[i]+u*e[i+1]
        den = x*(1-x)
        return [(i, i, (1-u)/den), (i+1, i+1, u/den)], u*(1-u)*(e[i+1]-e[i])**2/den

    def solve(self, cells, weights):
        e, k, n, count = self.edges, self.k, self.n, len(cells)
        mass = np.zeros((count, k))
        mass[np.arange(count)[:, None], cells] = weights
        prefixes = np.column_stack((np.zeros(count), mass.cumsum(1)))
        prefixes[:, -1] = 1
        deviations = prefixes-e
        marginals = (mass+mass[:, ::-1])[:, :self.half].T/(2*np.diff(e)[:self.half, None])
        eq = np.vstack([marginals[:-1], np.ones(count)])
        for _ in range(65):
            a = np.zeros((len(self.keys), count+1))
            b = np.zeros(len(self.keys))
            for row, key in enumerate(self.keys):
                terms, constant = self.terms(key)
                for i, j, factor in terms:
                    a[row, :count] += .5*n*n*factor*(deviations[:, i]*deviations[:, j] +
                                                     deviations[:, k-i]*deviations[:, k-j])
                a[row, count], b[row] = -1., -constant*n*n
            opt = linprog(np.r_[np.zeros(count), 1], A_ub=csc_matrix(a), b_ub=b,
                          A_eq=csc_matrix(np.column_stack([eq, np.zeros(len(eq))])),
                          b_eq=np.ones(len(eq)), method="highs",
                          options={"primal_feasibility_tolerance": 2e-9, "dual_feasibility_tolerance": 2e-9})
            if not opt.success:
                raise RuntimeError(opt.message)
            q = opt.x[:count]
            active = q>1e-13
            cov = (deviations[active].T*q[active])@deviations[active]
            cov = (cov+cov[::-1, ::-1])*.5
            cap = opt.fun/(n*n)
            gaps = np.triu(cov[1:k, 1:k]/(e[1:k, None]*(1-e[None, 1:k])))-cap
            ii, jj = np.nonzero(gaps>3e-7/(n*n))
            hard = sorted(((gaps[i, j], i+1, j+1) for i, j in zip(ii, jj) if i+j<=k-2),
                          reverse=True)[:35]
            new = [("pair", i, j) for _, i, j in hard]
            worst = max(cap, cap+np.max(gaps))
            for i, (l, r) in enumerate(zip(e[:self.half], e[1:])):
                slope = ((cov[i+1, i+1]+r*r)-(cov[i, i]+l*l))/(r-l)
                t = (slope-cap)/(2*(1-cap))
                if l<t<r:
                    u = (t-l)/(r-l)
                    value = ((1-u)*cov[i, i]+u*cov[i+1, i+1]+u*(1-u)*(r-l)**2)/(t*(1-t))
                    worst = max(worst, value)
                    if value>cap+5e-7/(n*n):
                        new.append(("diag", i, round(float(u), 7)))
            prev = len(self.keys)
            self.keys.update(dict.fromkeys(new))
            if prev == len(self.keys):
                break
        else:
            raise RuntimeError("cut separation did not converge")
        # Dual prices give a quadratic objective in the prefix heights of a new row.
        hessian = np.zeros((k+1, k+1))
        dual = -opt.ineqlin.marginals
        for key, weight in zip(self.keys, dual):
            if weight<=1e-12:
                continue
            for i, j, factor in self.terms(key)[0]:
                value = weight*n*n*factor*.25
                for a, b in [(i, j), (j, i), (k-i, k-j), (k-j, k-i)]:
                    hessian[a, b] += value
        half_prices = np.r_[-opt.eqlin.marginals[:-1], 0]/(2*np.diff(e)[:self.half])
        prices = np.r_[half_prices, half_prices[::-1]]
        linear = np.r_[0., prices]-np.r_[prices, 0.]-2*(hessian@e)
        self.keys = {key: None for key, v in zip(self.keys, dual)
                     if v>1e-11 or key[0]=="tail" or (key[0]=="pair" and key[1]==key[2])
                     or (key[0]=="diag" and key[2]==.5)}
        return q, worst, hessian, linear

    def price_rows(self, cells, weights, hessian, linear):
        k, n, e = self.k, self.n, self.edges
        left = cells+1
        right = np.column_stack([left[:, 1:], np.full(len(left), k+1)])
        sums = np.pad(hessian.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        costs = np.r_[0., linear.cumsum()]
        a = (sums[right[:, :, None], right[:, None, :]]-sums[left[:, :, None], right[:, None, :]]
             - sums[right[:, :, None], left[:, None, :]]+sums[left[:, :, None], left[:, None, :]])
        b = costs[right]-costs[left]
        z = weights.cumsum(1)
        z[:, -1] = 1.
        center = (e[cells]+e[cells+1])*.5
        width = np.diff(center, axis=1)
        lo, hi = center[:, :-1]+width*.001, center[:, 1:]-width*.001
        gradient = np.einsum("rij,rj->ri", a, z)+.5*b
        for sweep in range(4):
            for i in (range(n-1) if sweep%2==0 else range(n-2, -1, -1)):
                value = np.clip(z[:, i]-gradient[:, i]/np.maximum(a[:, i, i], 1e-10), lo[:, i], hi[:, i])
                gradient += a[:, :, i]*(value-z[:, i])[:, None]
                z[:, i] = value
        obj = np.sum(z*(np.einsum("rij,rj->ri", a, z)+b), axis=1)
        return np.diff(z, axis=1, prepend=0), obj


def columns(n, work, continuation=False):
    subdivisions = 12
    count, steps = {9:(1800, 25), 16:(2400, 24)}.get(n, (850, 28))
    rng = np.random.default_rng((114617 if continuation else 9173)+n)
    edges, cells, weights = seed_rows(n, subdivisions, count, 20261209+n)
    if continuation:
        with np.load(work/f"initial-{n}.npz") as a:
            cells, weights = a["cells"], a["weights"]
        steps = 28
    dest = work / f"{'extended' if continuation else 'initial'}-{n}.npz"
    prog = GridProgram(n, subdivisions)
    for it in range(steps+1):
        q, risk, h, linear = prog.solve(cells, weights)
        keep = q>1e-12
        active, aw, ap = cells[keep], weights[keep], q[keep]
        print(n, it, "rows", len(ap), "n²U", round(risk*n*n, 7), flush=True)
        np.savez(dest, edges=edges, cells=active, weights=aw, probs=ap, bound=risk)
        if it == steps:
            return
        size = 2500
        choices = rng.choice(len(active), size, p=.5*(ap/ap.sum())+.5/len(ap))
        shift = ((rng.random((size, n))<rng.uniform(.07, .5, (size, 1))) *
                 rng.choice([-2, -1, 1, 2], (size, n), p=[.1, .4, .4, .1]))
        moved = np.clip(active[choices]+shift, 0, n*subdivisions-1)
        valid = (np.diff(moved, axis=1)>0).all(axis=1)
        _, fresh, fw = seed_rows(n, subdivisions, 650, (200121 if continuation else 100121)+it*61+n)
        pool = np.vstack([active, moved[valid], fresh])
        current = np.vstack([aw, aw[choices][valid], fw])
        priced, obj = prog.price_rows(pool, current, h, linear)
        order = np.argsort(obj, kind="stable")
        _, index = np.unique(pool[order], axis=0, return_index=True)
        distinct = order[np.sort(index)]
        rest = distinct[170:]
        picked = np.r_[np.arange(len(active)), distinct[:170],
                       rng.choice(rest, min(70, len(rest)), replace=False)]
        cells = np.concatenate([active, pool[picked], active])
        weights = np.concatenate([aw, priced[picked], .65*aw+.35*priced[:len(active)]])


def polish(source, dest, iterations, free_weights):
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    with np.load(source) as data:
        cells, weights, q = data["cells"], data["weights"], data["probs"]
        k, best = len(data["edges"])-1, float(data["bound"])*cells.shape[1]**2
        # Forward a valid candidate if this stage cannot improve on it.
        np.savez(dest, **{name: data[name] for name in data.files})
    rows, n = cells.shape
    indices = torch.tensor(np.sum(cells[:, :, None]<np.arange(k+1), axis=1))
    w0, p0 = torch.from_numpy(weights), torch.from_numpy(q/q.sum())
    old = w0.cumsum(1)[:, :-1]
    extent = .498*torch.minimum(w0[:, :-1], w0[:, 1:])
    ii, jj = np.triu_indices(k-1)
    mask = ii+jj<=k-2
    ii, jj = torch.tensor(ii[mask]+1), torch.tensor(jj[mask]+1)

    def evaluate(x):
        p = torch.softmax(p0.log()+x[:rows], dim=0)
        mod = x[rows:].reshape(rows, n-1)
        if free_weights:
            mid = torch.softmax(w0.log()+torch.cat([mod, torch.zeros(rows, 1)], 1), 1).cumsum(1)[:, :-1]
        else:
            mid = old+extent*torch.tanh(mod)
        levels = torch.cat([torch.zeros(rows, 1), mid, torch.ones(rows, 1)], 1)
        prefixes = torch.gather(levels, 1, indices)
        mean = p@prefixes
        edge = .5*(mean+(1-mean.flip([0])))
        d = prefixes-edge
        cov = (d.T*p)@d
        cov = .5*(cov+cov.flip((0, 1)))
        knots = cov[ii, jj]/(edge[ii]*edge[k-jj])
        moment = cov.diagonal()+edge.square()
        half = k//2
        lo, hi = edge[1:half], edge[2:half+1]
        slope = (moment[2:half+1]-moment[1:half])/(hi-lo)
        intercept = moment[1:half]-slope*lo
        a, b = (-intercept).clamp(min=1e-24).sqrt(), (1-slope-intercept).clamp(min=1e-24).sqrt()
        t = (a/(a+b)).detach().clamp(min=lo.detach(), max=hi.detach())
        u = (t-lo)/(hi-lo)
        diag = ((1-u)*cov.diagonal()[1:half]+u*cov.diagonal()[2:half+1]+u*(1-u)*(hi-lo).square())/(t*(1-t))
        tail = cov[1, 1]/edge[1]+edge[1]
        return p, levels, edge, n*n*torch.cat([knots, diag, tail.reshape(1)])

    x = np.zeros(rows*n)
    temperatures = (.003, .0008, .00022, .00007, .000022) if free_weights else (.010, .003, .0009, .00025, .00007)
    for temp in temperatures:
        start = time.monotonic()
        def objective(arg):
            z = torch.tensor(arg, requires_grad=True)
            ratios = evaluate(z)[-1]
            loss = temp*torch.logsumexp(ratios/temp, 0)
            loss.backward()
            return float(loss.detach()), z.grad.numpy()
        opt = minimize(objective, x, method="L-BFGS-B", jac=True,
                       options=dict(maxiter=iterations, ftol=2e-14, gtol=2e-9, maxcor=12, maxls=35))
        x = opt.x
        with torch.no_grad():
            p, levels, edge, ratios = evaluate(torch.tensor(x))
            val = ratios.max().item()
            print(n, temp, "n²U", round(val, 8), "seconds", round(time.monotonic()-start, 2), flush=True)
            if val < best:
                np.savez(dest, cells=cells, weights=levels.diff().numpy(), probs=p.numpy(),
                         edges=edge.numpy(), bound=val/(n*n))
                best = val


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, help="number of samples (at least 2)")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stage", choices=("initial", "extended", "polish", "all"), default="all")
    args = parser.parse_args()
    n, work = args.n, args.work
    if n < 2:
        parser.error("n must be at least 2")
    work.mkdir(parents=True, exist_ok=True)
    if args.stage in ("initial", "all"):
        columns(n, work)
    if args.stage in ("extended", "all"):
        columns(n, work, continuation=True)
    if args.stage in ("polish", "all"):
        polish(work/f"extended-{n}.npz", work/f"polished-{n}.npz", 1500, False)
        polish(work/f"polished-{n}.npz", work/f"final-{n}.npz", 1800, True)
