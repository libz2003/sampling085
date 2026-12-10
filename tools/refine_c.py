"""Search for a C table with n² times its variance bound below a target.

The input can be a candidate from search_c.py or an integer strategies.json.
The output is a floating-point candidate. Use pack_c_tables.py for rounding
and an independent rational certificate. None of these optimization packages
are runtime dependencies of the sampler.
"""
import argparse
import gzip
import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

try:
    from highspy import Highs, HighsBasisStatus, HighsModelStatus
except ImportError:
    # SciPy 1.18 also ships the HiGHS interface. Its compiled class exposes
    # the same matrix, solution and basis calls used below.
    from scipy.optimize._highspy._core import _Highs as Highs, HighsBasisStatus, HighsModelStatus

from search_c import GridProgram, polish, seed_rows
from pack_c_tables import ROOT, rounded_strategy, verify


def read_law(path, n):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as a:
            cells, weights, probs = a["cells"], a["weights"], a["probs"]
            k = len(a["edges"])-1
    else:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                doc = json.load(stream)
        else:
            doc = json.loads(path.read_text())
        parts = doc["strategies"][str(n)]["components"]
        if len(parts) != 1:
            raise ValueError("this optimizer takes one reflected component")
        k, rows = parts[0]["cell_count"], parts[0]["rows"]
        cells = np.array([r[1] for r in rows], dtype=int)
        weights = np.array([r[2] for r in rows], dtype=float)/doc["weight_total"]
        probs = np.array([r[0] for r in rows], dtype=float)/doc["row_total"]
    if cells.shape != weights.shape or cells.shape[1] != n:
        raise ValueError("input budget mismatch")
    return cells, weights, probs, k


def combine_rows(cells, weights, probs, k, canonical=False):
    cells, weights = cells.copy(), weights.copy()
    if canonical:
        # Reversing slot order on both reflections preserves the weighted point set.
        flip = np.array([tuple(c) > tuple(k-1-c[::-1]) for c in cells])
        cells[flip] = k-1-cells[flip, ::-1]
        weights[flip] = weights[flip, ::-1]
    unique, ids = np.unique(cells, axis=0, return_inverse=True)
    p = np.bincount(ids, weights=probs)
    weighted = np.zeros_like(unique, dtype=float)
    np.add.at(weighted, ids, probs[:, None]*weights)
    return unique, weighted/p[:, None], p/p.sum()


def grid_edges(cells, weights, probs, k):
    mass = np.bincount(cells.ravel(), (probs[:, None]*weights).ravel(), minlength=k)
    edges = np.r_[0., (.5*(mass+mass[::-1])).cumsum()]
    edges[-1] = 1.
    if np.min(np.diff(edges)) <= 0:
        raise ValueError("empty cell")
    return edges


def split_center(cells, weights, probs, k, n):
    """Bisect the central 2n cells with pairwise nonpositively correlated half choices."""
    selected = np.minimum(np.arange(k), np.arange(k)[::-1]) >= k//2-n
    start = np.arange(k)+np.r_[0, np.cumsum(selected)[:-1]]
    rng = np.random.default_rng(3701)
    new_cells, new_weights, new_probs = [], [], []
    for c, w, p in zip(cells, weights, probs):
        slots = np.flatnonzero(selected[c])
        states = 1
        while 2*(states-1) < len(slots):
            states *= 2
        # Distinct nonzero binary linear forms of a uniform bit vector are
        # pairwise independent. The complement of a reused form has negative
        # covariance with it. Each split half therefore has marginal 1/2;
        # at a single threshold the parent variance is unchanged, and across
        # distinct split slots the added covariance is nonpositive.
        forms = rng.permutation(np.arange(1, states))
        signed = np.r_[forms, -forms][:len(slots)]
        rng.shuffle(signed)
        parity = np.array([bin(i).count("1") % 2 for i in range(states)])
        bits = parity[np.arange(states)[:, None] & abs(signed)[None, :]] ^ (signed < 0)[None, :]
        rows = np.tile(start[c], (states, 1))
        rows[:, slots] += bits
        new_cells.extend(rows)
        new_weights.extend([w]*states)
        new_probs.extend([p/states]*states)
    return np.array(new_cells), np.array(new_weights), np.array(new_probs), k+int(selected.sum())


class Master:
    """Restricted LP. Retain the simplex basis when adding rows and separating cuts."""

    def __init__(self, cells, weights, edges):
        self.k, self.n = len(edges)-1, cells.shape[1]
        if self.k < self.n or self.k % 2:
            raise ValueError("use an even grid with at least one cell per slot")
        self.e = edges
        self.program = GridProgram(self.n, self.k//self.n, cell_count=self.k)
        self.program.edges = edges
        self.initial_keys, self.keys = list(self.program.keys), []
        self.c = np.empty((0, self.n), int)
        self.w = np.empty((0, self.n))
        self.deviation = np.empty((0, self.k+1))
        h = self.h = Highs()
        for key, value in (("output_flag", False), ("threads", 1), ("solver", "simplex"),
                           ("presolve", "off"), ("primal_feasibility_tolerance", 2e-9),
                           ("dual_feasibility_tolerance", 2e-9)):
            h.setOptionValue(key, value)
        # Column zero is the epigraph variable in units of n². The first k/2
        # rows enforce the independent reflected bin marginals and normalization.
        empty_i, empty_f = np.empty(0, np.int32), np.empty(0)
        h.addCols(1, np.ones(1), np.zeros(1), np.full(1, np.inf), 0,
                  np.zeros(2, np.int32), empty_i, empty_f)
        count = self.k//2
        h.addRows(count, np.ones(count), np.ones(count), 0, np.zeros(count+1, np.int32), empty_i, empty_f)
        self.add_cuts(self.initial_keys)
        self.add_candidates(cells, weights)

    def coefficients(self, keys, d):
        matrix = np.zeros((len(keys), len(d)))
        upper = np.empty(len(keys))
        for row, key in enumerate(keys):
            terms, constant = self.program.terms(key)
            upper[row] = -self.n**2*constant
            for i, j, f in terms:
                matrix[row] += .5*self.n**2*f*(d[:, i]*d[:, j]+d[:, self.k-i]*d[:, self.k-j])
        return matrix, upper

    def add_cuts(self, keys):
        existing = set(self.keys)
        keys = [key for key in dict.fromkeys(keys) if key not in existing]
        if not keys:
            return False
        matrix, upper = self.coefficients(keys, self.deviation)
        a = csr_matrix(np.column_stack([-np.ones(len(keys)), matrix]))
        self.h.addRows(len(keys), np.full(len(keys), -np.inf), upper, a.nnz, a.indptr, a.indices, a.data)
        self.keys.extend(keys)
        return True

    def add_candidates(self, cells, weights):
        count, half = len(cells), self.k//2
        mass = np.zeros((count, self.k))
        mass[np.arange(count)[:, None], cells] = weights
        d = np.column_stack([np.zeros(count), mass.cumsum(1)])-self.e
        d[:, -1] = 0
        marginals = (mass+mass[:, ::-1])[:, :half].T/(2*np.diff(self.e)[:half, None])
        a = csc_matrix(np.vstack([marginals[:-1], np.ones(count), self.coefficients(self.keys, d)[0]]))
        self.h.addCols(count, np.zeros(count), np.zeros(count), np.full(count, np.inf),
                       a.nnz, a.indptr, a.indices, a.data)
        self.c = np.vstack([self.c, cells])
        self.w = np.vstack([self.w, weights])
        self.deviation = np.vstack([self.deviation, d])

    def separate(self, q, cap):
        d = self.deviation[q > 1e-13]
        cov = (d.T*q[q > 1e-13])@d
        cov = .5*(cov+cov[::-1, ::-1])
        k, n, e = self.k, self.n, self.e
        gap = np.triu(cov[1:k, 1:k]/(e[1:k, None]*(1-e[None, 1:k])))-cap
        ii, jj = np.nonzero(gap > 5e-7/n**2)
        hard = sorted(((gap[i, j], i+1, j+1) for i, j in zip(ii, jj) if i+j <= k-2), reverse=True)
        keys = [("pair", i, j) for _, i, j in hard[:36]]
        worst = cap+max(0, gap.max())
        for i, (lo, hi) in enumerate(zip(e[:k//2], e[1:])):
            slope = ((cov[i+1, i+1]+hi*hi)-(cov[i, i]+lo*lo))/(hi-lo)
            t = (slope-cap)/(2*(1-cap))
            if lo < t < hi:
                u = (t-lo)/(hi-lo)
                value = ((1-u)*cov[i, i]+u*cov[i+1, i+1]+u*(1-u)*(hi-lo)**2)/(t*(1-t))
                worst = max(worst, value)
                if value > cap+6e-7/n**2:
                    keys.append(("diag", i, round(u, 7)))
        return keys, worst

    def solve(self):
        h, half = self.h, self.k//2
        for _ in range(85):
            h.run()
            if h.getModelStatus() != HighsModelStatus.kOptimal:
                h.setBasis()
                h.run()
            if h.getModelStatus() != HighsModelStatus.kOptimal:
                raise RuntimeError(f"HiGHS status {h.getModelStatus()}")
            sol = h.getSolution()
            q = np.asarray(sol.col_value[1:])
            keys, worst = self.separate(q, sol.col_value[0]/self.n**2)
            if not self.add_cuts(keys):
                break
        else:
            raise RuntimeError("cut separation did not converge")
        # The dual objective of a new row with prefix heights S is S'H S + b'S
        # up to a constant common to all rows.
        dual = -np.asarray(sol.row_dual)
        mu = dual[half:]
        hessian = np.zeros((self.k+1, self.k+1))
        for key, price in zip(self.keys, mu):
            if price < 1e-12:
                continue
            for i, j, f in self.program.terms(key)[0]:
                value = .25*self.n**2*price*f
                for a, b in ((i, j), (j, i), (self.k-i, self.k-j), (self.k-j, self.k-i)):
                    hessian[a, b] += value
        prices = np.r_[dual[:half-1], 0]/(2*np.diff(self.e)[:half])
        prices = np.r_[prices, prices[::-1]]
        linear = np.r_[0., prices]-np.r_[prices, 0.]-2*(hessian@self.e)
        used = q > 1e-13
        result = self.c[used], self.w[used], q[used], worst, hessian, linear
        basis = h.getBasis()
        keep = (q > 1e-12) | np.array([s == HighsBasisStatus.kBasic for s in basis.col_status[1:]])
        remove = np.flatnonzero(~keep)
        if len(remove):
            h.deleteCols(len(remove), (remove+1).astype(np.int32))
            self.c, self.w, self.deviation = self.c[keep], self.w[keep], self.deviation[keep]
        base = set(self.initial_keys)
        drop = [v < 1e-11 and key not in base and s == HighsBasisStatus.kBasic
                for key, v, s in zip(self.keys, mu, basis.row_status[half:])]
        if sum(drop) > 24:
            ids = np.flatnonzero(drop)
            h.deleteRows(len(ids), (ids+half).astype(np.int32))
            self.keys = [key for key, remove in zip(self.keys, drop) if not remove]
        return result


def move_jumps(cells, weights, hessian, linear):
    # In jump coordinates each matrix entry is a rectangular suffix sum.
    kernel = hessian[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1][1:, 1:]
    price = linear[::-1].cumsum()[::-1][1:]
    c = cells.copy()
    rows, n = c.shape
    for order in (range(n), range(n-1, -1, -1)):
        for j in order:
            old = c[:, j]
            trial = np.clip(old[:, None]+np.array([-3, -2, -1, 0, 1, 2, 3]), 0, len(price)-1)
            allowed = np.ones(trial.shape, bool)
            if j:
                allowed &= trial > c[:, j-1, None]
            if j+1 < n:
                allowed &= trial < c[:, j+1, None]
            dot = np.einsum("rki,ri->rk", kernel[trial[:, :, None], c[:, None, :]], weights)
            cost = 2*dot+weights[:, j, None]*(kernel[trial, trial]-2*kernel[trial, old[:, None]])+price[trial]
            c[:, j] = trial[np.arange(rows), np.where(allowed, cost, np.inf).argmin(1)]
    return c


def row_costs(cells, weights, hessian, linear):
    mass = np.zeros((len(cells), len(linear)-1))
    mass[np.arange(len(cells))[:, None], cells] = weights
    s = np.column_stack([np.zeros(len(cells)), mass.cumsum(1)])
    return np.einsum("ij,ij->i", s@hessian, s)+s@linear


def propose(master, c, w, q, hessian, linear, rng, iteration):
    n, k, e = master.n, master.k, master.e
    count = 2400
    ids = rng.choice(len(c), count, p=.58*q/q.sum()+.42/len(q))
    parents, parent_weights = c[ids], w[ids]
    flip = rng.random(count) < .5
    parents[flip] = k-1-parents[flip, ::-1]
    parent_weights[flip] = parent_weights[flip, ::-1]
    shift = rng.choice([-2, -1, 1, 2], (count, n), p=[.12, .38, .38, .12])
    shift *= rng.random((count, n)) < rng.uniform(.04, .7, (count, 1))
    size = count//3
    start, end = rng.integers(0, n, (size, 1)), rng.integers(1, n+1, (size, 1))
    indices = np.arange(n)[None, :]
    shift[:size] = ((indices >= np.minimum(start, end)) & (indices < np.maximum(start, end))) * +                   rng.choice([-2, -1, 1, 2], (size, 1))
    moves = np.clip(parents+shift, 0, k-1)
    dx = .5*(e[moves]+e[moves+1])-.5*(e[parents]+e[parents+1])
    levels = parent_weights.cumsum(1)[:, :-1]+.5*(dx[:, 1:]+dx[:, :-1])
    updated = np.diff(np.column_stack([np.zeros(count), levels, np.ones(count)]), axis=1)
    valid = (np.diff(moves, axis=1) > 0).all(1) & (updated.min(1) > 0)
    _, fresh, fw = seed_rows(n, k//n, 750, 219311+37*iteration+n)
    if k % n:
        fresh = (2*fresh+1)*k//(2*(k//n)*n)
    pool, weights = np.vstack([c, moves[valid], fresh]), np.vstack([w, updated[valid], fw])
    priced, scores = master.program.price_rows(pool, weights, hessian, linear)
    moved = move_jumps(pool, priced, hessian, linear)
    adjusted, moved_scores = master.program.price_rows(moved, priced, hessian, linear)

    def pick(locations, values, scores, limit):
        order = np.argsort(scores, kind="stable")
        _, idx = np.unique(locations[order], axis=0, return_index=True)
        selected = order[np.sort(idx)[:limit]]
        return locations[selected], values[selected]

    damped = .35*priced+.65*weights
    batches = [pick(pool, priced, scores, 65), pick(moved, adjusted, moved_scores, 85),
               pick(pool, damped, row_costs(pool, damped, hessian, linear), 60),
               pick(pool, weights, row_costs(pool, weights, hessian, linear), 30),
               (c, .65*w+.35*priced[:len(c)]), (c, priced[:len(c)])]
    return np.vstack([a for a, _ in batches]), np.vstack([b for _, b in batches])


def run(n, source, dest, target, rounds, split, polishing):
    c, w, q, k = read_law(source, n)
    c, w, q = combine_rows(c, w, q, k)
    if split:
        c, w, q, k = split_center(c, w, q, k, n)
        c, w, q = combine_rows(c, w, q, k)
    edges = grid_edges(c, w, q, k)
    master = Master(c, w, edges)
    rng = np.random.default_rng(82317+n)
    for it in range(rounds+1):
        c, w, q, bound, hessian, linear = master.solve()
        print(f"n={n} iteration={it} rows={len(c)} n²U≈{n*n*bound:.8f}", flush=True)
        np.savez(dest, cells=c, weights=w, probs=q, edges=edges, bound=bound)
        if n*n*bound < target or it == rounds:
            break
        master.add_candidates(*propose(master, c, w, q, hessian, linear, rng, it))
    if polishing:
        part = dest.with_name(dest.stem+"-polish.npz")
        polish(dest, part, 1200, False)
        polish(part, dest, 1400, True)
    # Averaging weights for the same locations reduces the diagonal moments,
    # but may increase off-diagonal covariances. Compare both integer laws.
    doc = json.loads((ROOT/"reference/strategies.json").read_text())
    _, chosen = rounded_strategy(doc, dest)
    c, w, q, k = read_law(dest, n)
    merged = combine_rows(c, w, q, k, canonical=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        candidate = Path(tmp)/"merged.npz"
        np.savez(candidate, cells=merged[0], weights=merged[1], probs=merged[2],
                 edges=grid_edges(*merged, k))
        _, alternative = rounded_strategy(doc, candidate)
        if Decimal(alternative["variance_bound"]) <= Decimal(chosen["variance_bound"]):
            chosen = alternative
            c, w, q = merged
    doc["strategies"][str(n)] = chosen
    verify(doc, n)
    cap = Decimal(chosen["variance_bound"])
    np.savez(dest, cells=c, weights=w, probs=q, edges=grid_edges(c, w, q, k), bound=float(cap))
    print(f"n={n} certified n²U={n*n*cap} rows={len(c)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, help="number of samples (at least 2)")
    parser.add_argument("--seed", type=Path, required=True, help="input .npz, .json or .json.gz")
    parser.add_argument("--out", type=Path, required=True, help="output .npz candidate")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--target", type=float, default=.8499)
    parser.add_argument("--split-center", action="store_true", help="bisect the central 2n cells first")
    parser.add_argument("--polish", action="store_true", help="also optimize continuous weights with CPU PyTorch")
    args = parser.parse_args()
    if args.n < 2:
        parser.error("n must be at least 2")
    if args.rounds < 0 or not 0 < args.target < 1 or args.out.suffix != ".npz":
        parser.error("require nonnegative rounds, 0 < target < 1 and an .npz output")
    run(args.n, args.seed, args.out, args.target, args.rounds, args.split_center, args.polish)
