"""Exact four-slot lower bound. Run with Python 3, no dependencies."""
from fractions import Fraction as F
from math import comb, gcd
import json
from pathlib import Path


FILE = Path(__file__).with_name("small_budget_lower.json")


def read_tests(data):
    c = data["base_cuts"]
    k = len(c) + 1
    if data["slots"] != 4 or len(data["single"]) != k - 1 or len(data["linear"]) != k:
        raise ValueError("invalid prefix certificate")
    tests = [((i,), w) for i, w in enumerate(data["single"], 1)]
    tests.extend(((i, j), w) for i, j, w in data["pairs"])
    if not all(w > 0 and all(0 < i < k for i in ids) for ids, w in tests):
        raise ValueError("invalid test weights or indices")
    return tests


def probabilities(cuts, den):
    x = [0, *cuts, den]
    if den <= 0 or not all(l < r for l, r in zip(x, x[1:])):
        raise ValueError("policy must have positive cell masses")
    return [F(r-l, den) for l, r in zip(x, x[1:])]


def test_variance(cuts, den, ids):
    x = [F(cuts[i-1], den) for i in ids]
    return sum(min(a, b)-a*b for a in x for b in x)


def base_matrix(data, tests):
    cuts, q = data["base_cuts"], data["base_denominator"]
    p = probabilities(cuts, q)
    k = len(p)
    z = data["linear"]
    ell = F(data["baseline_bound"])
    v = sum(w*test_variance(cuts, q, ids) for ids, w in tests)
    constant = sum(u*t for u, t in zip(p, z)) - ell*v
    # Each row of features is a test, centered under the baseline policy
    # and multiplied by q. All centered Gram entries have denominator q².
    gram = [[0]*k for _ in range(k)]
    for ids, weight in tests:
        mu = sum(cuts[i-1] for i in ids)
        f = [q*sum(i < j for j in ids)-mu for i in range(k)]
        for i, fi in enumerate(f):
            row, a = gram[i], weight*fi
            for j in range(i, k):
                row[j] += a*f[j]
    scale = 2*q*q*constant.denominator
    integer = [[0]*k for _ in range(k)]
    div = 0
    for i in range(k):
        for j in range(i, k):
            a = gram[i][j]*(scale//(q*q)) + constant.numerator*(scale//constant.denominator)
            a -= (z[i]+z[j])*(scale//2)
            integer[i][j] = integer[j][i] = a
            div = gcd(div, a)
    return [[a//div for a in row] for row in integer]


def check_four_supports(a):
    """Every principal block of order four must be positive definite."""
    k = len(a)
    checked = 0
    for i in range(k-3):
        ri = a[i]
        if ri[i] <= 0:
            raise ValueError("nonpositive first pivot")
        for j in range(i+1, k-2):
            rj = a[j]
            det = ri[i]*rj[j]-ri[j]**2
            if det <= 0:
                raise ValueError("nonpositive second pivot")
            # Schur complement after the first two pivots, multiplied by det.
            u = [rj[j]*x-ri[j]*y for x, y in zip(ri, rj)]
            v = [ri[i]*y-ri[j]*x for x, y in zip(ri, rj)]
            diag = [det*a[t][t]-u[t]*ri[t]-v[t]*rj[t] for t in range(k)]
            if any(diag[t] <= 0 for t in range(j+1, k)):
                raise ValueError("nonpositive Schur diagonal")
            for h in range(j+1, k-1):
                row, dh, uh, vh = a[h], diag[h], u[h], v[h]
                for l in range(h+1, k):
                    off = det*row[l]-uh*ri[l]-vh*rj[l]
                    if dh*diag[l] <= off*off:
                        raise ValueError(f"failed support {(i,j,h,l)}")
                    checked += 1
    if checked != comb(k, 4):
        raise ValueError("incomplete support enumeration")
    return checked


def translated_bound(data, tests):
    q, r = data["base_denominator"], data["new_denominator"]
    x, y = data["base_cuts"], data["new_cuts"]
    p, p1 = probabilities(x, q), probabilities(y, r)
    if len(p) != len(p1):
        raise ValueError("partitions must contain the same number of cells")
    v0 = sum(w*test_variance(x, q, ids) for ids, w in tests)
    v1 = sum(w*test_variance(y, r, ids) for ids, w in tests)
    move = sum(z*(new-old) for z, old, new in zip(data["linear"], p, p1))
    shift = sum(w * sum(F(y[i-1], r)-F(x[i-1], q) for i in ids)**2
                for ids, w in tests)
    if v1 <= 0:
        raise ValueError("degenerate test family")
    return (F(data["baseline_bound"])*v0+move-shift)/v1


def verify(data):
    tests = read_tests(data)
    checked = check_four_supports(base_matrix(data, tests))
    scaled = 16*translated_bound(data, tests)
    target = F(data["target_scaled"])
    if not scaled > target > F(17,20):
        raise ValueError("strict lower bound failed")
    return checked, scaled


if __name__ == "__main__":
    doc = json.loads(FILE.read_text(encoding="utf-8"))
    count, bound = verify(doc)
    print(f"{count:,} supports passed. 16 C_4 > {doc['target_scaled']} > 0.85.")
