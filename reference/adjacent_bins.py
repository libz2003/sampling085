"""Rational C certificates with a slot randomized between two adjacent bins."""
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from math import lcm
from operator import index
from pathlib import Path
import gzip
import json
import random


ROOT = Path(__file__).with_name("gap_tables")


@lru_cache(maxsize=4)
def load(n):
    with gzip.open(ROOT / f"{n}.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


def row_events(positions, weights, units, k):
    mass, noise = {}, {}
    for z, w in zip(positions, weights):
        if not (isinstance(z, int) and 0 <= z <= (k-1)*units and isinstance(w, int) and w > 0):
            raise ValueError("invalid slot")
        j, r = divmod(z, units)
        mass[j] = mass.get(j, 0) + w*(units-r)
        if r:
            mass[j+1] = mass.get(j+1, 0) + w*r
            noise[j+1] = noise.get(j+1, 0) + w*w*r*(units-r)
    return mass, noise


def moments(doc, n):
    k, p, w, u = (doc[a] for a in ("bins", "probability_total", "weight_total", "offset_total"))
    if n != doc["slots"] or min(n, k, p, w, u) < 1:
        raise ValueError("invalid dimensions")
    reflect = doc["reflect"]
    if type(reflect) is not bool:
        raise ValueError("invalid reflection flag")
    q = 0
    first = [0]*k
    noisy = [0]*(k+1)
    second = [[0]*k for _ in range(k)]
    for mass, z, weights in doc["rows"]:
        if not (isinstance(mass, int) and mass > 0 and len(z) == len(weights) == n and sum(weights) == w):
            raise ValueError("invalid row")
        q += mass
        v, extra = row_events(z, weights, u, k)
        for i, a in v.items():
            pa = mass*a
            first[i] += pa
            line = second[i]
            for j, b in v.items():
                line[j] += pa*b
        for i, a in extra.items():
            noisy[i] += mass*a
    if q != p:
        raise ValueError("invalid row probabilities")
    # Upon reflection the bin-pair matrix reverses both coordinates.
    if reflect:
        first = [a+b for a, b in zip(first, first[::-1])]
        noisy = [a+b for a, b in zip(noisy, noisy[::-1])]
        for i in range((k+1)//2):
            j=k-1-i
            v=[a+b for a,b in zip(second[i],reversed(second[j]))]
            second[i]=v
            if i!=j:
                second[j]=v[::-1]
        q *= 2
    e = [0, *accumulate(first)]
    M = q*w*u
    if e[-1] != M:
        raise ValueError("mean mass is not one")
    return e, second, noisy, M, q


def verify(doc, n, cap=Fraction(17,20), length=Fraction(1), total_slots=None):
    """For a left block of length a, prove a N² K(u,v) <= cap u(1-av)."""
    e, second, noise, m, q = moments(doc, n)
    N = n if total_slots is None else total_slots
    if N < n:
        raise ValueError("budget is below local slot count")
    return verify_moments(e, second, noise, m, q, N, cap, length, doc.get("features"), doc.get("feature_total",1))


def verify_moments(e, second, noise, m, q, N, cap, length, features=None, feature_total=1):
    a, b = length.numerator, length.denominator
    h, j = cap.numerator, cap.denominator
    if not (0 < a <= b and 0 < h < j and N > 0):
        raise ValueError("invalid target")
    # cov numerator is q*raw-e[i]*e[t], with denominator m².
    k = len(second)
    if features is not None:
        if (length!=1 or type(feature_total) is not int or feature_total<=0
                or len(features)!=k+1 or len(features[0])<1):
            raise ValueError("invalid covariance correction")
        dim=len(features[0])
        if (any(len(row)!=dim or any(type(t) is not int for t in row) for row in features)
                or any(features[0]) or any(features[-1])):
            raise ValueError("invalid covariance correction vectors")
        if any(e[i]==e[i+1] and features[i]!=features[i+1] for i in range(k)):
            raise ValueError("a zero-length bin has inconsistent correction vectors")
    col = [0]*k
    last_e = last_gap = 0
    for i in range(1, k+1):
        summ = 0
        for t, v in enumerate(second[i-1],1):
            summ += v
            col[t-1] += summ
        x=e[i]
        for t in range(i,k+1):
            y=e[t]
            raw=col[t-1]+(noise[i] if t==i else 0)
            gap=h*x*(b*m-a*y)-j*a*N*N*(q*raw-x*y)
            if features is not None:
                gap=gap*feature_total**2-j*m*m*sum(v*z for v,z in zip(features[i],features[t]))
            if gap<0:
                raise ValueError(f"budget {N}, failed prefix pair {i},{t}")
            if i==t:
                diagonal=gap
        # For a common uniform jitter in each bin the diagonal second moment
        # is affine. Independent slot jitters give a second moment no larger.
        quad=a*(j*N*N-h)*(x-last_e)**2
        if features is not None:
            quad=quad*feature_total**2-j*m*m*sum((v-z)**2 for v,z in zip(features[i],features[i-1]))
        peak=quad+last_gap-diagonal
        if 0 < peak < 2*quad and peak*peak > 4*quad*last_gap:
            raise ValueError(f"budget {N}, failed diagonal bin {i}")
        last_e,last_gap=x,diagonal
    return k+1


def integral_edges(doc):
    """Integer quantile edges of a full normalized table, without its covariance matrix."""
    k, u, w = (doc[key] for key in ("bins", "offset_total", "weight_total"))
    first = [0] * k
    for prior, positions, weights in doc["rows"]:
        m, _ = row_events(positions, weights, u, k)
        for j, value in m.items():
            first[j] += prior * value
    if doc["reflect"]:
        first = [a+b for a, b in zip(first, reversed(first))]
    edges = [0, *accumulate(first)]
    if edges[-1] != (1+int(doc["reflect"]))*doc["probability_total"]*w*u:
        raise ValueError("total bin mass must equal one")
    return edges


def slot_likelihood(z, offset_total, bin_probability):
    j, r = divmod(z, offset_total)
    if not r:
        return bin_probability(j)
    return ((offset_total-r)*bin_probability(j) + r*bin_probability(j+1))/offset_total


class Sampler:
    """Exact probabilities and tuple-only weights for two-bin tables."""

    def __init__(self, doc, masses, order=None):
        self.doc = doc
        prob = [Fraction(str(v)) for v in masses]
        if not prob or min(prob) < 0 or sum(prob) <= 0:
            raise ValueError("supply nonnegative masses with positive sum")
        ids = sorted(range(len(prob)), key=lambda i: (-prob[i], i)) if order is None else list(map(index, order))
        if sorted(ids) != list(range(len(prob))):
            raise ValueError("order must list each action ID exactly once")
        self.ids = [i for i in ids if prob[i]]
        unit = sum(prob)
        cuts = list(accumulate(prob[i]/unit for i in self.ids))
        edges = integral_edges(doc)
        total = lcm(edges[-1], *(x.denominator for x in cuts))
        self.edges = [x*(total//edges[-1]) for x in edges]
        self.ends = [int(x*total) for x in cuts]
        self.intervals = {i: (lo, hi) for i, lo, hi in zip(self.ids, [0, *self.ends[:-1]], self.ends)}
        self.priors = list(accumulate(r[0] for r in doc["rows"]))

    def tuple_rule(self, labels):
        """Exact probability and posterior weights of an ordered tuple."""
        doc, edges = self.doc, self.edges
        if len(labels) != doc["slots"] or any(a not in self.intervals for a in labels):
            raise ValueError("invalid action tuple")
        u, max_z = doc["offset_total"], (doc["bins"]-1)*doc["offset_total"]
        @lru_cache(None)
        def overlap(a, j):
            l, r = self.intervals[a]
            length = edges[j+1]-edges[j]
            return Fraction(max(0, min(r, edges[j+1])-max(l, edges[j])), length) if length else Fraction(0)
        @lru_cache(None)
        def like(a, z):
            return slot_likelihood(z, u, lambda j: overlap(a, j))
        total = 0
        weights = [0]*len(labels)
        for prior, pos, w in doc["rows"]:
            for mirrored in range(1+int(doc["reflect"])):
                joint = prior
                for a, z in zip(labels, pos):
                    v = like(a, max_z-z if mirrored else z)
                    if not v:
                        joint = 0
                        break
                    if v != 1:
                        joint *= v
                if joint:
                    total += joint
                    for i, value in enumerate(w):
                        weights[i] += joint*value
        if not total:
            return Fraction(0), None
        return (Fraction(total, (1+int(doc["reflect"]))*doc["probability_total"]),
                [Fraction(y, total*doc["weight_total"]) for y in weights])

    def draw(self, rng=None):
        rng = random if rng is None else rng
        doc = self.doc
        prior, pos, weights = doc["rows"][bisect_right(self.priors, rng.randrange(self.priors[-1]))]
        u = doc["offset_total"]
        mirror = doc["reflect"] and rng.randrange(2)
        ids = []
        for z in pos:
            j, r = divmod(z, u)
            if r and rng.randrange(u) < r:
                j += 1
            if mirror:
                j = doc["bins"]-1-j
            x = rng.randrange(self.edges[j], self.edges[j+1])
            ids.append(self.ids[bisect_right(self.ends, x)])
        if len(set(ids)) == 1:
            return ids, [Fraction(1,len(ids))]*len(ids)
        return ids, self.tuple_rule(ids)[1]


def draw(n, masses, *, order=None, rng=None):
    a, w = Sampler(load(index(n)), masses, order).draw(rng)
    return a, list(map(float, w))
