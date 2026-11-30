"""Independent exact and Monte Carlo replay. Run with Python and NumPy."""
import json
import math
import os
import signal
from bisect import bisect_left
from fractions import Fraction
from functools import cache
from itertools import combinations

signal.alarm(120)
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

SEED = 89271087
rng = np.random.Generator(np.random.Philox(SEED))


@cache
def oracle(nodes, x):
    if len(nodes) == 1:
        return Fraction(0)
    value = Fraction(1)
    for j, (u, v) in enumerate(zip(nodes, nodes[1:]), 1):
        cut = min(v, max(u, x))
        value += ((cut-u)*oracle(nodes[j:], x) + (v-cut)*oracle(nodes[:j], x)) / (nodes[-1]-nodes[0])
    return value


def exact_score(nodes, x):
    j = bisect_left(nodes, x)
    left, right = nodes[max(0, j-1)], nodes[min(len(nodes)-1, j)]

    def vertex(t):
        return sum((v-u)/max(v-t, t-u) for u, v in zip(nodes, nodes[1:]))

    if left == right:
        return vertex(left)
    return ((right-x)*vertex(left)+(x-left)*vertex(right))/(right-left)


def exact_checks():
    cases = 0
    grid = tuple(map(Fraction, [0, 1, 3, 4, 7, 10, 12]))
    for size in range(2, 7):
        for nodes in combinations(grid, size):
            for xi in range(-2, 27):
                x = Fraction(xi, 2)
                assert exact_score(nodes, x) == oracle(nodes, x)
                cases += 1
    # For an exchangeable uniform gap vector, the j-th interval share
    # has mean 1/j. The finite gamma correction also telescopes exactly.
    partials = {}
    for k in (1, 2):
        n = 250
        s = sum(Fraction(k, j*(j+k)) for j in range(1, n+1))
        tail = sum(Fraction(1, n+j) for j in range(1, k+1))
        total = s+tail
        assert total == sum(Fraction(1, j) for j in range(1, k+1))
        partials[k] = str(total)
    return {"rational_cases": cases, "gamma_corrections": partials}


def score(nodes, x):
    u, v = nodes[:, :-1], nodes[:, 1:]
    differences = v-u
    j = (nodes < x).sum(axis=1)
    rows = np.arange(len(j))
    left = nodes[rows, (j-1).clip(0, nodes.shape[1]-1)]
    right = nodes[rows, j.clip(0, nodes.shape[1]-1)]
    def vertex(vec):
        t = vec[:, None]
        return (differences / np.maximum(v-t, t-u)).sum(axis=1)
    hl, hr = vertex(left), vertex(right)
    w = np.divide(x-left, right-left, out=np.zeros_like(left), where=right>left).clip(0, 1)
    return hl+w*(hr-hl), abs(hl-hr)


def inserted(nodes, x):
    # Insert the query by splitting the unique gap that crosses it.
    u, v = nodes[:, :-1], nodes[:, 1:]
    d = v-u
    far = np.maximum(v-x, x-u)
    terms = np.where((u<x)&(x<v), 2., d/far)
    return terms.sum(axis=1)+(x<nodes[:,0])+(x>nodes[:,-1])


def estimate(vals):
    return [float(np.mean(vals)), float(np.std(vals, ddof=1)/math.sqrt(len(vals)))]


def quantile_checks():
    table = []
    for m in (128, 512, 2048):
        rows = {}
        for start in range(0, 8192, 128):
            gaps = rng.exponential(size=(128, m+1)).cumsum(axis=1)
            uu = gaps[:, :-1]/gaps[:, -1:]
            for density, nodes in (("uniform", uu), ("linear", np.sqrt(1+3*uu)-1)):
                for x in (0., .25, .625, 1.):
                    held, diff = score(nodes, x)
                    pair = inserted(nodes, x)-held
                    rows.setdefault((density,x), []).append(np.column_stack([held,pair,diff]))
        for (density,x), vals in rows.items():
            held, pair, diff = np.concatenate(vals).T
            fx = 1. if density == "uniform" else 2*(1+x)/3
            predicted = (2*math.log(m)+2*np.euler_gamma-.5+math.log(x*(1-x)*fx**2)
                         if 0 < x < 1 else math.log(m*fx)+np.euler_gamma)
            a, b, c = map(estimate, [held, pair, diff])
            if m == 2048:
                assert abs(a[0]-predicted)<.12+5*a[1]
                if 0 < x < 1:
                    assert abs(b[0]-.5)<.12+5*b[1]
                if x == .25 and density == "uniform":
                    assert c[0]>.10
            table.append(dict(m=m, density=density, x=x, predicted=predicted,
                              held=a, inserted_minus_held=b, abs_bracket=c))
    return table


def replacement():
    rows = {s:[] for s in (0., .02)}
    for start in range(0, 8192, 128):
        samples = rng.random((128, 512))
        baseline = score(np.sort(samples), .5)[0]
        for s, chunks in rows.items():
            samples[:, -1] = .5 + s/512
            chunks.append(score(np.sort(samples), .5)[0]-baseline)
    result = {s:estimate(np.concatenate(chunks)) for s,chunks in rows.items()}
    assert abs(result[0][0]-.5)<.12+5*result[0][1]
    assert result[.02][0]>.30
    return result


def covariance():
    output = []
    shared = {}
    m = 128
    for n in (128,256,1024):
        rows = []
        for start in range(0, 16384, 128):
            # Shared membership count has exactly the hypergeometric law.
            k = rng.hypergeometric(m, n-m, m, size=128) if n>m else np.full(128,m)
            first, fresh = rng.random((2,128,m))
            second = np.where(np.arange(m)<k[:,None], first, fresh)
            rows.append(np.stack([score(np.sort(a), .5)[0] for a in (first,second,fresh)]))
        a,b,c = np.concatenate(rows, axis=1)
        for mode, other in (("shared", b), ("independent", c)):
            products=(a-a.mean())*(other-other.mean())*len(a)/(len(a)-1)
            est=estimate(products)
            if mode=="shared":
                shared[n] = est
            else:
                assert abs(est[0])<.01+5*est[1]
            output.append(dict(N=n, mode=mode, covariance=est))
    v,s = shared[256]
    w,t = shared[1024]
    assert v>max(.04,5*s) and v-w>max(.03,3*math.hypot(s,t))
    return output


if __name__ == "__main__":
    assert score(np.array([[0., 2.]]),1.)[0][0]==1.
    assert inserted(np.array([[0.,2.]]),1.)[0]==2.
    print(json.dumps(dict(seed=SEED, exact=exact_checks(), constants=quantile_checks(),
                          replacement=replacement(), covariance=covariance()), indent=2))
