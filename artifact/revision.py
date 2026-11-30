"""Reproduce the convergence exhibit and the local variance checks."""

import json
import math

import numpy as np
from scipy.integrate import quad
from scipy.special import exp1, roots_laguerre
from scipy.stats import binom

from verify import query_depth


SEED = 418705
REPLICATES = 32768
BATCH = 256
POISSON_GAPS = 24


def poisson_correction(t):
    """Expected correction from shifting all Poisson side denominators by t."""
    small = np.minimum(t, 50)
    large = np.maximum(t, 50.)
    # Asymptotic expansion for exp(t) E_1(t) above 50.
    scaled = np.zeros_like(large)
    for k in reversed(range(12)):
        scaled = scaled / large + (-1)**k * math.factorial(k)
    j = np.where(t < 50, np.exp(small) * exp1(small), scaled / large)
    return np.euler_gamma + np.log(t) + j


def constants(order):
    """Quadrature for the squared interior and boundary influence profiles."""
    nodes, weights = roots_laguerre(order)
    pair_a, pair_j = nodes[:, None], nodes[None, :]
    pair_weights = weights[:, None] * weights[None, :]

    def remainder(d):
        # 1/d - exp(d) E_1(d), evaluated without large-d cancellation.
        d = np.asarray(d)
        small = np.minimum(d, 30)
        direct = 1 / small - np.exp(small) * exp1(small)
        stable = np.sum(weights * (nodes / (d[..., None] + nodes)), axis=-1) / d
        return np.where(d < 30, direct, stable)

    def interior(t):
        inside = 0.0
        # The omitted event has probability at most exp(-40); the expectation
        # conditional on it grows at most logarithmically with t.
        if t < 40:
            g1 = pair_a + t
            total = g1 + pair_j
            value = t / g1 * pair_j / total + pair_a / g1 * (
                1 + poisson_correction(total)
                - poisson_correction(g1) - poisson_correction(pair_j)
            )
            inside = math.exp(-t) * np.sum(pair_weights * value)

        def outside(b):
            s = t - b
            if s == 0:
                return math.exp(-b) * np.dot(weights, nodes / (nodes + b))
            left_weight = b / (nodes + b)
            value = left_weight * remainder(t + nodes) + (1 - left_weight) * remainder(s)
            return math.exp(-b) * (-math.expm1(-s)) * np.dot(weights, value)

        return float(inside + quad(outside, 0, min(t, 40), epsabs=5e-9)[0])

    def boundary(t):
        def integrand(a):
            s = t - a
            value = 1 if s == 0 else (-math.expm1(-s)) * remainder(s)
            return math.exp(-a) * value

        return quad(integrand, 0, min(t, 40), epsabs=5e-9)[0]

    profile_points = (0., .25, .5, 1., 2., 4., 8.)
    return (
        2 * quad(lambda t: interior(t)**2, 0, np.inf, epsabs=5e-8)[0],
        quad(lambda t: boundary(t)**2, 0, np.inf, epsabs=5e-8)[0],
        {name: [float(profile(t)) for t in profile_points]
         for name, profile in (("interior", interior), ("boundary", boundary))},
    )


def estimate(values):
    return [float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(len(values)))]


def linear_quantile(u):
    return np.sqrt(.25 + 2 * u) - .5


def poisson_tail_control(spacings, nearest, gap):
    """Conditional mean of the full Poisson correction given its first gaps."""
    partials = spacings.cumsum(axis=1)
    g = gap[:, None]
    head = (spacings / partials * (g / (g + partials))).sum(axis=1)
    last = partials[:, -1]
    tail = poisson_correction(last + gap) - poisson_correction(last)
    return nearest / gap * (head + tail)


def interior_batch(rng, m, p, x):
    k = rng.binomial(m, p, size=BATCH)
    counts = (k, m - k)
    rows = np.arange(BATCH)
    exponentials = [
        rng.exponential(size=(BATCH, max(int(n.max()), POISSON_GAPS) + 1))
        for n in counts
    ]
    totals = [e.cumsum(axis=1) for e in exponentials]
    scales = [mass / g[rows, n] for mass, g, n in zip((p, 1-p), totals, counts)]
    nearest = [e[:, 0] for e in exponentials]
    gap = sum(d * scale for d, scale in zip(nearest, scales))
    finite = np.zeros(BATCH)
    control = np.zeros(BATCH)
    for side in (0, 1):
        e, n, scale = exponentials[side], counts[side], scales[side]
        outward = e[:, 1:].cumsum(axis=1)
        valid = np.arange(1, e.shape[1])[None, :] < n[:, None]
        shifts = gap[:, None] / (gap[:, None] + outward * scale[:, None])
        finite += (
            nearest[side] * scale / gap
            * np.sum(np.where(valid, e[:, 1:] / outward * shifts, 0.), axis=1)
        )
        control += poisson_tail_control(e[:, 1:POISSON_GAPS+1], nearest[side], sum(nearest))

    j = np.arange(m)[None, :]
    left_idx = np.clip(k[:, None] - 1 - j, 0, totals[0].shape[1] - 1)
    right_idx = np.clip(j - k[:, None], 0, totals[1].shape[1] - 1)
    uniform = np.where(j < k[:, None],
                       p - totals[0][rows[:, None], left_idx] * scales[0][:, None],
                       p + totals[1][rows[:, None], right_idx] * scales[1][:, None])
    uniform_shift = np.where((k > 0) & (k < m), control - finite, 0.)
    position = math.log((.5 + x)**2 * x * (1 - x) / (p * (1 - p)))
    physical = query_depth(linear_quantile(uniform), x)[0] - query_depth(uniform, p)[0]
    return np.stack([uniform_shift, uniform_shift + physical - position])


def convergence(rng):
    results = []
    p = .3
    x = float(linear_quantile(p))
    for m in (32, 64, 128, 256, 1024, 4096):
        harmonics = np.r_[0., np.cumsum(1. / np.arange(1, m))]
        counts = np.arange(1, m)
        both = binom.pmf(counts, m, p)
        baseline = np.dot(both, harmonics[counts-1] + harmonics[m-counts-1] - .5)
        baseline += (p**m + (1-p)**m) * harmonics[-1]
        interior_residual = baseline - (2 * math.log(m) + 2 * np.euler_gamma - .5
                                        + math.log(p * (1-p)))
        endpoint_residual = harmonics[-1] - math.log(m) - np.euler_gamma
        interior_rows = []
        endpoint_rows = []
        for _ in range(REPLICATES // BATCH):
            interior_rows.append(interior_batch(rng, m, p, x))
            uniform = np.sort(rng.random((BATCH, m)), axis=1)
            endpoint_rows.append(query_depth(linear_quantile(uniform), 0.)[0]
                                 - query_depth(uniform, 0.)[0] - math.log(.5))
        uniform, linear = np.concatenate(interior_rows, axis=1) + interior_residual
        edge = np.concatenate(endpoint_rows) + endpoint_residual
        results.append(dict(m=m, uniform_interior=estimate(uniform), linear_interior=estimate(linear),
                            uniform_boundary=[float(endpoint_residual), 0.],
                            linear_boundary=estimate(edge)))
    return {"uniform_x": p, "linear_x": x, "rows": results}


def shared_variances(rng):
    m = 256
    results = []
    for n in (m, 4*m, 16*m):
        pairs = []
        for _ in range(REPLICATES // BATCH):
            overlap = rng.hypergeometric(m, n-m, m, size=BATCH)
            first, fresh = rng.random((2, BATCH, m))
            second = np.where(np.arange(m) < overlap[:, None], first, fresh)
            scores = []
            for bag in (first, second):
                data = np.sort(linear_quantile(bag), axis=1)
                left = query_depth(data, .3)[0]
                right = query_depth(data, .7)[0]
                edge = query_depth(data, 0.)[0]
                scores.append(np.stack([left, edge, left - right]))
            pairs.append(np.stack(scores))
        a, b = np.concatenate(pairs, axis=2)
        products = (a - a.mean(axis=1, keepdims=True)) * (b - b.mean(axis=1, keepdims=True))
        scaled = products * n / m * REPLICATES / (REPLICATES - 1)
        results.append(dict(N=n, interior=estimate(scaled[0]), boundary=estimate(scaled[1]),
                            contrast=estimate(scaled[2])))
    return {"m": m, "rows": results}


def poisson_checks(rng, profiles):
    """Direct depth differences on the first 128 arrivals on each side."""
    indices = (0, 2, 4, 5)
    shifts = (0., .5, 2., 4.)
    rows = {name: [] for name in ("interior", "boundary")}
    for _ in range(REPLICATES // BATCH):
        left, right = rng.exponential(size=(2, BATCH, 128)).cumsum(axis=-1)
        for name, nodes in (("interior", np.column_stack((-left[:, ::-1], right))),
                            ("boundary", right)):
            baseline = query_depth(nodes, 0.)[0]
            differences = []
            for t in shifts:
                augmented = np.sort(np.column_stack((nodes, np.full(BATCH, t))), axis=1)
                differences.append(query_depth(augmented, 0.)[0] - baseline)
            rows[name].append(differences)
    results = {}
    for name, batches in rows.items():
        values = [estimate(sample) for sample in np.concatenate(batches, axis=1)]
        for index, (mean, se) in zip(indices, values):
            assert abs(mean - profiles[name][index]) < .006 + 5 * se
        results[name] = values
    return {"added_locations": shifts, "rows": results}


def two_support_check(rng):
    """Asymmetric separated supports [0,1] and [4,6] with masses .4 and .6."""
    m = 2048

    def left_edge(q):
        return math.log(m * .4) + np.euler_gamma + 3 / (4-q) + math.log((6-q) / (4-q))

    def right_edge(q):
        return math.log(m * .3 * 2) + np.euler_gamma + 3 / (q-1) + math.log(q / (q-1))

    left_interior = (
        2 * math.log(m) + 2 * np.euler_gamma - .5 + math.log(.4**2 * .3 * .7)
        + 3 / 3.7 + math.log(5.7 / 3.7)
    )
    right_interior = (
        2 * math.log(m) + 2 * np.euler_gamma - .5 + math.log(.3**2)
        + 3 / 4 + math.log(5 / 4)
    )
    designs = (
        (0., left_edge(0.)), (.3, left_interior), (1., left_edge(1.)),
        (2., (2 * left_edge(1.) + right_edge(4.)) / 3), (4., right_edge(4.)),
        (5., right_interior), (6., right_edge(6.)),
    )
    values = []
    for _ in range(REPLICATES // BATCH):
        u = np.sort(rng.random((BATCH, m)), axis=1)
        nodes = np.where(u < .4, u / .4, 4 + (u - .4) / .3)
        values.append([query_depth(nodes, q)[0] - target for q, target in designs])
    rows = []
    for (q, target), sample in zip(designs, np.concatenate(values, axis=1)):
        mean, se = estimate(sample)
        assert abs(mean) < .03 + 5 * se
        rows.append(dict(x=q, asymptote=target, residual=[mean, se]))
    return {"m": m, "rows": rows}


def main():
    profile = constants(96)
    finer_profile = constants(192)
    assert np.allclose(profile[:2], finer_profile[:2], atol=5e-4, rtol=0.)
    assert abs(finer_profile[2]["interior"][0] - .5) < 2e-3
    assert finer_profile[2]["boundary"][0] == 0.
    rng = np.random.default_rng(SEED)
    means = convergence(rng)
    variances = shared_variances(rng)
    for key in ("uniform_interior", "linear_interior", "uniform_boundary", "linear_boundary"):
        mean, se = means["rows"][-1][key]
        assert abs(mean) < .01 + 5 * se
    assert all(row["contrast"][0] > 3 * row["contrast"][1] for row in variances["rows"])
    print(json.dumps(dict(
        seed=SEED, replicates=REPLICATES, constants_96=profile,
        constants_192=finer_profile, means=means, variances=variances,
        poisson_checks=poisson_checks(rng, finer_profile[2]),
        separated_supports=two_support_check(rng),
    ), indent=2))


if __name__ == "__main__":
    main()
