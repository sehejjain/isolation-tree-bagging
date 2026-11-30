"""Check complete one-dimensional isolation depth and reference-pool variance."""

from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
import math
import signal

import numpy as np
from scipy.integrate import quad


@lru_cache(maxsize=None)
def cut_recursion(points, query):
    if len(points) <= 1:
        return Fraction(0)
    contribution = Fraction(0)
    for k in range(1, len(points)):
        gap = points[k] - points[k - 1]
        before_query = max(0, min(gap, query - points[k - 1]))
        contribution += (gap - before_query) * cut_recursion(points[:k], query)
        contribution += before_query * cut_recursion(points[k:], query)
    return 1 + contribution / (points[-1] - points[0])


def exact_leaf(points, index):
    anchor = points[index]
    return sum((b - a) / (anchor - a) for a, b in zip(points[:index], points[1:index + 1])) + sum(
        (b - a) / (b - anchor) for a, b in zip(points[index:], points[index + 1:])
    )


def exact_query(points, query):
    k = bisect_right(points, query)
    if k == 0:
        return exact_leaf(points, 0)
    if k == len(points):
        return exact_leaf(points, len(points) - 1)
    left_weight = (points[k] - query) / (points[k] - points[k - 1])
    return left_weight * exact_leaf(points, k - 1) + (1 - left_weight) * exact_leaf(points, k)


def rational_checks():
    grid = tuple(map(Fraction, (0, 1, 3, 4, 7, 10, 12)))
    count = 0
    for size in range(2, 7):
        for points in combinations(grid, size):
            for numerator in range(-2, 27):
                query = Fraction(numerator, 2)
                assert exact_query(points, query) == cut_recursion(points, query)
                count += 1
    endpoint = {}
    for size in (2, 3, 5, 16, 128):
        beta_moments = [Fraction(1)]
        for rank in range(2, size):
            beta_moments.append((rank - 1) * (Fraction(1, rank - 1) - Fraction(1, rank)))
        total = sum(beta_moments)
        assert total == sum(Fraction(1, j) for j in range(1, size))
        endpoint[str(size)] = str(total)

    gamma_gap = quad(lambda u: -2 * (1 - u) * math.log(u), 0, 1, epsabs=1e-12)[0]
    assert abs(gamma_gap - 1.5) < 1e-11
    return {"rational_cases": count, "uniform_endpoint_harmonics": endpoint,
            "limiting_gap_correction": gamma_gap}


def leaf_depth(points, anchor):
    anchor = np.asarray(anchor).reshape(-1, 1)
    gaps = np.diff(points, axis=1)
    lhs, rhs = points[:, :-1], points[:, 1:]
    left = np.divide(gaps, anchor - lhs, out=np.zeros_like(gaps), where=rhs <= anchor)
    right = np.divide(gaps, rhs - anchor, out=np.zeros_like(gaps), where=lhs >= anchor)
    return (left + right).sum(axis=1)


def query_depth(points, query):
    count = np.sum(points <= query, axis=1)
    row = np.arange(len(points))
    lower = points[row, np.maximum(count - 1, 0)]
    upper = points[row, np.minimum(count, points.shape[1] - 1)]
    width = upper - lower
    weight = np.divide(upper - query, width, out=np.ones_like(width), where=width > 0)
    left, right = leaf_depth(points, lower), leaf_depth(points, upper)
    return weight * left + (1 - weight) * right, right - left


def summary(values):
    return {"mean": float(values.mean()), "se": float(values.std(ddof=1) / math.sqrt(len(values)))}


def predicted_depth(name, size, x):
    density = 1 if name == "uniform" else 2 * (1 + x) / 3
    if x in (0, 1):
        return math.log(size) + np.euler_gamma + math.log(density)
    return (2 * math.log(size) + 2 * np.euler_gamma - 0.5
            + math.log(density**2 * x * (1 - x)))


def population_checks(rng):
    rows = []
    queries = (0.0, 0.25, 0.625, 1.0)
    for name in ("uniform", "linear_density"):
        for size in (128, 512, 2048):
            output = {x: [] for x in queries}
            shifts = {x: [] for x in queries[1:3]}
            bracket = []
            for _ in range(32):
                points = np.sort(rng.random((256, size)), axis=1)
                if name == "linear_density":
                    points = np.sqrt(1 + 3 * points) - 1
                for x in queries:
                    depth, difference = query_depth(points, x)
                    output[x].append(depth)
                    if x in shifts:
                        augmented = np.sort(np.column_stack((points, np.full(len(points), x))), axis=1)
                        shifts[x].append(leaf_depth(augmented, x) - depth)
                    if x == 0.25:
                        bracket.append(np.abs(difference))

            for x in queries:
                result = summary(np.concatenate(output[x]))
                target = predicted_depth(name, size, x)
                if size == 2048:
                    assert abs(result["mean"] - target) <= 0.12 + 5 * result["se"]
                item = {
                    "density": name, "m": size, "x": x, "heldout": result, "corrected_mean": target,
                    "published_mean": target + (1 if x in (0, 1) else 2.5),
                }
                if x in shifts:
                    paired = summary(np.concatenate(shifts[x]))
                    if size == 2048:
                        assert abs(paired["mean"] - 0.5) <= 0.12 + 5 * paired["se"]
                    item["inserted_minus_heldout"] = paired
                if x == 0.25:
                    item["absolute_bracket_difference"] = summary(np.concatenate(bracket))
                    if size == 2048 and name == "uniform":
                        assert item["absolute_bracket_difference"]["mean"] > 0.10
                rows.append(item)
    return rows


def local_influence(rng):
    size, query = 512, 0.5
    shifts = (0, 0.02)
    boost = {s: [] for s in shifts}
    for _ in range(32):
        points = rng.random((256, size))
        standard = query_depth(np.sort(points, axis=1), query)[0]
        for s in shifts:
            points[:, -1] = query + s / size
            forced = query_depth(np.sort(points, axis=1), query)[0]
            boost[s].append(forced - standard)
    result = {str(s): summary(np.concatenate(boost[s])) for s in shifts}
    assert abs(result["0"]["mean"] - 0.5) <= 0.12 + 5 * result["0"]["se"]
    assert result["0.02"]["mean"] > 0.30
    return result


def subsample(rng, pool, size):
    ranks = rng.random(pool.shape)
    indices = np.argpartition(ranks, size - 1, axis=1)[:, :size]
    return np.sort(np.take_along_axis(pool, indices, axis=1), axis=1)


def covariance_case(rng, pool_size):
    size = 128
    outputs = []
    for _ in range(64):
        pool = rng.random((256, size if pool_size is None else pool_size))
        if pool_size is None:
            first = np.sort(pool, axis=1)
            second = np.sort(rng.random(pool.shape), axis=1)
        elif pool_size == size:
            first = second = np.sort(pool, axis=1)
        else:
            first, second = (subsample(rng, pool, size) for _ in range(2))
        outputs.append(np.column_stack((query_depth(first, 0.5)[0], query_depth(second, 0.5)[0])))
    paired = np.concatenate(outputs)
    centered = paired - paired.mean(axis=0)
    result = summary(centered[:, 0] * centered[:, 1])
    return {"m": size, "N": pool_size, "pairs": len(paired),
            "covariance": result["mean"] * len(paired) / (len(paired) - 1), "se": result["se"]}


def bagging_checks(rng):
    rows = [covariance_case(rng, size) for size in (128, 256, 1024, None)]
    _, half, eighth, independent = rows
    assert half["covariance"] > max(0.04, 5 * half["se"])
    assert half["covariance"] - eighth["covariance"] > max(
        0.03, 3 * math.hypot(half["se"], eighth["se"])
    )
    assert abs(independent["covariance"]) <= 0.01 + 5 * independent["se"]
    return rows


if __name__ == "__main__":
    signal.alarm(120)
    generator = np.random.default_rng(20_261_129)
    print(json.dumps({
        "seed": 20_261_129, "exact": rational_checks(),
        "population": population_checks(generator), "influence": local_influence(generator),
        "bagging": bagging_checks(generator),
    }, indent=2, sort_keys=True))
