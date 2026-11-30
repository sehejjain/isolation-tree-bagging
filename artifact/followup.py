"""Reproduce the finite-bag projection and nonuniform two-support checks."""

import json
import math

import numpy as np
from scipy.integrate import simpson

from revision import estimate, linear_quantile
from verify import query_depth


SEED = 645017
CHUNK = 128


def depth_increments(nodes, query, locations):
    """Paired insertion increments, using a gap update for unchanged anchors."""
    rows, size = nodes.shape
    row = np.arange(rows)
    count = (nodes <= query).sum(axis=1)
    left = nodes[row, np.maximum(0, count - 1)]
    right = nodes[row, np.minimum(count, size - 1)]
    width = right - left
    weight = np.divide(right - query, width, out=np.ones(rows), where=width > 0)
    y = locations[None, :]
    changes_anchor = (
        ((y > left[:, None]) & (y < right[:, None]))
        | ((count[:, None] == 0) & (y < left[:, None]))
        | ((count[:, None] == size) & (y > right[:, None]))
    )

    ranks = np.array([np.searchsorted(points, locations) for points in nodes])
    present = (ranks < size) & (nodes[row[:, None], np.minimum(ranks, size - 1)] == y)
    fixed_rows, fixed_cols = np.nonzero(~changes_anchor & ~present)
    place = locations[fixed_cols]
    rank = ranks[fixed_rows, fixed_cols]
    predecessor = nodes[fixed_rows, np.maximum(0, rank - 1)]
    successor = nodes[fixed_rows, np.minimum(size - 1, rank)]
    predecessor[rank == 0] = -np.inf
    successor[rank == size] = np.inf

    def gap_update(anchor):
        to_right = place > anchor
        near_width = np.where(to_right, place - predecessor, successor - place)
        far_distance = np.where(to_right, successor - anchor, anchor - predecessor)
        return near_width * (1 / np.abs(place - anchor) - 1 / far_distance)

    result = np.zeros((rows, locations.size))
    fixed_weight = weight[fixed_rows]
    result[fixed_rows, fixed_cols] = (
        fixed_weight * gap_update(left[fixed_rows])
        + (1 - fixed_weight) * gap_update(right[fixed_rows])
    )

    changed_rows, changed_cols = np.nonzero(changes_anchor & ~present)
    if changed_rows.size:
        baseline = query_depth(nodes, query)[0]
        # Each row is already sorted except for the newly appended location.
        augmented = np.column_stack((nodes[changed_rows], locations[changed_cols]))
        augmented.sort(axis=1)
        result[changed_rows, changed_cols] = (
            query_depth(augmented, query)[0] - baseline[changed_rows]
        )
    return result


def projection_grid(length):
    if length == 0:
        return np.zeros(1)
    breaks = np.linspace(0, 8, 65)
    scale = 8.
    tails = []
    while scale < length:
        endpoint = min(2 * scale, length)
        tails.append(np.linspace(scale, endpoint, 9)[1:])
        scale = endpoint
    return np.concatenate([breaks, *tails])


def finite_projection(rng, m, query, blocks=48, group_size=1024):
    """Integrate independent estimates of the same paired mean increment."""
    probability = query * (.5 + .5 * query)
    left = projection_grid(m * probability)
    right = projection_grid(m * (1 - probability))
    grid = np.r_[-left[:0:-1], right]
    locations = linear_quantile(np.clip(probability + grid / m, 0., 1.))
    locations[grid == 0] = query

    def integrate(values, stride):
        return simpson(values[::stride], x=grid[::stride])

    estimates = []
    profile_sum = np.zeros(len(grid))
    for _ in range(blocks):
        profiles = []
        for _ in range(2):
            totals = np.zeros(len(grid))
            for _ in range(group_size // CHUNK):
                nodes = linear_quantile(np.sort(rng.random((CHUNK, m - 1)), axis=1))
                totals += depth_increments(nodes, query, locations).sum(axis=0)
            profiles.append(totals / group_size)
        first, second = profiles
        profile_sum += first + second
        product = first * second
        raw = integrate(product, 1)
        centered = raw - integrate(first, 1) * integrate(second, 1) / m
        estimates.append([raw, centered, raw - integrate(product, 2)])

    raw, centered, grid_change = [estimate(col) for col in np.asarray(estimates).T]
    assert centered[0] > 10 * centered[1]
    return dict(m=m, query=query, blocks=blocks, group_size=group_size,
                raw=raw, centered=centered, fine_minus_coarse=grid_change,
                local_grid=grid.tolist(), paired_mean=(profile_sum / (2 * blocks)).tolist())


def nonuniform_supports(rng):
    """The densities on [0,1] and [4,6] have opposite linear slopes."""
    m, samples = 4096, 32768
    queries = (0., .3, 1., 2., 4., 5., 6.)

    def left(x):
        density = .4 * (.5 + x)
        remote = 3 / (4 - x) + math.log((6 - x) / (4 - x))
        if 0 < x < 1:
            return 2 * math.log(m) + 2 * np.euler_gamma - .5 + math.log(density**2 * x * (1-x)) + remote
        return math.log(m * density) + np.euler_gamma + remote

    def right(x):
        density = .3 * (1.5 - (x - 4) / 2)
        remote = 3 / (x - 1) + math.log(x / (x - 1))
        if 4 < x < 6:
            return 2 * math.log(m) + 2 * np.euler_gamma - .5 + math.log(density**2 * (x-4) * (6-x)) + remote
        return math.log(m * density * 2) + np.euler_gamma + remote

    target = np.array([left(0.), left(.3), left(1.), (2*left(1.) + right(4.))/3,
                       right(4.), right(5.), right(6.)])
    rows = []
    for _ in range(samples // CHUNK):
        u = np.sort(rng.random((CHUNK, m)), axis=1)
        left_points = linear_quantile(np.minimum(u, .4) / .4)
        right_points = 6 - 2 * linear_quantile(np.minimum(1 - u, .6) / .6)
        nodes = np.where(u < .4, left_points, right_points)
        rows.append([query_depth(nodes, q)[0] for q in queries])
    residuals = [estimate(column - expectation)
                 for column, expectation in zip(np.concatenate(rows, axis=1), target)]
    assert all(abs(mean) < .025 + 5 * se for mean, se in residuals)
    return dict(m=m, samples=samples, queries=queries, asymptotes=target.tolist(), residuals=residuals)


def check_increments():
    nodes = np.array([[.1, .2, .4, .8], [.04, .11, .21, .22], [.45, .56, .62, .99]])
    locations = np.array([0., .02, .1, .17, .3, .53, .7, 1.])
    for query in (0., .3, 1.):
        baseline = query_depth(nodes, query)[0]
        expect = []
        for y in locations:
            direct = [query_depth(np.unique(np.r_[points, y])[None, :], query)[0][0]
                      for points in nodes]
            expect.append(direct - baseline)
        np.testing.assert_allclose(depth_increments(nodes, query, locations), np.array(expect).T,
                                   atol=3e-14, rtol=0.)


def main():
    check_increments()
    rng = np.random.default_rng(SEED)
    projection = [finite_projection(rng, m, q) for m in (256, 1024, 4096) for q in (.3, 0.)]
    print(json.dumps(dict(seed=SEED, projection=projection,
                          nonuniform_supports=nonuniform_supports(rng)), indent=2))


if __name__ == "__main__":
    main()
