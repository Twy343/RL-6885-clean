"""Experiment H. Compare six selectors for the same two replay schedules."""

import sys

import numpy as np

from replay_core import rng_for
from replay_graph import rollout
from replay_model import GAMMA, policy
from report_bench import BLOCKS, EPS, events, main
from report_records import independent, mask

NAME = "h"
START, TEST, PILOT = 8100000, 8200000, 8099900
WIDTH, PARTS = 256, 16
SIZES = (16, 64, 256)
ARMS = ("gap", "forecast")
RULES = (
    "full",
    "exclude",
    "chronological",
    "ssr4",
    "ibes",
    "kernel",
    "full4",
    "exclude4",
    "chronological4",
    "ssr1",
    "full_value",
    "exclude_value",
    "chronological_value",
    "ssr4_value",
    "exact_be",
)
K = 4


class Bellman:
    """Tabular implementation of Liu et al. Algorithm 1 with independent transition banks."""

    def __init__(self, c, i, f):
        self.c = c
        self.r = np.array(c.m.reward)
        self.t = c.ev.oracle.trans
        self.safe = np.array(c.m.safe)
        self.group = np.array([c.block[s] if s < 32 else 2 for s in range(48)])
        assert np.array_equal(np.bincount(self.group), [16] * 3)
        draw = np.random.default_rng([688661, i, f]).random((48, 16))
        # Last category is terminal, with continuation value zero.
        self.dest = np.empty((48, 16), dtype=int)
        for s, row in enumerate(c.cdf):
            labels, bins = row
            self.dest[s] = np.asarray([*labels, 48])[np.searchsorted(bins, draw[s], side="right")]
        self.cache = {}
        v = np.array(c.q)
        for s in c.mid:
            v[s] = self.r[s] + self.t[s] @ np.maximum(v, self.safe)
        self.before = v
        self.fresh = self.r + self.t @ np.maximum(v, self.safe)
        self.order = list(c.gap[2:])

    def scores(self, y, budget, check):
        # During entrance writes all targets read only the first interior pass.
        assert 33 <= budget < 48
        order = self.order if not y else [y] + [s for s in self.order if s != y]
        touched = order[: budget - 32]
        key = tuple(sorted(touched))
        if key not in self.cache:
            q = self.before.copy()
            q[touched] = self.fresh[touched]
            value = np.maximum(q, self.safe)
            delta = (self.r - q)[:, None] + GAMMA * np.append(value, 0.0)[self.dest]
            train = delta[:, :8].mean(axis=1)
            group = (np.bincount(self.group, weights=train) / 16)[self.group]
            err = np.square(delta[:, 8:] - group[:, None]).sum()
            fit = group if err <= np.square(delta[:, 8:] - train[:, None]).sum() else train
            ibes = np.mean((2 * train - fit) * fit)
            exact = np.square(self.r + self.t @ value - q).mean()
            if check:
                v = list(self.c.q)
                for s in list(self.c.mid) + touched:
                    v[s] = self.r[s] + sum(
                        w * max(v[t], self.safe[t]) for t, w in self.c.m.edges[s]
                    )
                assert np.max(abs(q - v)) < 1e-12
                assert int(policy(v, self.safe)) == mask(self.c, y, budget)
                # Regress on individual observations via explicit least squares.
                x = delta[:, :8].reshape(-1)
                estimates = []
                for matrix in (np.eye(3)[self.group], np.eye(48)):
                    design = matrix.repeat(8, axis=0)
                    est = design @ np.linalg.lstsq(design, x, rcond=None)[0]
                    estimates.append(
                        (
                            np.square(est - delta[:, 8:].reshape(-1)).mean(),
                            (x * x - (x - est) ** 2).mean(),
                        )
                    )
                assert abs(ibes - min(estimates, key=lambda z: z[0])[1]) < 1e-12
            self.cache[key] = np.array([ibes, exact])
        return self.cache[key]


def prepare(graphs, i, f, validate, check):
    return [(c, Bellman(c, i, f) if validate else None) for c in graphs]


def split(pool, rng, check):
    n = len(pool)
    draw = rng.sample(range(n), n)
    k = (n + 1) // 2
    training, valid = draw[:k], draw[k:]
    if check:
        assert set(training).isdisjoint(valid) and sorted(draw) == list(range(n))
        assert [x for j, x in enumerate(pool) if j in training][-1] == pool[max(training)]
    return pool[max(training)], tuple(pool[j] for j in valid)


def labels(pool, target, draws, splits, check):
    m = len(pool)
    key = pool[-1]
    for _ in range(K):
        u = draws.random()
        fallback = draws.randrange(32, 48)
        full, exclude = pool[int(m * u)], pool[int((m - 1) * u)] if m > 1 else fallback
        sub, held = split(pool, splits, check) if m > 1 else (key, ())
        yield (full, exclude, target), sub, held, held[0] if held else fallback


def validate(ctx, design, check):
    draws, splits, coins = [rng_for("h-" + k, *design) for k in ("labels", "split", "roll")]
    out = np.zeros((2, len(RULES)))
    for budget, pool, target, kernel in events(design, check):
        if not pool or not 33 <= budget < 48:
            if check:
                for c, _ in ctx:
                    assert mask(c, pool[-1] if pool else 0, budget) == mask(c, 0, budget)
            continue
        key = pool[-1]
        starts = list(labels(pool, target, draws, splits, check))
        shared = [[] for _ in range(K)]
        for g, (c, be) in enumerate(ctx):
            base = mask(c, 0, budget)
            forecast = mask(c, key, budget)
            if check:
                independent(c, key, budget, forecast)
            if key not in c.gap[2 : budget - 30]:
                out[g, [4, 14]] += be.scores(0, budget, check) - be.scores(key, budget, check)
            v = c.ev.values(base)
            d = c.ev.values(forecast) - v
            idx = np.array(pool) - 32
            out[g, 5] += d[np.array(kernel) - 32].mean()
            out[g, 10:13] += [
                d[idx].mean(),
                d[idx[:-1]].mean() if len(pool) > 1 else d.mean(),
                d[target - 32],
            ]
            for j, (actual, sub, held, point) in enumerate(starts):
                cache = {}

                def score(s, b):
                    if base == b:
                        return 0.0
                    if (s, b) not in cache:
                        x, y = rollout(c, s, [base, b], shared[j], coins)
                        cache[s, b] = y - x
                    return cache[s, b]

                x = np.array([score(s, forecast) for s in actual])
                b = mask(c, sub, budget)
                z = score(point, b)
                if j == 0:
                    out[g, :3] += x
                    out[g, 9] += z
                out[g, 6:9] += x / K
                out[g, 3] += z / K
                ds = c.ev.values(b) - v
                out[g, 13] += (ds[np.array(held) - 32].mean() if held else ds.mean()) / K
    return out


def deploy(ctx, design, check):
    out = np.zeros((2, 2))
    for budget, pool, target, _ in events(design, check):
        for g, (c, _) in enumerate(ctx):
            a, b = (mask(c, y, budget) for y in (0, pool[-1] if pool else 0))
            out[g] += [c.ev.values(m)[target - 32] for m in (a, b)]
            if check:
                independent(c, 0, budget, a)
    return out


def choose(values):
    assert values.shape == (BLOCKS * WIDTH, 3, 2, len(RULES))
    data = [values.reshape(BLOCKS, WIDTH // n, n, *values.shape[1:]).mean(axis=2) for n in SIZES]
    scores = np.concatenate(data, axis=1)
    assert np.max(abs(scores[:, :16].mean(axis=1) - scores[:, -1])) < 1e-12
    return dict(scores=scores, picked=scores > EPS, ties=abs(scores) <= EPS)


if __name__ == "__main__":
    main(sys.modules[__name__])
