"""Experiment I. Dynamic residual and expected-value replay under hidden starts."""

import sys

import numpy as np

from report_bench import BLOCKS, EPS, events, main
from report_records import independent, mask

NAME = "i"
START, TEST, PILOT = 8300000, 8400000, 8299900
WIDTH, PARTS = 64, 8
ARMS = ("gap", "forecast", "ps", "evb_u", "evb_f", "pass_ps", "pass_u", "pass_f")
RULES = ("full", "exclude", "chronological", "kernel")
PAIRS = {
    "original": (0, 1),
    "evb": (3, 4),
    "sweep": (2, 4),
    "forecast_ps": (2, 1),
    "blind": (0, 2),
    "pass": (6, 7),
    "pass_sweep": (5, 7),
    "all": (0, 1, 2, 3, 4),
    "restricted": (0, 1, 5, 6, 7),
}
# Path 0 is residual sweeping, 1 uniform EVB, 2–17 cue-conditioned EVB.
ROWS = np.arange(18)
WEIGHTS = np.zeros((18, 48))
WEIGHTS[:, 32:] = 1 / 16
WEIGHTS[2:, 32:] = 0.25 / 16 + 0.75 * np.eye(16)
BITS = 1 << np.arange(48, dtype=np.int64)


def check_rank(ctx, q, allowed, choices, needs, target, step):
    """Scalar priority calculations and forward discounted occupancy for selected paths."""
    t, reward = ctx.ev.oracle.trans, np.array(ctx.m.reward)
    safe = np.array(ctx.m.safe)
    for j in (0, 1, 3, 14):
        new = reward + t @ np.maximum(q[j], safe)
        assert np.max(abs(new - target[j])) < 1e-11
        residual = abs(new - q[j])
        priority = np.zeros(48)
        if j:
            if step in (0, 32, 37, 44, 64):
                mass = WEIGHTS[j].copy()
                need = mass.copy()
                for _ in range(500):
                    mass = (mass * (q[j] >= safe)) @ t
                    need += mass
                    if np.max(mass) < 1e-16:
                        break
                assert np.max(abs(need - needs[j])) < 1e-11
            else:
                need = needs[j]
            for s in range(48):
                old_action = int(q[j, s] >= safe[s])
                post_action = int(new[s] >= safe[s])
                priority[s] = need[s] * (post_action - old_action) * (new[s] - safe[s])
        candidates = np.flatnonzero(allowed[j])
        best = max(candidates, key=lambda s: (priority[s], residual[s], -int(s)))
        got = choices[j]
        assert got in candidates
        assert abs(priority[best] - priority[got]) < 1e-11
        if priority[best] == priority[got] == 0:
            assert abs(residual[best] - residual[got]) < 1e-11


def paths(ctx, restricted, cache, check):
    """All beliefs are alternative trajectories, never extra inputs to a trajectory."""
    t, reward = ctx.ev.oracle.trans, np.array(ctx.m.reward)
    safe = np.asarray(ctx.m.safe)
    first, end = (32, 48) if restricted else (0, 72)
    initial = np.asarray(ctx.q).copy()
    if restricted:
        for s in ctx.mid:
            initial[s] = reward[s] + t[s] @ np.maximum(initial, safe)
    q = np.tile(initial, (18, 1))
    target = np.tile(reward + t @ np.maximum(initial, safe), (18, 1))
    allowed = np.ones(q.shape, dtype=bool)
    if restricted:
        allowed[:, :32] = False
    states = np.full((18, 73), -1, dtype=np.int64)
    bits = (q < safe) @ BITS
    states[:, first] = bits
    need = np.zeros_like(q)
    dirty = np.ones(18, dtype=bool)
    dirty[0] = False
    for step in range(first, end):
        for j in np.flatnonzero(dirty):
            code = int(bits[j])
            if code not in cache:
                # Solve once for every belief with the same pre-update policy.
                a = ctx.ev.oracle.system(code)[0]
                occ = np.linalg.solve(a.T, WEIGHTS.T).T
                assert occ.min() > -1e-12
                cache[code] = np.maximum(occ, 0.0)
            need[j] = cache[code][j]
        switch = (q < safe) != (target < safe)
        gain = np.where(switch, abs(target - safe), 0.0)
        priority = need * gain
        top = np.where(allowed, priority, -1.0).max(axis=1)[:, None]
        # Need is zero on path 0, so it always chooses the largest residual.
        tied = allowed & (priority == top)
        choices = np.argmax(np.where(tied, abs(target - q), -1.0), axis=1)
        if check:
            check_rank(ctx, q, allowed, choices, need, target, step)
        old = q[ROWS, choices]
        new = target[ROWS, choices]
        floor = safe[choices]
        dirty = (old < floor) != (new < floor)
        bits ^= BITS[choices] * dirty
        dirty[0] = False
        q[ROWS, choices] = new
        # Updating one value changes precisely the Bellman targets of its predecessors.
        diff = np.maximum(new, floor) - np.maximum(old, floor)
        target += diff[:, None] * t.T[choices]
        states[:, step + 1] = bits
        if restricted:
            allowed[ROWS, choices] = False
        if check:
            assert np.array_equal(bits, (q < safe) @ BITS)
    if restricted:
        assert not allowed.any()
        assert np.all(states[:, 48] == mask(ctx, 0, 48))
    return states


class Schedules:
    def __init__(self, c, check):
        self.c = c
        cache = {}
        self.free = paths(c, False, cache, check)
        self.mid = paths(c, True, cache, check)
        self.cache = {}
        if check:
            for j in (24, 33, 41, 48, 67):
                for y in (0, 36, 47):
                    codes = self.policies(j, y)
                    independent(c, y, j, codes[1])
                    for code in set(codes[2:]):
                        a, b, _ = c.ev.oracle.system(code)
                        w = np.zeros(48)
                        for _ in range(400):
                            w = b + (np.eye(48) - a) @ w
                            if np.max(abs(a @ w - b)) < 1e-14:
                                break
                        assert np.max(abs(w[32:] - c.ev.values(code))) < 1e-11

    def policies(self, n, key):
        j = key - 30 if key else 1
        original = mask(self.c, 0, n)
        restricted = self.mid[[0, 1, j], n] if 32 < n < 48 else [original] * 3
        return (
            original,
            mask(self.c, key, n),
            int(self.free[0, n]),
            int(self.free[1, n]),
            int(self.free[j, n]),
            *(int(code) for code in restricted),
        )

    def values(self, n, key):
        if (n, key) not in self.cache:
            ids = self.policies(n, key)
            assert min(ids) >= 0
            self.cache[n, key] = np.stack([self.c.ev.values(m) for m in ids])
        return self.cache[n, key]


def prepare(graphs, i, f, validate, check):
    return [Schedules(c, check) for c in graphs]


def validate(ctx, design, check):
    out = np.zeros((2, len(RULES), len(ARMS)))
    for n, pool, target, kernel in events(design, check):
        key = pool[-1] if pool else 0
        log = np.array(pool, dtype=int) - 32
        for g, schedule in enumerate(ctx):
            v = schedule.values(n, key)
            unif = v.mean(axis=1)
            out[g, 0] += v[:, log].mean(axis=1) if pool else unif
            out[g, 1] += v[:, log[:-1]].mean(axis=1) if len(pool) > 1 else unif
            out[g, 2] += v[:, target - 32]
            out[g, 3] += v[:, np.array(kernel) - 32].mean(axis=1)
            if check and not key:
                assert np.array_equal(v[[1, 4, 7]], v[[0, 3, 6]])
    return out


def deploy(ctx, design, check):
    out = np.zeros((2, len(ARMS)))
    for n, pool, target, _ in events(design, check):
        for g, schedule in enumerate(ctx):
            out[g] += schedule.values(n, pool[-1] if pool else 0)[:, target - 32]
    return out


def choose(values):
    assert values.shape == (BLOCKS * WIDTH, 3, 2, len(RULES), len(ARMS))
    x = values.reshape(BLOCKS, WIDTH, *values.shape[1:]).mean(axis=1)
    picks, ties = [], []
    for indices in PAIRS.values():
        a = x[..., list(indices)]
        best = a.max(axis=-1, keepdims=True) - a <= EPS
        picks.append(np.asarray(indices, dtype=np.int8)[best.argmax(axis=-1)])
        ties.append(best.sum(axis=-1) > 1)
    return dict(scores=x, picked=np.stack(picks, axis=-1), ties=np.stack(ties, axis=-1))


if __name__ == "__main__":
    main(sys.modules[__name__])
