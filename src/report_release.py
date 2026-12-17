"""Experiment C. Reorder writes while preserving the values read in both rooms."""

import sys
from time import perf_counter

import numpy as np

import order_use
from replay_core import STAGE, pin, save_csv
from report_prefix import CUTS, one, sample

START, N, PARTS = 7300000, 2048, 8
ORDERS = (
    "middle",
    "reader",
    "before",
    "after_home",
    "early_before",
    "early_home",
    "reader_before",
    "reader_home",
)


def topology(ctx):
    cells = ctx.mid[:16]
    sources = {ctx.owner[s]: i for i, s in enumerate(cells)}
    dest = [ctx.m.edges[s][-1][0] for s in cells]
    assert set(sources) == set(dest) == set(range(32, 48))
    assert all(cells[sources[e]] in [t for t, _ in ctx.m.edges[e]] for e in dest)
    return sources, dest


def early(mid, sources, dest, initial, home):
    ready = [[] for _ in range(17)]
    readers = {e: i for i, e in enumerate(dest)}
    for e in initial:
        p, r = sources[e], readers[e]
        keep_fresh = p < r or (home and p == r)
        ready[1 + p if keep_fresh else 0].append(e)
    path = list(mid) + ready[0]
    for j, s in enumerate(mid[:16]):
        path.append(s)
        path.extend(ready[j + 1])
    return bytes(path) + mid[16:]


def sequence(room, ctx, fit):
    _, middle, _, before, _, delayed, *_ = order_use.schedules(room, ctx, fit)
    sources, dest = topology(ctx)
    seq = [middle, ctx.mid + bytes(dest) + ctx.mid, before, delayed]
    seq.extend(
        early(ctx.mid, sources, dest, first, home)
        for first in (fit[1][2:], dest)
        for home in (False, True)
    )
    for a, b in ((4, 2), (5, 3), (6, 2), (7, 3)):
        # Check cumulative coverage at each cutoff. Labels can move within a tied group.
        assert all(
            x <= y
            for x, y in zip(
                (i for i, s in enumerate(seq[a]) if s >= 32),
                (i for i, s in enumerate(seq[b]) if s >= 32),
                strict=True,
            )
        )
    return seq


def dependency_check(seq, ctx):
    """Trace the last write number of every successor read by every backup."""
    versions = [0] * 48
    log = {}
    for s in seq:
        log[s, versions[s]] = tuple((t, versions[t]) for t, _ in ctx.m.edges[s])
        versions[s] += 1
    return log


def checked(room, ctx, fit):
    paths = sequence(room, ctx, fit)
    reads = [dependency_check(path, ctx) for path in paths]
    assert reads[0] == reads[1]
    for a, b in ((4, 2), (5, 3), (6, 2), (7, 3)):
        assert reads[a] == reads[b]
    return paths


def verify_paths(ctx, fit, prices, paths):
    for price in prices.T:
        values = []
        for path in paths:
            q = list(fit[0])
            history = []
            for i, s in enumerate(path, 1):
                q[s] = ctx.m.reward[s] + sum(
                    w * max(q[t], ctx.m.safe[t]) for t, w in ctx.m.edges[s]
                )
                if s >= 32:
                    q[s] -= price[s - 32]
                if i >= 48:
                    history.append(tuple(q))
            values.append(history)
        assert values[0] == values[1]
        for a, b in ((4, 2), (5, 3), (6, 2), (7, 3)):
            assert values[a][16:] == values[b][16:]


def validate(v, u):
    assert v.shape[-2:] == (8, len(CUTS))
    assert np.array_equal(v[..., 0, 16:], v[..., 1, 16:])
    for a, b in ((4, 2), (5, 3), (6, 2), (7, 3)):
        assert np.array_equal(v[..., a, 32:], v[..., b, 32:])
        assert np.max(u[..., a, :] - u[..., b, :]) < 1e-11


def pilot():
    before = perf_counter()

    def audit(room, ctx, fit):
        from replay_fit import prices

        paths = checked(room, ctx, fit)
        verify_paths(ctx, fit, prices(fit)[:, [1, 0]], paths)
        return paths

    errs = []
    for i in range(START - 100, START - 96):
        v, u, _, error = one(i, True, audit)
        validate(v, u)
        errs.append(error)
    row = dict(layouts=len(errs), max_error=max(errs), seconds=perf_counter() - before)
    save_csv(STAGE / "release_pilot.csv", [row])
    print(row)


if __name__ == "__main__":
    pin()
    if sys.argv[1] == "pilot":
        pilot()
    else:
        assert sys.argv[1] == "sample"
        sample(START, N, PARTS, "release", checked)
