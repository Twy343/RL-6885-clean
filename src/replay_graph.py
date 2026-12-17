"""Recurrent graphs, policy paths, fitted values and request rollouts."""

from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from itertools import accumulate
from random import Random
from types import SimpleNamespace

import numpy as np

from replay_core import Evaluation, rng_for
from replay_model import (
    BETA,
    GAMMA,
    PREFIX,
    Oracle,
    complete,
    n_samples,
    policy,
    rank,
    rooms,
    traversal,
)


def modify(i, original, p):
    # Two incoming edges per label, one from each room. Preserve row length at p=0.
    rng = rng_for("link", i)
    labels = [iter(rng.sample(PREFIX, 16)) for _ in (0, 1)]
    rows = []
    for s, row in enumerate(original.old.edges):
        if s < 32:
            dest = next(labels[original.block[s]])
            row = tuple((t, (1 - p) * w) for t, w in row) + ((dest, BETA * p),)
        rows.append(row)
        assert abs(sum(w for t, w in row) - (BETA if s < 32 else GAMMA)) < 1e-12
    assert Counter(row[-1][0] for row in rows[:32]) == Counter({j: 2 for j in PREFIX})
    return replace(
        original,
        old=replace(original.old, edges=tuple(rows)),
        new=replace(original.new, edges=tuple(rows)),
    )


def refit(i, f, m, p):
    # Use exactly the original termination and neighbor tape. Add independent diversion draws.
    rng = Random(i * 97919 + f * 4001 + 38969)
    coins = rng_for("diversion", i, f)
    n = n_samples(i, f)
    events = []
    for s, row in enumerate(m.edges):
        draws = []
        for j in range(n):
            tick = rng.randrange(4)
            dest = row[rng.randrange(len(row) - (s < 32))][0]
            if s < 32 and coins.random() < p:
                dest = row[-1][0]
            draws.append(-1 if s < 32 and tick == 0 else dest)
        events.append(draws)
    edges = tuple(
        tuple((t, GAMMA * k / n) for t, k in sorted(Counter(series).items()) if t >= 0)
        for series in events
    )
    empirical = replace(m, edges=edges)
    q = tuple(Oracle(empirical).opt_q)
    v = [max(a, b) for a, b in zip(q, m.safe)] + [0]
    check = [r + GAMMA * sum(v[t] for t in draws) / n for r, draws in zip(m.reward, events)]
    assert max(abs(a - b) for a, b in zip(q, check)) < 1e-9
    return q


def reference_path(ctx, order, end):
    """An independent update sequence using no cached state values."""
    q = list(ctx.q)
    m = ctx.m
    route = list(ctx.mid) + list(order[2:])
    assert sorted(route) == list(range(48))
    mask = policy(q, m.safe)
    result = [mask]
    for j in range(end):
        s = route[j % 48]
        q[s] = m.reward[s]
        for t, w in m.edges[s]:
            assert s != t
            q[s] += w * max(q[t], m.safe[t])
        mask = mask | (1 << s) if q[s] < m.safe[s] else mask & ~(1 << s)
        result.append(mask)
    assert mask == policy(q, m.safe)
    return result


OLD_PROB = 0.30


def setup(i, f):
    original = rooms(i)
    groups, base = traversal(original, i, f)
    owner = {}
    entrances = {label: [] for label in PREFIX}
    rng = rng_for("ownership", i)
    for block in (0, 1):
        cells = [j for j in range(32) if original.block[j] == block]
        for s, label in zip(cells, rng.sample(PREFIX, 16)):
            owner[s] = label
            entrances[label].append((s, GAMMA / 2))
    edges = original.old.edges[:32] + tuple(tuple(entrances[label]) for label in PREFIX)
    original = replace(
        original, old=replace(original.old, edges=edges), new=replace(original.new, edges=edges)
    )
    assert sorted(t for row in edges[32:] for t, _ in row) == list(range(32))
    old = modify(i, original, OLD_PROB)
    q = refit(i, f, old.old, OLD_PROB)
    model = modify(i, original, 0.60).new
    gap = rank(base, q, model.safe)
    orders = [gap] + [complete(gap, bytes([j])) for j in PREFIX]
    ctx = SimpleNamespace(
        m=model,
        ev=Evaluation(model),
        q=q,
        gap=gap,
        mid=bytes(groups[0] + groups[1]),
        order=orders,
        base=base,
        i=i,
        owner=owner,
        block=original.block,
    )
    return ctx


def rewire(ctx, labels):
    rows = []
    for s, row in enumerate(ctx.m.edges[:32]):
        assert row[-1][0] >= 32 and all(t < 32 for t, _ in row[:-1])
        rows.append(row[:-1] + ((labels[s], row[-1][1]),))
    m = replace(ctx.m, edges=tuple(rows) + ctx.m.edges[32:])
    for a, b in zip(m.edges, ctx.m.edges):
        assert tuple(w for _, w in a) == tuple(w for _, w in b)
    return SimpleNamespace(**{**vars(ctx), "m": m, "ev": Evaluation(m)})


def variants(ctx):
    """Pair home links with a random cycle that preserves the incoming counts."""
    cycle = rng_for("return-cycle", ctx.i).sample(PREFIX, 16)
    away = dict(zip(cycle, cycle[1:] + cycle[:1]))
    treatment = ctx.owner
    control = {s: away[label] for s, label in treatment.items()}
    assert all(treatment[s] != control[s] for s in range(32))
    for labels in (control, treatment):
        for b in range(2):
            counts = Counter(labels[s] for s in range(32) if ctx.block[s] == b)
            assert len(counts) == 16 and set(counts.values()) == {1}
    return rewire(ctx, control), rewire(ctx, treatment)


def paths(ctx, end=72):
    seq = np.array([reference_path(ctx, order, end) for order in ctx.order])
    assert np.all(seq[:, :33] == seq[0, :33]) and np.all(seq[:, 48:73] == seq[0, 48:73])
    return seq


def graph_setup(i, f):
    source = setup(i, f)
    graphs = variants(source)
    for c in graphs:
        c.plain = SimpleNamespace(**{**vars(c), "gap": c.base})
        c.paths = {}
        c.cdf = []
        for s, row in enumerate(c.m.edges):
            dest, weights = zip(*row)
            p = [w / GAMMA for w in weights]
            # Independent construction from the rules of the room simulator.
            expected = [0.5] * 2 if s >= 32 else [0.3 / (len(p) - 1)] * (len(p) - 1) + [0.45]
            assert len(p) == len(expected) and max(abs(t - u) for t, u in zip(p, expected)) < 1e-12
            bins = list(accumulate(expected))
            bins[-1] = 1.0 if s >= 32 else 0.75
            c.cdf.append((dest, bins))
    return graphs


def rollout(c, start, masks, coins, rng):
    """Couple the always-continue path up to each policy's exit, including repeated labels."""
    active = (1 << len(masks)) - 1
    returns = [0.0] * len(masks)
    s, depth, total, discount = start, 0, 0.0, 1.0
    while True:
        safe = total + discount * c.m.safe[s]
        for j, m in enumerate(masks):
            if active >> j & 1 and m >> s & 1:
                returns[j] = safe
                active ^= 1 << j
        if not active:
            return returns
        total += discount * c.m.reward[s]
        if depth == len(coins):
            coins.append(rng.random())
        dest, bins = c.cdf[s]
        k = bisect_right(bins, coins[depth])
        if k == len(dest):
            return [total if active >> j & 1 else v for j, v in enumerate(returns)]
        s = dest[k]
        discount *= GAMMA
        depth += 1
        assert depth < 1000
