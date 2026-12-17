"""Generate paired planning models, observation histories and cost schedules."""

from collections import Counter
from dataclasses import replace
from itertools import product
from random import Random
from types import SimpleNamespace

import numpy as np

from replay_core import rng_for
from replay_graph import OLD_PROB, modify, rewire, variants
from replay_model import GAMMA, PREFIX, Oracle, rank, rooms, traversal

PRICE = 0.20


DEPTHS = (4, 32)
ALPHA = np.arange(5) / 4


def layout(i):
    # Draw traversal order independently of the observations used to fit values.
    order_id = rng_for("fit-order", i).randrange(2)
    world = rooms(i)
    groups, base = traversal(world, i, order_id)
    owner, entrances = {}, [[] for _ in PREFIX]
    rng = rng_for("ownership", i)
    for b in (0, 1):
        cells = [s for s in range(32) if world.block[s] == b]
        for s, label in zip(cells, rng.sample(PREFIX, 16)):
            owner[s] = label
            entrances[label - 32].append((s, GAMMA / 2))
    edges = world.old.edges[:32] + tuple(map(tuple, entrances))
    world = replace(world, old=replace(world.old, edges=edges), new=replace(world.new, edges=edges))
    model = modify(i, world, 0.60).new
    ctx = SimpleNamespace(
        i=i, m=model, base=base, mid=bytes(groups[0] + groups[1]), owner=owner, block=world.block
    )
    graphs = variants(ctx)
    assert all(g.m.safe == model.safe and g.m.reward == model.reward for g in graphs)
    return SimpleNamespace(
        i=i,
        old=modify(i, world, OLD_PROB).old,
        graphs=graphs,
        order_id=order_id,
        base=base,
        safe=np.array(model.safe),
        pay=np.array(model.reward),
    )


def fees(gap):
    order = np.frombuffer(gap[2:], dtype=np.uint8) - 32
    p = np.zeros((16, 5))
    p[order[:4]] = PRICE * ALPHA
    p[order[-4:]] = PRICE * (1 - ALPHA)
    return p


def observations(room, d, j):
    # Retain the generator's original draw order so a replayed log reconstructs its checkpoint.
    field = 2 * j + ((room.i & 1) ^ d)
    rng = Random(room.i * 97919 + field * 4001 + 38969)
    coins = rng_for("diversion", room.i, field)
    data = np.empty((48, DEPTHS[d]), dtype=np.int16)
    for s, row in enumerate(room.old.edges):
        for k in range(DEPTHS[d]):
            tick = rng.randrange(4)
            dest = row[rng.randrange(len(row) - (s < 32))][0]
            if s < 32 and coins.random() < OLD_PROB:
                dest = row[-1][0]
            data[s, k] = -1 if s < 32 and tick == 0 else dest
    return data


def train(room, data):
    n = data.shape[1]
    edges = tuple(
        tuple((t, GAMMA * k / n) for t, k in sorted(Counter(row).items()) if t >= 0)
        for row in data.tolist()
    )
    q = tuple(Oracle(replace(room.old, edges=edges)).opt_q)
    v = np.r_[np.maximum(q, room.safe), 0.0]
    bellman = np.array(room.old.reward) + GAMMA * v[data].mean(axis=1)
    assert np.max(abs(bellman - q)) < 1e-9
    return q, rank(room.base, q, room.safe)


BANKS = (0, 17, 34, 51)


def bank(room, d, start):
    return np.concatenate([observations(room, d, j) for j in range(start, start + 16)], axis=1)


COUNTS = (6, 12, 24)


def fits(room):
    for start in BANKS:
        logs = bank(room, 0, start)
        yield [train(room, logs[:, :n]) for n in COUNTS]


def prices(fit):
    rank = fees(fit[1])
    # The last three columns enable the original five-price direct-solve check.
    return np.column_stack((rank[:, 2], np.zeros(16), rank[:, (0, 1, 4)]))


def assignment(i, block):
    order = rng_for("independent-home", i, block).sample(PREFIX, 16)
    ring = rng_for("independent-cycle", i, block).sample(PREFIX, 16)
    away = [s for s in ring if s not in order[:8]]
    base = {s: s for s in order[:8]}
    base.update(dict(zip(away, away[1:] + away[:1])))
    return order, ring, base


def exchange(base, label, partner):
    switch = {label: partner, partner: label}
    changed = {switch.get(k, k): switch.get(v, v) for k, v in base.items()}
    assert sum(base[k] != changed[k] for k in base) == 3
    maps = (changed, base) if base[label] == label else (base, changed)
    assert maps[0][label] != label and maps[1][label] == label
    for mapping in maps:
        assert sum(a == b for a, b in mapping.items()) == 8
        assert sorted(mapping.values()) == list(PREFIX)
    return maps


def wired(ref, maps):
    out = {s: maps[ref.block[s]][v] for s, v in ref.owner.items()}
    for b in (0, 1):
        cells = [s for s in range(32) if ref.block[s] == b]
        assert Counter(out[s] for s in cells) == Counter(PREFIX)
        assert sum(out[s] == ref.owner[s] for s in cells) == 8
    return rewire(ref, out)


STATES = tuple(product((0, 1), repeat=2))


def panels(room):
    """Rebuild the matched room assignments with the original random streams."""
    i = room.i
    bases = [assignment(i, b)[2] for b in (0, 1)]
    for j, fs in enumerate(fits(room)):
        for k, fit in enumerate(fs):
            label = fit[1][2]
            code = [label]
            pairs = []
            for b, base in enumerate(bases):
                home = base[label] == label
                pool = [s for s in PREFIX if (base[s] == s) != home]
                partner = rng_for("independent-partner", i, b, j, COUNTS[k]).choice(pool)
                code.append(partner)
                pairs.append(exchange(base, label, partner))
            graphs = [wired(room.graphs[0], (pairs[0][a], pairs[1][b])) for a, b in STATES]
            yield j, k, fit, prices(fit), graphs, code
