"""Finite discounted planning task, policy evaluation and request streams."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random

import numpy as np

GAMMA = 15 / 16
LEAVES, MIDDLE, STARTS = 40, 32, 16


def shuffled(rng, values):
    return rng.sample(values, len(values))


def ranks(layout, field, n):
    return shuffled(Random(101003 * layout + 379 * field + 688567), range(n))


N = MIDDLE + STARTS
P = 0.75
BETA = GAMMA * P


@dataclass
class Model:
    edges: tuple
    reward: tuple
    safe: tuple
    leaf: tuple


def policy(q, safe):
    return sum(1 << s for s, (a, b) in enumerate(zip(q, safe)) if a < b)


def full(m, q):
    values = [max(x, y) for x, y in zip(q, m.safe)] + list(m.leaf)
    return [r + sum(w * values[t] for t, w in edges) for r, edges in zip(m.reward, m.edges)]


class Oracle:
    def __init__(self, m):
        self.m = m
        self.trans = np.zeros((N, N))
        self.pay = np.array(m.reward)
        for i, row in enumerate(m.edges):
            for t, w in row:
                if t < N:
                    self.trans[i, t] += w
                else:
                    self.pay[i] += w * m.leaf[t - N]
        self.eye = np.eye(N)
        self.opt_q, self.opt_mask = self.optimum()

    def system(self, mask):
        risk = np.array([not (mask >> s) & 1 for s in range(N)])
        trans = self.trans * risk[:, None]
        rewards = np.where(risk, self.pay, self.m.safe)
        return self.eye - trans, rewards, risk

    def optimum(self):
        mask = 0
        seen = set()
        for _ in range(200):
            a, b, _ = self.system(mask)
            values = np.linalg.solve(a, b)
            q = self.pay + self.trans @ values
            new = policy(q, self.m.safe)
            if new == mask or new in seen:
                if new != mask:
                    # Linear solves can select opposite sides of a numerically tied action.
                    switched = [s for s in range(N) if ((new ^ mask) >> s) & 1]
                    assert all(abs(q[s] - self.m.safe[s]) < 1e-12 for s in switched)
                assert max(abs(x - y) for x, y in zip(full(self.m, q), q)) < 1e-9
                return q.tolist(), new
            seen.add(mask)
            mask = new
        raise AssertionError("optimal policy iteration")


def order_for(seed, field):
    return tuple(ranks(seed, field, N))


def components(edges, order):
    """Tarjan yields each dependency component as soon as it can be solved."""
    n = len(edges)
    index = [-1] * n
    low = [0] * n
    active = bytearray(n)
    stack = []
    number = 0

    def visit(s):
        nonlocal number
        index[s] = low[s] = number
        number += 1
        stack.append(s)
        active[s] = 1
        for t, _ in edges[s]:
            if t >= n:
                continue
            if index[t] < 0:
                yield from visit(t)
                low[s] = min(low[s], low[t])
            elif active[t]:
                low[s] = min(low[s], index[t])
        if low[s] == index[s]:
            group = []
            while True:
                t = stack.pop()
                active[t] = 0
                group.append(t)
                if t == s:
                    break
            yield group

    for s in order:
        if index[s] < 0:
            yield from visit(s)


PREFIX = tuple(range(MIDDLE, N))


def graph_digest(m):
    return sha256(
        json.dumps((m.edges, m.reward, m.safe, m.leaf), separators=(",", ":")).encode()
    ).hexdigest()


def traversal(x, seed, f):
    base = order_for(seed, f)
    first = next(i for i in base if i < MIDDLE)
    second = next(i for i in base if i < MIDDLE and x.block[i] != x.block[first])
    initial = bytes([first, second] + [i for i in base if i >= MIDDLE])
    order = tuple(initial) + tuple(i for i in base if i < MIDDLE and i not in initial)
    groups = tuple(tuple(g) for g in components(x.new.edges, order))
    assert tuple(map(len, groups)) == (16, 16) + 16 * (1,)
    assert tuple(g[0] for g in groups[2:]) == tuple(initial[2:])
    assert all(len({x.block[i] for i in group}) == 1 for group in groups[:2])
    return groups[:2], initial


@dataclass
class Rooms:
    old: Model
    new: Model
    block: tuple
    signature: str


def rooms(seed):
    rng = Random(715609 * seed + 70597)
    labels = rng.sample(range(MIDDLE), MIDDLE)
    edges, old, new, safe = ([None] * N for _ in range(4))
    blocks = [None] * MIDDLE
    for k, s in enumerate(labels):
        b, k = divmod(k, 16)
        y, x = divmod(k, 4)
        neighbors = [
            labels[16 * b + 4 * yy + xx]
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1))
            if 0 <= yy < 4 and 0 <= xx < 4
        ]
        blocks[s] = b
        edges[s] = tuple((t, BETA / len(neighbors)) for t in neighbors)
        old[s] = rng.uniform(0.34, 0.46)
        # In each room one half has a larger decrease. The boundary is vertical or horizontal.
        new[s] = old[s] - (0.20 if (x if not b else y) < 2 else 0.08)
        safe[s] = rng.uniform(0.92, 1.18)
    for s in PREFIX:
        n = rng.choice((4, 8, 12, 16))
        neighbors = rng.sample(range(MIDDLE), n)
        edges[s] = tuple((t, GAMMA / n) for t in neighbors)
        old[s] = new[s] = 0.0
        safe[s] = rng.uniform(0.95, 1.30)
    before = Model(tuple(edges), tuple(old), tuple(safe), ())
    after = replace(before, reward=tuple(new))
    for i, row in enumerate(before.edges):
        total = BETA if i < MIDDLE else GAMMA
        assert abs(sum(w for t, w in row) - total) < 1e-12
        assert len(row) == len(set(t for t, w in row))
        if i < MIDDLE:
            assert 2 <= len(row) <= 4 and all(blocks[t] == blocks[i] for t, w in row)
    return Rooms(before, after, tuple(blocks), graph_digest(after))


def n_samples(seed, f):
    return (4, 32)[(seed + f) % 2]


@dataclass(frozen=True)
class Stream:
    warm: tuple
    future: tuple
    favored: tuple
    probability: float
    cycle: tuple


def markov(seed, field, prob=0.75):
    """Yoke resets and one-step surprises by applying a time-dependent relabeling."""
    deck = Random(seed * 78139 + field * 347 + 121111).sample(PREFIX, 16)
    rng = Random(seed * 33619 + field * 221 + 870869)
    jumps = [rng.randrange(16) for _ in range(64)]
    preserve = [False] + [rng.random() < prob for _ in range(63)]
    labels = []
    for i, d in enumerate(jumps):
        labels.append(labels[-1] if preserve[i] else d)
    records = {}
    for kind in ("iid", "repeat", "cycle"):
        path = jumps if kind == "iid" else labels
        stride = int(kind == "cycle")
        starts = tuple(deck[(u + stride * t) % 16] for t, u in enumerate(path))
        forecast = tuple(deck[(path[j - 1] + stride * j) % 16] for j in range(48, 64))
        records[kind] = Stream(
            starts[:48], starts[48:], forecast, 0.0 if kind == "iid" else prob, tuple(deck)
        )
    return records


def reference(history):
    """Predict with the successor of the latest earlier occurrence of the current label."""
    for k in range(len(history) - 2, -1, -1):
        if history[k] == history[-1]:
            return bytes([history[k + 1]])
    return b""


def rank(base, values, safe):
    return base[:2] + bytes(sorted(base[2:], key=lambda i: abs(values[i] - safe[i])))


def complete(base, packet):
    # The first two vertices reach the two rings. Preserve the remaining ordinary order.
    return base[:2] + packet + base[2:].translate(None, packet)
