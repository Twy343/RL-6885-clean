"""Replay order schedules and independent scoring for the interruption studies."""

from collections import Counter

import numpy as np

from replay_core import rng_for, trace
from replay_fit import layout, panels
from replay_model import policy


def histories(i, f):
    # Preserve each replicate separately. Index 0 and the overall mean are checked below.
    arrays = np.zeros((16, 2, 17, 16))
    for j in range(16):
        for stream in ("iid", "repeat", "cycle"):
            z, _, keys = trace(i, f, stream, j)
            for s, key in zip(z.future, keys):
                arrays[j, int(stream != "iid"), key[0] - 31 if key else 0, s - 32] += 1
    arrays[:, 1] /= 2
    assert np.all(arrays.sum(axis=(2, 3)) == 16)
    return arrays


def routes(ctx, fit):
    inside, entrance = ctx.mid, fit[1][2:]
    assert sorted(inside) == list(range(32)) and sorted(entrance) == list(range(32, 48))
    return entrance + inside + inside, inside + entrance + inside, inside + inside + entrance


def backup(ctx, q, seq, fees):
    model = ctx.m
    v = list(q)
    for s in seq:
        v[s] = model.reward[s] + sum(w * max(v[t], model.safe[t]) for t, w in model.edges[s])
        if s >= 32:
            v[s] -= fees[s - 32]
    return int(policy(v, model.safe))


def dense_check(ctx, fit, fees, paths, masks):
    """Separate dense sequential updates using the planning matrix and a reversed entrance pass."""
    q, order = fit
    matrix = ctx.ev.oracle.trans
    assert not matrix[32:, 32:].any()
    reward = np.asarray(ctx.m.reward) - np.r_[np.zeros(32), fees]
    safe = np.array(ctx.m.safe)
    for k, seq in enumerate(paths):
        assert len(seq) == 80 and Counter(seq) == Counter([*range(32), *range(48)])
        lo = 32 * k
        assert seq[lo : lo + 16] == order[2:]
        for traversal in (seq, seq[:lo] + seq[lo : lo + 16][::-1] + seq[lo + 16 :]):
            v = np.array(q)
            for s in traversal:
                v[s] = reward[s] + matrix[s] @ np.maximum(v, safe)
            assert int(policy(v, safe)) == masks[k]


def independent(room, truth, masks, price, total):
    """Evaluate all fixed policies together by iteration, without direct linear solves."""
    active = np.array([[(m >> s) & 1 == 0 for m in masks] for s in range(48)])
    reward = room.pay[:, None] - np.vstack([np.zeros((32, 2)), price])
    transition = np.zeros((48, 48))
    for s, edges in enumerate(truth.m.edges):
        for target, weight in edges:
            transition[s, target] += weight
    v = np.zeros((48, 2 * len(masks)))
    for _ in range(500):
        new = np.where(
            np.repeat(active, 2, axis=1),
            np.tile(reward, len(masks)) + transition @ v,
            room.safe[:, None],
        )
        if np.max(abs(new - v)) < 2e-15:
            break
        v = new
    else:
        raise AssertionError("policy evaluation did not converge")
    return (total @ new[32:]).reshape(-1, 2)


def score(room, truth, paths, price, total, check):
    """Reuse linear solves only for identical action masks on the same true graph."""
    oracle = truth.ev.oracle
    scores = {}
    values = []
    for pair in paths:
        out = np.empty((2, len(pair[0])))
        for c, masks in enumerate(pair):
            for k, mask in enumerate(masks):
                if mask not in scores:
                    mat, rhs, active = oracle.system(mask)
                    reward = np.repeat(rhs[:, None], 2, axis=1)
                    reward[32:] -= active[32:, None] * price
                    scores[mask] = total @ np.linalg.solve(mat, reward)[32:]
                out[c, k] = scores[mask][c]
        values.append(out)
    error = 0.0
    if check:
        reference = independent(room, truth, list(scores), price, total)
        error = float(np.max(abs(np.array(list(scores.values())) - reference)))
    return np.stack(values), error


def demand(room):
    weights = histories(room.i, room.order_id).mean(axis=0)
    total = ((weights[0] + 2 * weights[1]) / 3).sum(axis=0)
    assert abs(total.sum() - 16) < 1e-12
    return total


def experiment(i, builder, size, pilot, audit):
    room = layout(i)
    total = demand(room)
    out = np.zeros((2, 2, size))
    codes = np.empty((4, 3), dtype=np.uint8)
    errors = [0.0]
    for j, k, fit, p, graphs, code in panels(room):
        if k != 2:
            continue
        codes[j] = code
        price = p[:, [1, 0]]
        check = j == 0 and (pilot or audit)
        plans = [builder(room, g, fit, price, check) for g in graphs]
        for s, truth in enumerate(graphs):
            choices = [plans[u] for u in (s, s ^ 1, s ^ 2)]
            values, err = score(room, truth, choices, price, total, check and (pilot or s == i % 4))
            out[0] += values[0]
            out[1] += (values[1] + values[2]) / 2
            errors.append(err)
    assert np.isfinite(out).all() and max(errors) < 1e-11
    return out / 16, codes, max(errors)


ORDERS = ("first", "middle", "last", "before", "shuffle", "after_home", "after_away", "after_all")


def schedules(room, ctx, fit):
    # The graph supplied for planning can differ from the graph used for scoring.
    mid = ctx.mid
    readers = mid[:16]
    assert len({ctx.block[s] for s in readers}) == 1
    destinations = [ctx.m.edges[s][-1][0] for s in readers]
    assert (
        sorted(destinations)
        == sorted(ctx.m.edges[s][-1][0] for s in mid[16:])
        == list(range(32, 48))
    )
    home = [ctx.owner[s] == e for s, e in zip(readers, destinations, strict=True)]
    assert sum(home) == 8
    shuffle = rng_for("order-shuffle", room.i, fit[1].hex()).sample(range(32, 48), 16)
    result = list(routes(ctx, fit))
    for name in ORDERS[3:]:
        order = list(mid)
        targets = shuffle if name == "shuffle" else destinations
        for s, e, h in zip(readers, targets, home, strict=True):
            late = (
                name == "after_all"
                or (name == "after_home" and h)
                or (name == "after_away" and not h)
            )
            order.extend((s, e) if late else (e, s))
        result.append(bytes(order) + mid[16:])
    for path in result:
        assert len(path) == 80 and bytes(t for t in path if t < 32) == mid + mid
        assert sorted(t for t in path if t >= 32) == list(range(32, 48))
    return result


def validate(ctx, fit, price, sequences, masks):
    dense_check(ctx, fit, price, sequences[:3], masks[:3])
    m = ctx.m
    reads = [ctx.m.edges[s][-1][0] for s in ctx.mid]
    for key, path, expected in zip(ORDERS[3:], sequences[3:], masks[3:], strict=True):
        assert Counter(path) == Counter([*range(32), *range(48)])
        during = list(path[32:])
        late = 0
        for j, e in enumerate(reads[:16]):
            s = ctx.mid[j]
            assert (s in [t for t, w in m.edges[e]]) == (ctx.owner[s] == e)
            if key == "shuffle":
                assert during[2 * j] >= 32 and during[2 * j + 1] == s
            else:
                assert abs(during.index(e) - during.index(s)) == 1
                late += during.index(s) < during.index(e)
                assert during.index(e) < during.index(ctx.mid[reads.index(e, 16)])
        assert late == dict(before=0, shuffle=0, after_home=8, after_away=8, after_all=16)[key]
        v = np.array(fit[0])
        reward = np.array(m.reward) - np.r_[np.zeros(32), price]
        for s in path:
            v[s] = reward[s] + ctx.ev.oracle.trans[s] @ np.maximum(v, m.safe)
        assert int(policy(v, m.safe)) == expected


def prepare(room, ctx, fit, price, check):
    seq = schedules(room, ctx, fit)
    masks = []
    for fees in price.T:
        row = tuple(backup(ctx, fit[0], s, fees) for s in seq)
        if check:
            validate(ctx, fit, fees, seq, row)
        masks.append(row)
    return masks


def one(i, pilot=False, audit=False):
    return experiment(i, prepare, len(ORDERS), pilot, audit)
