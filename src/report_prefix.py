"""Experiment B. Integrate policy returns over a common, unannounced interruption."""

import sys
from time import perf_counter

import numpy as np

import order_use
from order_use import demand, independent
from replay_core import STAGE, TASK, pin, save_csv
from replay_fit import layout, panels
from replay_model import policy

START, N, PARTS = 7200000, 2048, 8
ORDERS = order_use.ORDERS[:6]
CUTS = np.arange(32, 81)
ERROR = 0.55**2 / 2
WEIGHTS = np.array([1 - ERROR, ERROR / 2, ERROR / 2])


def build(room, ctx, fit):
    return order_use.schedules(room, ctx, fit)[:6]


def prefix(ctx, q, seq, fee, check):
    safe = ctx.m.safe
    reward = list(ctx.m.reward)
    reward[32:] = (np.asarray(reward[32:]) - fee).tolist()
    v = list(q)
    mask = int(policy(q, safe))
    if check:
        dense = np.array(q)
    masks = []
    for j, s in enumerate(seq, 1):
        v[s] = reward[s] + sum(w * max(v[t], safe[t]) for t, w in ctx.m.edges[s])
        mask = mask | (1 << s) if v[s] < safe[s] else mask & ~(1 << s)
        if check:
            dense[s] = reward[s] + ctx.ev.oracle.trans[s] @ np.maximum(dense, safe)
            assert int(policy(dense, safe)) == mask and abs(v[s] - dense[s]) < 1e-12
        if j >= 32:
            masks.append(mask)
    return masks


def values(room, truth, masks, price, total, check):
    """Batch solves for unique masks and evaluate the two scoring prices separately."""
    uniq, ix = np.unique(masks.reshape(-1), return_inverse=True)
    oracle = truth.ev.oracle
    cont = (uniq[:, None] >> np.arange(48) & 1) == 0
    mat = oracle.eye - cont[:, :, None] * oracle.trans
    rewards = room.pay[:, None] - np.vstack((np.zeros((32, 2)), price))
    rhs = np.where(cont[:, :, None], rewards, room.safe[:, None])
    v = np.linalg.solve(mat, rhs)
    targets = np.einsum("i,nij->nj", total, v[:, 32:])
    err = 0.0
    if check:
        ref = independent(room, truth, [int(m) for m in uniq], price, total)
        err = np.max(abs(ref - targets))
        assert err < 1e-11
    all_returns = targets[ix].reshape(*masks.shape, 2)
    return all_returns, err


def one(i, check=False, builder=build, full=False):
    room = layout(i)
    total = demand(room)
    error, out, unfinished = 0.0, 0.0, 0.0
    codes = []
    for j, k, fit, p, graphs, code in panels(room):
        if k != 2:
            continue
        codes.append(code)
        fees = p[:, [1, 0]]
        seqs = [builder(room, c, fit) for c in graphs]
        audit = check and j == 0
        masks = np.array(
            [
                [[prefix(c, fit[0], seq, fee, audit) for seq in choices] for fee in fees.T]
                for c, choices in zip(graphs, seqs, strict=True)
            ]
        )
        assert masks.shape == (4, 2, len(seqs[0]), len(CUTS))
        if builder == build:
            assert np.all(masks[:, :, 1:, 0] == masks[:, :, 1:2, 0])
        if audit:
            for c, paths in zip(graphs, seqs, strict=True):
                assert all(
                    len(s) == 80
                    and bytes(t for t in s if t < 32) == c.mid * 2
                    and sorted(t for t in s if t >= 32) == list(range(32, 48))
                    for s in paths
                )
        remaining = (
            16
            - (
                np.array([[[s >= 32 for s in seq] for seq in paths] for paths in seqs]).cumsum(
                    axis=2
                )[:, :, 31:]
            )
        )
        assert remaining.min() == 0 and (remaining[:, :, -1] == 0).all()
        for s, truth in enumerate(graphs):
            model = [s, s ^ 1, s ^ 2]
            y, e = values(room, truth, masks[model], fees, total, audit and s == i % 4)
            error = max(error, e)
            z = np.tensordot(WEIGHTS, y, axes=(0, 0))
            out += z if full else np.stack((z[0, ..., 0], z[1, ..., 1]))
            unfinished += np.tensordot(WEIGHTS, remaining[model], axes=(0, 0))
    assert len(codes) == 4 and np.isfinite(out).all()
    return out / 16, unfinished / 16, np.asarray(codes, dtype=np.uint8), error


def pilot():
    start = perf_counter()
    errors = []
    for i in range(START - 100, START - 96):
        v, n, codes, e = one(i, True)
        ref, rc, _ = order_use.one(i, pilot=True)
        assert np.array_equal(rc, codes)
        last = (1 - ERROR) * ref[0] + ERROR * ref[1]
        diff = np.max(abs(last[:, :6] - v[..., -1]))
        assert diff < 1e-11 and np.max(abs(n[1] - np.clip(48 - CUTS, 0, 16))) < 1e-10
        assert np.max(abs(n[3] - np.clip(16 - (CUTS - 31) // 2, 0, 16))) < 1e-10
        errors.append((e, diff))
    row = dict(
        layouts=len(errors),
        iterative_error=max(x[0] for x in errors),
        endpoint_error=max(x[1] for x in errors),
        seconds=perf_counter() - start,
    )
    save_csv(STAGE / "prefix_pilot.csv", [row])
    print(row)


def sample(first=START, n=N, parts=PARTS, name="prefix", builder=build, full=False):
    start = perf_counter()
    assert 0 <= TASK < parts and n % parts == 0
    ids = first + TASK * (n // parts) + np.arange(n // parts)
    v, u, c, e = zip(*(one(int(i), j == 0, builder, full) for j, i in enumerate(ids)))
    path = STAGE / f"{name}_{TASK:02d}.npz"
    assert not path.exists()
    np.savez_compressed(
        path, ids=ids, data=np.stack(v), missing=np.stack(u), codes=np.stack(c), error=max(e)
    )
    print(path.name, ids[0], ids[-1], "max error", max(e), "seconds", perf_counter() - start)


def read(folder=STAGE, first=START, n=N, parts=PARTS, name="prefix"):
    chunks = []
    for i in range(parts):
        with np.load(folder / f"{name}_{i:02d}.npz") as z:
            assert np.array_equal(z["ids"], first + i * (n // parts) + np.arange(n // parts))
            assert z["error"] < 1e-11 and z["codes"].shape == (n // parts, 4, 3)
            chunks.append((z["data"], z["missing"], z["codes"]))
    result = tuple(np.concatenate(xs) for xs in zip(*chunks))
    assert all(np.isfinite(x).all() for x in result)
    return result


if __name__ == "__main__":
    pin()
    if sys.argv[1] == "pilot":
        pilot()
    else:
        assert sys.argv[1] == "sample"
        sample()
