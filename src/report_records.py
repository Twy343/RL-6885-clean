"""Experiment A. Switch which transition supplies the forecast, keeping validation paired."""

import sys
from time import perf_counter

import numpy as np

from replay_core import STAGE, TASK, file_hash, pin, rng_for, save_csv, trace
from replay_graph import graph_setup, reference_path, rollout
from replay_model import policy

START, TEST, PILOT = 7000000, 7100000, 6999900
PANELS, WIDTH, HOLDOUT = 256, 64, 256
VAL_PARTS, TEST_PARTS = 16, 8
DEMAND = ("iid", "mix")
PREDICTORS = ("latest", "second", "random")
SCORING = ("episode", "value", "integrated")
RULES = ("copy", "other", "chronological", "uniform", "full", "oldest", "random")
SPLITS = ("iid", "repeat", "cycle")


def mask(c, key, n):
    order = c.order[key - 31] if key else c.gap
    if order not in c.paths:
        c.paths[order] = reference_path(c, order, 72)
    return c.paths[order][n]


def independent(c, key, n, expected):
    # A separate order builder, dense updates and iterated policy evaluation.
    v = np.array(c.q)
    m, t = c.m, c.ev.oracle.trans
    ends = list(c.gap[2:])
    if key:
        ends.remove(key)
        ends.insert(0, key)
    for s in (list(c.mid) + ends) * 2:
        if not n:
            break
        v[s] = m.reward[s] + t[s] @ np.maximum(v, m.safe)
        n -= 1
    assert n == 0 and policy(v, m.safe) == expected
    stop = [expected >> s & 1 for s in range(48)]
    cur = np.zeros(48)
    for _ in range(500):
        nxt = np.where(stop, m.safe, m.reward + t @ cur)
        if np.max(abs(cur - nxt)) < 2e-15:
            break
        cur = nxt
    else:
        raise AssertionError("iteration failed")
    err = np.max(abs(nxt[32:] - c.ev.values(expected)))
    assert err < 1e-11
    return err


def copies(pool, rng):
    n = len(pool)
    if n < 2:
        return [(0, 0)] * 3
    return [(n - 1, n - 2), (n - 2, n - 1), tuple(rng.sample(range(n), 2))]


def restart(pool, indices, next_label, uniform, u, rand, check):
    """Use the same slot in common records and replace only one candidate."""
    n = len(pool)
    copy, other = indices
    full = pool[int(u * n)] if pool else uniform
    if n < 2:
        labels = (uniform, uniform, next_label, uniform, full, uniform, uniform)
        return labels, (copy, other)
    assert 0 <= copy < n and 0 <= other < n and copy != other
    j = int((n - 1) * u)
    common = [k for k in range(n) if k != copy and k != other]
    if check:
        assert sorted(common + [other]) == [i for i in range(n) if i != copy]
        assert sorted(common + [copy]) == [i for i in range(n) if i != other]
    a, b = (other, copy) if j == n - 2 else (common[j],) * 2
    assert a != copy and b != other
    return (
        pool[a],
        pool[b],
        next_label,
        uniform,
        full,
        pool[j + 1],
        pool[j + (j >= rand)],
    ), indices


def integrate(d, pool, indices, target, rand, check):
    """Average each restart law exactly, conditional on the stopped masks and history."""
    n = len(pool)
    mean = d.mean()
    seen = d[np.asarray(pool, dtype=int) - 32]
    full = seen.mean() if n else mean
    if n < 2:
        return (mean, mean, d[target - 32], mean, full, mean, mean)
    a, b = indices
    total = seen.sum()
    v = [(total - seen[k]) / (n - 1) for k in (a, b, 0, rand)]
    assert abs(v[0] - v[1] - (seen[b] - seen[a]) / (n - 1)) < 1e-12
    if check:
        for value, index in zip(v, (a, b, 0, rand), strict=True):
            assert abs(value - np.delete(seen, index).mean()) < 1e-12
    return (v[0], v[1], d[target - 32], mean, full, v[2], v[3])


def tape(graphs, design, validate, check=False):
    z, _, keys = trace(*design)
    age = rng_for("id-age", *design)
    cuts = rng_for("id-budget", *design)
    restarts = rng_for("id-eval", *design)
    rolls = rng_for("id-rollout", *design)
    out = np.zeros((2, 3, 3, len(RULES))) if validate else np.zeros((2, 4))
    hits = np.zeros((3, 4 + len(RULES)))
    err = 0.0
    for j, key in enumerate(keys):
        h = z.warm + z.future[:j]
        pool = [y for x, y in zip(h, h[1:]) if x == h[-1]]
        n = len(pool)
        assert key == (bytes([pool[-1]]) if pool else b"")
        pairs = copies(pool, age)
        predicted = [pool[a] if n else 0 for a, _ in pairs]
        budget = cuts.randrange(24, 73)
        if check:
            past = [k for k in range(len(h) - 1) if h[k] == h[-1]]
            assert all(h[k + 1] == x for k, x in zip(past, pool, strict=True))
        target = z.future[j]
        if validate:
            uniform, u = restarts.randrange(32, 48), restarts.random()
            rand = restarts.randrange(max(1, n))
            laws = [restart(pool, pair, target, uniform, u, rand, check)[0] for pair in pairs]
            for k, (labels, (a, b)) in enumerate(zip(laws, pairs, strict=True)):
                touch = n >= 2 and pool[a] != pool[b]
                hits[k] += [
                    n > 0,
                    n >= 2,
                    touch,
                    float(touch) / (n - 1) if n >= 2 else 0,
                    *(predicted[k] == s for s in labels),
                ]
                assert (labels[0] == labels[1]) or touch
            starts = list(dict.fromkeys(s for labels in laws for s in labels))
            coins = []
        for g, c in enumerate(graphs):
            masks = [mask(c, y, budget) for y in [0] + predicted]
            v = np.stack([c.ev.values(m) for m in masks])
            if check and j in (0, 5, 15):
                for y, m in zip([0] + predicted, masks, strict=True):
                    err = max(err, independent(c, y, budget, m))
            if not validate:
                out[g] += v[:, target - 32]
                continue
            if len(set(masks)) == 1:
                continue
            draws = {s: np.asarray(rollout(c, s, masks, coins, rolls)) for s in starts}
            for k, labels in enumerate(laws):
                d = v[k + 1] - v[0]
                out[g, k, 0] += [draws[s][k + 1] - draws[s][0] for s in labels]
                out[g, k, 1] += d[np.array(labels) - 32]
                out[g, k, 2] += integrate(d, pool, pairs[k], target, rand, check)
    return out, hits / 16, err


def validation(i, check=False):
    rng = rng_for("id-design", i)
    f = rng.randrange(2)
    graphs = graph_setup(i, f)
    a = tape(graphs, (i, f, "iid", 0), True, check)
    b = (
        tape(graphs, (i, f, rng.choice(("repeat", "cycle")), 1), True, check)
        if rng.random() < 2 / 3
        else a
    )
    return np.stack((a[0], b[0])), np.stack((a[1], b[1])), max(a[2], b[2])


def deployment(i, check=False):
    total = np.zeros((3, 2, 4))
    err = 0.0
    for f in range(2):
        graphs = graph_setup(i, f)
        for p, stream in enumerate(SPLITS):
            for r in range(16):
                value, _, e = tape(graphs, (i, f, stream, r), False, check and r == 0)
                total[p] += value
                err = max(err, e)
    total /= 32
    return np.stack((total[0], total.mean(axis=0))), err


def verify_choices(folder):
    path = folder / "record_choices.npz"
    assert file_hash(path) == (folder / "record_choices.sha256").read_text().strip()
    return path


def aggregate(folder, test):
    parts = TEST_PARTS if test else VAL_PARTS
    key = "test" if test else "panel"
    xs, extra = [], []
    for part in range(parts):
        with np.load(folder / f"record_{key}_{part:02d}.npz") as z:
            ids = (
                np.arange(TEST, TEST + HOLDOUT)
                if test
                else np.arange(START, START + PANELS * WIDTH)
            )
            assert np.array_equal(z["ids"], np.split(ids, parts)[part]) and z["error"] < 1e-11
            xs.append(z["data"])
            if test:
                assert str(z["token"]) == file_hash(verify_choices(folder))
            else:
                extra.append(z["hits"])
    a = np.concatenate(xs)
    assert a.shape == ((HOLDOUT, 2, 2, 4) if test else (PANELS, 2, 2, 3, 3, len(RULES)))
    assert np.isfinite(a).all()
    return a if test else (a, np.concatenate(extra))


def freeze():
    assert not list(STAGE.glob("record_test*"))
    scores, hits = aggregate(STAGE, False)
    picked = scores > 1e-11
    path = STAGE / "record_choices.npz"
    assert not path.exists()
    np.savez_compressed(path, scores=scores, hits=hits, picked=picked)
    (STAGE / "record_choices.sha256").write_text(file_hash(path) + "\n")
    print("Frozen", picked.size, "choices", file_hash(path))


def main(mode):
    start = perf_counter()
    if mode == "pilot":
        a = [validation(i, True) for i in range(PILOT, PILOT + 16)]
        b = deployment(PILOT + 20, True)
        assert all(np.isfinite(x[0]).all() for x in a + [b])
        row = dict(
            validation=len(a),
            test=1,
            max_error=max([x[2] for x in a] + [b[1]]),
            seconds=perf_counter() - start,
        )
        save_csv(STAGE / "record_pilot.csv", [row])
        print(row)
        return
    if mode == "freeze":
        freeze()
        return
    if mode == "panel":
        ids = START + TASK * (PANELS * WIDTH // VAL_PARTS) + np.arange(PANELS * WIDTH // VAL_PARTS)
        assert 0 <= TASK < VAL_PARTS and len(ids) % WIDTH == 0
        x, hits, errors = zip(*(validation(int(i), j == 0) for j, i in enumerate(ids)))
        data = np.stack(x).reshape(-1, WIDTH, *x[0].shape).mean(axis=1)
        other = dict(hits=np.stack(hits).reshape(-1, WIDTH, *hits[0].shape).mean(axis=1))
    else:
        assert mode == "test" and 0 <= TASK < TEST_PARTS
        token = file_hash(verify_choices(STAGE))
        ids = TEST + TASK * (HOLDOUT // TEST_PARTS) + np.arange(HOLDOUT // TEST_PARTS)
        x, errors = zip(*(deployment(int(i), j == 0) for j, i in enumerate(ids)))
        data, other = np.stack(x), dict(token=token)
    path = STAGE / f"record_{mode}_{TASK:02d}.npz"
    assert not path.exists() and np.isfinite(data).all()
    np.savez_compressed(path, ids=ids, data=data, error=max(errors), **other)
    print(path.name, ids[0], ids[-1], "max error", max(errors), "seconds", perf_counter() - start)


if __name__ == "__main__":
    pin()
    main(sys.argv[1])
