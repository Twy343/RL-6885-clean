"""Experiment E. Increase validation panels under fixed probabilities of retaining the copy."""

import sys
from time import perf_counter

import numpy as np

from replay_core import STAGE, TASK, file_hash, pin, rng_for, save_csv, trace
from replay_graph import graph_setup, rollout
from report_records import independent, mask, restart, tape

START, TEST, PILOT = 7600000, 7700000, 7599900
BLOCKS, WIDTH, HOLDOUT = 128, 256, 256
VAL_PARTS, TEST_PARTS = 16, 8
RATES = np.array([0.0, 0.09, 0.25, 1.0])
RULES = ("zero", "nine", "quarter", "all", "chronological")
METHODS = ("integrated", "episode")
SIZES = (4, 16, 64, 256)


def score(graphs, design, validate, check):
    z, _, keys = trace(*design)
    cuts = rng_for("id-budget", *design)
    labels = rng_for("id-eval", *design)
    coin = rng_for("size-retain", *design)
    rolls = rng_for("size-episode", *design)
    result = np.zeros((2, 2, 5)) if validate else np.zeros((2, 2))
    error = 0.0
    for j, key in enumerate(keys):
        budget = cuts.randrange(24, 73)
        y = key[0] if key else 0
        target = z.future[j]
        if validate:
            h = z.warm + z.future[:j]
            pool = [b for a, b in zip(h, h[1:]) if a == h[-1]]
            n = len(pool)
            assert y == (pool[-1] if pool else 0)
            uniform, u = labels.randrange(32, 48), labels.random()
            pair = (n - 1, n - 2) if n >= 2 else (0, 0)
            starts, _ = restart(pool, pair, target, uniform, u, labels.randrange(max(1, n)), check)
            keep = coin.random() < RATES
            assert not keep[0] and keep[-1]
            coins = []
        for g, c in enumerate(graphs):
            masks = [mask(c, t, budget) for t in (0, y)]
            if check and j in (3, 11):
                error = max(error, independent(c, y, budget, masks[1]))
            if not validate:
                result[g] += [c.ev.values(m)[target - 32] for m in masks]
            elif masks[0] != masks[1]:
                d = c.ev.values(masks[1]) - c.ev.values(masks[0])
                if n < 2:
                    left = right = d.mean()
                else:
                    a = d[np.asarray(pool) - 32]
                    left = a[:-1].mean()
                    right = (a[:-2].sum() + a[-1]) / (n - 1)
                result[g, 0, :4] += left + RATES * (right - left)
                result[g, 0, 4] += d[target - 32]
                values = {s: rollout(c, s, masks, coins, rolls) for s in dict.fromkeys(starts[:3])}
                f = [values[s][1] - values[s][0] for s in starts[:3]]
                result[g, 1, :4] += np.where(keep, f[1], f[0])
                result[g, 1, 4] += f[2]
    if check:
        saved = tape(graphs, design, validate)[0]
        reference = saved[:, 0, 2, :3] if validate else saved[:, :2]
        current = result[:, 0, [0, 3, 4]] if validate else result
        error = max(error, np.max(abs(reference - current)))
        assert error < 1e-11
    return result, error


def validation(i, check):
    f = rng_for("id-design", i).randrange(2)
    return score(graph_setup(i, f), (i, f, "iid", 0), True, check)


def deployment(i, check):
    total = np.zeros((2, 2))
    error = 0.0
    for f in range(2):
        graphs = graph_setup(i, f)
        for rep in range(16):
            value, e = score(graphs, (i, f, "iid", rep), False, check and rep == 0)
            error = max(error, e)
            total += value
    return total / 32, error


def path_hash():
    path = STAGE / "size_choices.npz"
    assert file_hash(path) == (STAGE / "size_choices.sha256").read_text().strip()
    return file_hash(path)


def load(test):
    first, n, parts, name = (
        (TEST, HOLDOUT, TEST_PARTS, "test") if test else (START, BLOCKS * WIDTH, VAL_PARTS, "panel")
    )
    chunks = []
    for k in range(parts):
        with np.load(STAGE / f"size_{name}_{k:02d}.npz") as z:
            assert np.array_equal(z["ids"], first + k * (n // parts) + np.arange(n // parts))
            assert z["error"] < 1e-11 and np.isfinite(z["data"]).all()
            chunks.append(z["data"])
            if test:
                assert str(z["token"]) == path_hash()
    return np.concatenate(chunks)


def selections():
    x = load(False)
    scores, selected, ties = [], [], []
    for size in SIZES:
        v = x.reshape(BLOCKS, WIDTH // size, size, *x.shape[1:]).mean(axis=2)
        scores.append(v.mean(axis=1))
        selected.append((v > 1e-11).mean(axis=1))
        ties.append((abs(v) <= 1e-11).mean(axis=1))
    assert np.max(abs(np.stack(scores) - scores[0])) < 1e-12
    return dict(scores=scores[-1], picked=np.stack(selected, axis=-1), ties=np.stack(ties, axis=-1))


def main(mode):
    start = perf_counter()
    if mode == "pilot":
        a = [validation(i, True) for i in range(PILOT, PILOT + 24)]
        b = deployment(PILOT + 30, True)
        row = dict(
            validation=len(a),
            test=1,
            max_error=max(t[1] for t in a + [b]),
            seconds=perf_counter() - start,
        )
        save_csv(STAGE / "size_pilot.csv", [row])
        print(row)
        return
    if mode == "freeze":
        arrays = selections()
        path = STAGE / "size_choices.npz"
        assert not path.exists() and not list(STAGE.glob("size_test*"))
        np.savez_compressed(path, **arrays)
        (STAGE / "size_choices.sha256").write_text(file_hash(path) + "\n")
        print(
            "Frozen sums of choices",
            path_hash(),
            "decision count",
            sum(BLOCKS * (WIDTH // k) * 2 * 2 * len(RULES) for k in SIZES),
        )
        return
    if mode == "panel":
        n = BLOCKS * WIDTH // VAL_PARTS
        assert 0 <= TASK < VAL_PARTS
        ids = START + TASK * n + np.arange(n)
        fn, extra = validation, {}
    else:
        assert mode == "test" and 0 <= TASK < TEST_PARTS
        n = HOLDOUT // TEST_PARTS
        ids = TEST + TASK * n + np.arange(n)
        fn, extra = deployment, dict(token=path_hash())
    data, err = zip(*(fn(int(i), j == 0) for j, i in enumerate(ids)))
    path = STAGE / f"size_{mode}_{TASK:02d}.npz"
    assert not path.exists()
    np.savez_compressed(path, ids=ids, data=np.stack(data), error=max(err), **extra)
    print(path.name, ids[0], ids[-1], "max error", max(err), "seconds", perf_counter() - start)


if __name__ == "__main__":
    pin()
    main(sys.argv[1])
