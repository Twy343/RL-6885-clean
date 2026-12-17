"""Validate latest-record scheduling from full pools with nested warm histories."""

import sys
from bisect import bisect_left
from time import perf_counter

import numpy as np

from replay_core import STAGE, TASK, file_hash, pin, rng_for, save_csv
from replay_graph import graph_setup, rollout
from report_length_model import HISTORY, exhaustive
from report_records import mask
from report_traffic import policy_table

START, TEST, PILOT = 7900000, 8000000, 7899900
BLOCKS, WIDTH, HOLDOUT = 128, 256, 256
VAL_PARTS, TEST_PARTS = 16, 8
RULES = ("full", "copy", "chronological")
METHODS = ("integrated", "episode")
SIZES = (16, 256)


def tables(i, f, check):
    graphs = graph_setup(i, f)
    base, margins, err = zip(*(policy_table(c, check) for c in graphs))
    assert max(err) < 1e-11
    return graphs, np.stack(base), np.stack(margins), max(err)


def stream(world, design, validate, check):
    graphs, base, margins, _ = world
    long = HISTORY[-1]
    # A distinct byte for each independent 4-bit label.
    raw = rng_for("length-events", *design).randbytes(long + 16)
    seq = np.frombuffer(raw, dtype=np.uint8) % 16
    positions = [np.flatnonzero(seq == a).tolist() for a in range(16)]
    value = np.zeros((3, 2, 2, 3)) if validate else np.zeros((3, 2, 2))
    support = np.zeros((3, 5))
    cuts = rng_for("length-interrupt", *design)
    labels = rng_for("length-label", *design)
    rolls = rng_for("length-roll", *design)
    for j in range(16):
        t = long + j
        current, target = map(int, seq[t - 1 : t + 1])
        times = positions[current]
        stop = bisect_left(times, t - 1)
        assert times[stop] == t - 1
        budget = cuts.randrange(24, 73)
        u, uniform = labels.random(), labels.randrange(16)
        coins = []
        recent = 0
        for idx, h in enumerate(HISTORY):
            first = long - h
            begin = bisect_left(times, first)
            n = stop - begin
            key = int(seq[times[stop - 1] + 1]) + 1 if n else 0
            if recent:
                assert key == recent
            recent = key
            if not validate:
                value[idx, :, 0] += base[:, target]
                value[idx, :, 1] += margins[:, key, target]
                continue
            pool = seq[np.array(times[begin:stop], dtype=int) + 1]
            if check:
                past = seq[first:t].tolist()
                expected = [y for x, y in zip(past, past[1:]) if x == current]
                assert expected == list(pool) and (expected[-1] + 1 if expected else 0) == key
            if not n:
                continue
            d = margins[:, key]
            scores = d[:, pool]
            s = int(pool[int(n * u)])
            r = int(pool[int((n - 1) * u)]) if n > 1 else uniform
            support[idx] += [1, (pool == key - 1).mean(), target == key - 1, s == key - 1, 1 / n]
            value[idx, :, 0, 0] += scores.mean(axis=1)
            value[idx, :, 0, 1] += scores[:, :-1].mean(axis=1) if n > 1 else d.mean(axis=1)
            value[idx, :, 0, 2] += d[:, target]
            if 33 <= budget < 48:
                for g, c in enumerate(graphs):
                    pair = [mask(c, y, budget) for y in (0, key + 31)]
                    if pair[0] == pair[1]:
                        continue
                    draws = {y: rollout(c, y + 32, pair, coins, rolls) for y in {s, r, target}}
                    value[idx, g, 1] += [draws[y][1] - draws[y][0] for y in (s, r, target)]
    return value, support / 16


def validation(i, check):
    f = rng_for("length-design", i).randrange(2)
    world = tables(i, f, check)
    return *stream(world, (i, f, 0), True, check), world[-1]


def deployment(i, check):
    total = np.zeros((3, 2, 2))
    error = 0.0
    for f in range(2):
        world = tables(i, f, check)
        error = max(error, world[-1])
        for rep in range(16):
            total += stream(world, (i, f, rep), False, False)[0]
    assert np.array_equal(total[:, :, 0], np.repeat(total[:1, :, 0], 3, axis=0))
    return total / 32, np.zeros(0), error


def choice_hash():
    path = STAGE / "length_choices.npz"
    assert file_hash(path) == (STAGE / "length_choices.sha256").read_text().strip()
    return file_hash(path)


def load(test):
    n, start, parts, name = (
        (HOLDOUT, TEST, TEST_PARTS, "test") if test else (BLOCKS * WIDTH, START, VAL_PARTS, "panel")
    )
    batches, hits = [], []
    for k in range(parts):
        with np.load(STAGE / f"length_{name}_{k:02d}.npz") as z:
            assert np.array_equal(z["ids"], start + k * (n // parts) + np.arange(n // parts))
            assert z["error"] < 1e-11 and np.isfinite(z["data"]).all()
            if test:
                assert str(z["token"]) == choice_hash()
            batches.append(z["data"])
            hits.append(z["hits"])
    return np.concatenate(batches), np.concatenate(hits)


def choices():
    x, hits = load(False)
    small = x.reshape(BLOCKS, 16, 16, *x.shape[1:]).mean(axis=2)
    large = x.reshape(BLOCKS, WIDTH, *x.shape[1:]).mean(axis=1)
    assert np.max(abs(large - small.mean(axis=1))) < 1e-12
    y = np.concatenate((small, large[:, None]), axis=1)
    return dict(
        scores=large,
        picked=y > 1e-11,
        ties=abs(y) <= 1e-11,
        hits=hits.reshape(BLOCKS, WIDTH, 3, 5).mean(axis=1),
    )


def main(mode):
    start = perf_counter()
    if mode == "pilot":
        a = [validation(i, True) for i in range(PILOT, PILOT + 16)]
        b = deployment(PILOT + 20, True)
        row = dict(
            validation=len(a),
            test=1,
            max_error=max(t[-1] for t in a + [b]),
            enumeration=exhaustive(),
            seconds=perf_counter() - start,
        )
        save_csv(STAGE / "length_pilot.csv", [row])
        print(row)
        return
    if mode == "freeze":
        arrays = choices()
        path = STAGE / "length_choices.npz"
        assert not path.exists() and not list(STAGE.glob("length_test*"))
        np.savez_compressed(path, **arrays)
        (STAGE / "length_choices.sha256").write_text(file_hash(path) + "\n")
        print("Frozen", arrays["picked"].size, "decisions", choice_hash())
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
        fn, extra = deployment, dict(token=choice_hash())
    x, hits, err = zip(*(fn(int(i), j == 0) for j, i in enumerate(ids)))
    path = STAGE / f"length_{mode}_{TASK:02d}.npz"
    assert not path.exists()
    np.savez_compressed(
        path, ids=ids, data=np.stack(x), hits=np.stack(hits), error=max(err), **extra
    )
    print(path.name, ids[0], ids[-1], "max error", max(err), "seconds", perf_counter() - start)


if __name__ == "__main__":
    pin()
    main(sys.argv[1])
