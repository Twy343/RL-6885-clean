"""Experiment D. Randomize record overlap for a three-observation scheduler."""

import sys
from collections import Counter
from time import perf_counter

import numpy as np

from replay_core import STAGE, TASK, file_hash, pin, rng_for, save_csv
from replay_graph import graph_setup, reference_path, rollout
from replay_model import complete, policy
from report_records import HOLDOUT, PANELS, SCORING, TEST_PARTS, VAL_PARTS, WIDTH

START, TEST, PILOT = 7400000, 7500000, 7399900
PROCESSES = ("iid", "repeat", "cycle", "hot")
DEMAND = ("iid", "mix", "hot")
RULES = ("shared0", "shared1", "shared2", "shared3", "chronological", "uniform", "kernel")


def world(design):
    kind = design[2]
    deck = rng_for("overlap-deck", *design).sample(range(32, 48), 16)
    following = dict(zip(deck, deck[1:] + deck[:1], strict=True))
    initial = deck if kind != "hot" else deck[:4] * 7 + deck[4:]
    assert len(initial) == (40 if kind == "hot" else 16)
    kernel = {}
    for a in deck:
        if kind in ("iid", "hot"):
            kernel[a] = initial
        else:
            preferred = a if kind == "repeat" else following[a]
            kernel[a] = deck + [preferred] * 48
    return initial, kernel


def triplets(design, kernel):
    fit = rng_for("overlap-fit", *design)
    hold = rng_for("overlap-hold", *design)
    return {
        a: ([fit.choice(pool) for _ in range(3)], [hold.choice(pool) for _ in range(3)])
        for a, pool in sorted(kernel.items())
    }


def mask(c, priority, budget, check):
    path = complete(c.gap, bytes(priority))
    if path not in c.paths:
        c.paths[path] = reference_path(c, path, 72)
    result = c.paths[path][budget]
    if check:
        seq = list(c.mid) + priority + [s for s in c.gap[2:] if s not in priority]
        assert list(path[2:]) == seq[32:] and sorted(seq) == list(range(48))
        v = np.array(c.q)
        for s in (seq * 2)[:budget]:
            v[s] = c.m.reward[s] + c.ev.oracle.trans[s] @ np.maximum(v, c.m.safe)
        assert int(policy(v, c.m.safe)) == result
    return result


def check_kernel(initial, kernel, name):
    p = np.array([initial.count(s) / len(initial) for s in range(32, 48)])
    t = np.array(
        [[kernel[a].count(s) / len(kernel[a]) for s in range(32, 48)] for a in range(32, 48)]
    )
    assert np.allclose(p @ t, p, atol=1e-14, rtol=0)
    if name == "hot":
        assert np.allclose(t, p) and abs(np.sort(p)[-4:].sum() - 0.7) < 1e-14
    if name in ("repeat", "cycle"):
        assert np.allclose(t.max(axis=1), 0.75 + 0.25 / 16)


def tape(graphs, design, validate, check=False):
    initial, kernel = world(design)
    logs = triplets(design, kernel)
    events = rng_for("overlap-events", *design)
    timing = rng_for("overlap-counts", *design)
    rng = rng_for("overlap-slot", *design)
    coins = rng_for("overlap-episode", *design)
    if check:
        check_kernel(initial, kernel, design[2])
    current = events.choice(initial)
    scores = np.zeros((2, len(SCORING), len(RULES))) if validate else np.zeros((2, 2))
    hits = np.zeros(7)
    error = 0.0
    for j in range(16):
        train, hidden = logs[current]
        priority = sorted(set(train), key=lambda y: (-train.count(y), train.index(y)))
        budget = timing.randrange(24, 73)
        if check:
            assert priority == [k for k, _ in Counter(train).most_common()]
        pairs = [[mask(c, keys, budget, check) for keys in ([], priority)] for c in graphs]
        # Only now draw the next event, with a random stream separate from both logs.
        target = events.choice(kernel[current])
        if validate:
            slot = rng.randrange(3)
            used, unseen = rng.sample(train, 3), rng.sample(hidden, 3)
            starts = [used[slot] if slot < k else unseen[slot] for k in range(4)]
            starts.extend([target, rng.randrange(32, 48)])
            hits += [len(priority), *(s in priority for s in starts)]
            shared = []
        for g, (c, masks) in enumerate(zip(graphs, pairs, strict=True)):
            v = np.stack([c.ev.values(m) for m in masks])
            if check and j in (2, 8):
                from report_records import independent

                error = max(error, independent(c, 0, budget, masks[0]))
                stop = np.array([masks[1] >> s & 1 for s in range(48)])
                w = np.zeros(48)
                for _ in range(400):
                    w = np.where(stop, c.m.safe, c.m.reward + c.ev.oracle.trans @ w)
                error = max(error, np.max(abs(w[32:] - v[1])))
                assert error < 1e-11
            if not validate:
                scores[g] += v[:, target - 32]
                continue
            if masks[0] == masks[1]:
                continue
            d = v[1] - v[0]
            expected = d[np.array(kernel[current]) - 32].mean()
            obs = {s: rollout(c, s, masks, shared, coins) for s in dict.fromkeys(starts)}
            scores[g, 0, :6] += [obs[s][1] - obs[s][0] for s in starts]
            scores[g, 1, :6] += d[np.array(starts) - 32]
            left = d[np.array(hidden) - 32].mean()
            right = d[np.array(train) - 32].mean()
            line = np.linspace(left, right, 4)
            if check:
                import itertools

                for k in range(4):
                    subset = [
                        d[np.array(a + b) - 32].mean()
                        for a in itertools.combinations(train, k)
                        for b in itertools.combinations(hidden, 3 - k)
                    ]
                    assert abs(line[k] - np.mean(subset)) < 1e-13
            scores[g, 2, :6] += [*line, d[target - 32], d.mean()]
            scores[g, :, 6] += expected
        current = target
    return scores, hits / 16, error


def validation(i, check=False):
    rng = rng_for("overlap-design", i)
    f = rng.randrange(2)
    contexts = graph_setup(i, f)
    a = tape(contexts, (i, f, "iid", 0), True, check)
    b = (
        tape(contexts, (i, f, rng.choice(("repeat", "cycle")), 0), True, check)
        if rng.random() < 2 / 3
        else a
    )
    c = tape(contexts, (i, f, "hot", 0), True, check)
    return np.stack((a[0], b[0], c[0])), np.stack((a[1], b[1], c[1])), max(a[2], b[2], c[2])


def deployment(i, check=False):
    data = np.zeros((4, 2, 2))
    error = 0.0
    for f in range(2):
        graphs = graph_setup(i, f)
        for k, stream in enumerate(PROCESSES):
            for rep in range(16):
                x, _, e = tape(graphs, (i, f, stream, rep), False, check and rep == 0)
                data[k] += x
                error = max(error, e)
    data /= 32
    return np.stack((data[0], data[:3].mean(axis=0), data[3])), error


def choices():
    path = STAGE / "overlap_choices.npz"
    assert file_hash(path) == (STAGE / "overlap_choices.sha256").read_text().strip()
    return path


def load(test):
    first, n, parts, name = (
        (TEST, HOLDOUT, TEST_PARTS, "test") if test else (START, PANELS * WIDTH, VAL_PARTS, "panel")
    )
    data, aux = [], []
    for k in range(parts):
        with np.load(STAGE / f"overlap_{name}_{k:02d}.npz") as z:
            assert np.array_equal(z["ids"], first + k * (n // parts) + np.arange(n // parts))
            assert z["error"] < 1e-11 and np.isfinite(z["data"]).all()
            data.append(z["data"])
            if test:
                assert str(z["token"]) == file_hash(choices())
            else:
                aux.append(z["hits"])
    return np.concatenate(data) if test else (np.concatenate(data), np.concatenate(aux))


def main(mode):
    start = perf_counter()
    if mode == "pilot":
        a = [validation(i, True) for i in range(PILOT, PILOT + 12)]
        b = deployment(PILOT + 20, True)
        row = dict(
            validation=len(a),
            test=1,
            max_error=max([v[2] for v in a] + [b[1]]),
            seconds=perf_counter() - start,
        )
        save_csv(STAGE / "overlap_pilot.csv", [row])
        print(row)
        return
    if mode == "freeze":
        scores, hits = load(False)
        picks = scores > 1e-11
        path = STAGE / "overlap_choices.npz"
        assert not path.exists() and not list(STAGE.glob("overlap_test*"))
        np.savez_compressed(path, scores=scores, hits=hits, picked=picks)
        (STAGE / "overlap_choices.sha256").write_text(file_hash(path) + "\n")
        print("Frozen", picks.size, "choices", file_hash(path))
        return
    if mode == "panel":
        ids = START + TASK * (PANELS * WIDTH // VAL_PARTS) + np.arange(PANELS * WIDTH // VAL_PARTS)
        assert 0 <= TASK < VAL_PARTS and len(ids) % WIDTH == 0
        x, hits, errors = zip(*(validation(int(i), j == 0) for j, i in enumerate(ids)))
        data = np.stack(x).reshape(-1, WIDTH, *x[0].shape).mean(axis=1)
        extra = dict(hits=np.stack(hits).reshape(-1, WIDTH, *hits[0].shape).mean(axis=1))
    else:
        assert mode == "test" and 0 <= TASK < TEST_PARTS
        ids = TEST + TASK * (HOLDOUT // TEST_PARTS) + np.arange(HOLDOUT // TEST_PARTS)
        token = file_hash(choices())
        x, errors = zip(*(deployment(int(i), j == 0) for j, i in enumerate(ids)))
        data, extra = np.stack(x), dict(token=token)
    path = STAGE / f"overlap_{mode}_{TASK:02d}.npz"
    assert not path.exists() and np.isfinite(data).all()
    np.savez_compressed(path, ids=ids, data=data, error=max(errors), **extra)
    print(path.name, ids[0], ids[-1], "max error", max(errors), "seconds", perf_counter() - start)


if __name__ == "__main__":
    pin()
    main(sys.argv[1])
