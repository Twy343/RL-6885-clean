"""Experiment F. Transfer request order only from anonymous UCI category sequences."""

import sys
from time import perf_counter

import numpy as np

from replay_core import STAGE, TASK, file_hash, pin, rng_for, save_csv
from replay_graph import graph_setup, paths
from report_records import independent
from report_trace import rows

START = 7800000
PANELS, WIDTH, HOLDOUT, REPS, PARTS = 32, 32, 520, 4, 8
ORDERS = ("observed", "shuffled")
RULES = ("copy", "other", "chronological", "uniform", "full")


def cases():
    users = [x[:64] for x in rows() if len(x) >= 64]
    assert len(users) == PANELS * WIDTH + HOLDOUT and all(max(x) < 16 for x in users)
    rng_for("traffic-split").shuffle(users)
    return users


def policy_table(c, check):
    seq = paths(c)
    assert np.all(seq[:, :33] == seq[0, :33]) and np.all(seq[:, 48:] == seq[0, 48:])
    base = np.stack([c.ev.values(m) for m in seq[0, 24:73]])
    margins = np.zeros((17, 16))
    worst = 0.0
    for k in range(1, 17):
        vals = np.stack([c.ev.values(m) for m in seq[k, 33:48]])
        margins[k] = (vals - base[9:24]).sum(axis=0) / 49
        if check:
            all_values = np.stack([c.ev.values(m) for m in seq[k, 24:73]])
            diff = np.max(abs(all_values.mean(axis=0) - base.mean(axis=0) - margins[k]))
            assert diff < 1e-12
            worst = max(worst, diff, independent(c, 31 + k, 32 + k, int(seq[k, 32 + k])))
    return base.mean(axis=0), margins, max(worst, c.ev.error)


def label_weights(events, validate):
    """Return indices refer to categories, before the random bijection to entrances."""
    events = list(events)
    weights = np.zeros((len(RULES), 17, 16))
    hits = np.zeros(6)
    for j in range(48, 64):
        h = events[:j]
        pool = [y for x, y in zip(h, h[1:]) if x == h[-1]]
        n = len(pool)
        k = 1 + pool[-1] if n else 0
        weights[2, k, events[j]] += 1
        hits[:3] += [n > 0, n >= 2, k == events[j] + 1]
        if not validate:
            continue
        weights[3, k, :] += 1 / 16
        counts = np.bincount(pool, minlength=16)
        weights[4, k, :] += counts / n if n else 1 / 16
        if n < 2:
            weights[:2, k, :] += 1 / 16
            hits[3:5] += bool(k) / 16
        else:
            for r, y in enumerate(pool[-1:-3:-1]):
                retained = counts.copy()
                retained[y] -= 1
                assert retained.min() >= 0 and retained.sum() == n - 1
                weights[r, k, :] += retained / (n - 1)
                hits[3 + r] += retained[k - 1] / (n - 1)
            hits[5] += pool[-1] != pool[-2]
    assert abs(weights[2].sum() - 16) < 1e-12
    if validate:
        assert np.max(abs(weights.sum(axis=(1, 2)) - 16)) < 1e-12
    return weights, hits / 16


def user(j, events, validate, check):
    scrambled = rng_for("traffic-scramble", j).sample(list(events), 64)
    assert sorted(scrambled) == sorted(events)
    laws, hits = zip(*(label_weights(stream, validate) for stream in (events, scrambled)))
    weights = np.stack(laws)
    outcomes = np.zeros((2, 2, 1 + len(RULES)))
    worst = 0.0
    for r in range(REPS):
        # Two old sample sizes per user. The same map serves both graphs and timelines.
        i = START + REPS * j + r
        mapping = np.array(rng_for("traffic-categories", i).sample(range(16), 16))
        graphs = graph_setup(i, 0)
        for g, c in enumerate(graphs):
            gap, adv, err = policy_table(c, check and r == 0)
            worst = max(worst, err)
            margins = adv[np.r_[0, mapping + 1]][:, mapping]
            outcomes[:, g, 0] += weights[:, 2].sum(axis=1) @ gap[mapping]
            outcomes[:, g, 1:] += np.einsum("tijk,jk->ti", weights, margins)
            if check:
                for t, seq in enumerate((events, scrambled)):
                    history = [mapping[x] for x in seq]
                    direct = 0.0
                    for end in range(48, 64):
                        k = next(
                            (
                                history[pos + 1] + 1
                                for pos in range(end - 2, -1, -1)
                                if history[pos] == history[end - 1]
                            ),
                            0,
                        )
                        direct += adv[k, history[end]]
                    assert abs(direct - np.sum(weights[t, 2] * margins)) < 1e-12
    out = outcomes / REPS
    assert worst < 1e-10
    # In test files keep only the gap value and chronological advantage.
    return out if validate else out[..., [0, 3]], np.stack(hits), worst


def choice_hash():
    path = STAGE / "traffic_choices.npz"
    assert file_hash(path) == (STAGE / "traffic_choices.sha256").read_text().strip()
    return file_hash(path)


def load(test):
    n, offset, key = (HOLDOUT, PANELS * WIDTH, "test") if test else (PANELS * WIDTH, 0, "panel")
    chunks, hits = [], []
    for t in range(PARTS):
        with np.load(STAGE / f"traffic_{key}_{t:02d}.npz") as z:
            assert np.array_equal(z["ids"], offset + t * (n // PARTS) + np.arange(n // PARTS))
            assert z["error"] < 1e-10
            if test:
                assert str(z["token"]) == choice_hash()
            chunks.append(z["data"])
            hits.append(z["hits"])
    v = np.concatenate(chunks)
    assert np.isfinite(v).all()
    return v, np.concatenate(hits)


def choices():
    val, hits = load(False)
    scores = val[..., 1:].reshape(PANELS, WIDTH, 2, 2, len(RULES)).mean(axis=1)
    matches = hits.reshape(PANELS, WIDTH, 2, 6).mean(axis=1)
    return dict(scores=scores, picked=scores > 1e-11, hits=matches)


def main(mode):
    start = perf_counter()
    if mode == "pilot":
        rng = rng_for("traffic-pilot")
        # Negative offsets produce layout IDs 7799900 through 7799915.
        checks = [
            user(j, bytes(rng.randrange(16) for _ in range(64)), True, True)
            for j in range(-25, -21)
        ]
        row = dict(
            layouts=4 * REPS, max_error=max(x[2] for x in checks), seconds=perf_counter() - start
        )
        save_csv(STAGE / "traffic_pilot.csv", [row])
        print(row)
        return
    if mode == "freeze":
        z = choices()
        path = STAGE / "traffic_choices.npz"
        assert not path.exists() and not list(STAGE.glob("traffic_test*"))
        np.savez_compressed(path, **z)
        (STAGE / "traffic_choices.sha256").write_text(file_hash(path) + "\n")
        print("Frozen", z["picked"].size, "choices", choice_hash())
        return
    assert mode in ("panel", "test") and 0 <= TASK < PARTS
    test = mode == "test"
    n, first = (HOLDOUT, PANELS * WIDTH) if test else (PANELS * WIDTH, 0)
    extra = dict(token=choice_hash()) if test else {}
    users = cases()
    ids = first + TASK * (n // PARTS) + np.arange(n // PARTS)
    data, hits, errors = zip(*(user(int(j), users[j], not test, k == 0) for k, j in enumerate(ids)))
    path = STAGE / f"traffic_{mode}_{TASK:02d}.npz"
    assert not path.exists()
    np.savez_compressed(
        path, ids=ids, data=np.stack(data), hits=np.stack(hits), error=max(errors), **extra
    )
    print(path.name, ids[0], ids[-1], "max error", max(errors), "seconds", perf_counter() - start)


if __name__ == "__main__":
    pin()
    main(sys.argv[1])
