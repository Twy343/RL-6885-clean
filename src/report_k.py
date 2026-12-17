"""Fresh nested panel-size experiment using the frozen I decision rules and simulator."""

import sys
from time import perf_counter

import numpy as np

import report_bench as bench
import report_i as schedules
from replay_core import STAGE, TASK, file_hash, pin, rng_for, save_csv
from replay_graph import rollout
from replay_model import GAMMA
from report_bench import BLOCKS, EPS, events

# The shared benchmark calls prepare() on this module for each validation task.
prepare = schedules.prepare

NAME = "k"
START, TEST, PILOT = 8600000, 8700000, 8599900
WIDTH, PARTS, HOLDOUT, TEST_PARTS = 256, 16, 1024, 16
SIZES = (16, 64, 256)
PAIRS = ("original", "evb", "pass")
LOW, HIGH = np.asarray([schedules.PAIRS[k] for k in PAIRS]).T
RULES = ("full", "exclude", "chronological")
MODES = ("value", "episode")
assert RULES == schedules.RULES[:3]


def one_path(c, s, code, coins):
    """Evaluate one policy on the recorded tape without the parallel rollout routine."""
    total, weight, depth = 0.0, 1.0, 0
    while not (code >> s & 1):
        total += weight * c.m.reward[s]
        x = coins[depth]
        depth += 1
        cumulative = 0.0
        for dest, w in c.m.edges[s]:
            cumulative += w / GAMMA
            if x < cumulative:
                s = dest
                break
        else:
            return total
        weight *= GAMMA
    return total + weight * c.m.safe[s]


def validate(ctx, design, check):
    # Axes per task are graph, scoring mode, validation rule and candidate pair.
    out = np.zeros((2, 2, 3, 3))
    labels, draws = (rng_for("k-" + tag, *design) for tag in ("labels", "coins"))
    for n, pool, target, _ in events(design, check):
        key = pool[-1] if pool else 0
        fallback, u = labels.randrange(32, 48), labels.random()
        sources = (pool, pool[:-1], (target,))
        starts = [p[int(u * len(p))] if p else fallback for p in sources]
        tape = []
        if not key:
            # No history means identical policies within each pair at every start.
            if check:
                for plan in ctx:
                    codes = np.asarray(plan.policies(n, key))
                    assert np.array_equal(codes[LOW], codes[HIGH])
            continue
        weights = np.stack(
            [
                np.bincount(np.array(p) - 32, minlength=16) / len(p) if p else np.full(16, 1 / 16)
                for p in sources
            ]
        )
        for g, plan in enumerate(ctx):
            v = plan.values(n, key)
            out[g, 0] += weights @ (v[HIGH] - v[LOW]).T
            codes = plan.policies(n, key)
            masks = [codes[k] for k in (*LOW, *HIGH)]
            cache = {}
            for j, s in enumerate(starts):
                if s not in cache:
                    x = np.asarray(rollout(plan.c, s, masks, tape, draws))
                    if check:
                        alt = [one_path(plan.c, s, m, tape) for m in masks]
                        assert np.max(abs(x - alt)) < 1e-12
                    cache[s] = x[3:] - x[:3]
                out[g, 1, j] += cache[s]
    if check:
        ref = schedules.validate(ctx, design, True)[:, :3]
        assert np.max(abs(out[:, 0] - (ref[..., HIGH] - ref[..., LOW]))) < 1e-12
    return out


def validate_task(i, check):
    return bench.validation(sys.modules[__name__], i, check)


def deploy_task(i, check):
    return bench.deployment(schedules, i, check)


def choose(values):
    assert values.shape == (BLOCKS * WIDTH, 3, 2, 2, 3, 3)
    pieces = [values.reshape(BLOCKS, WIDTH // n, n, *values.shape[1:]).mean(2) for n in SIZES]
    small = pieces[0]
    grouped = np.concatenate(
        [small.reshape(BLOCKS, WIDTH // n, n // 16, *small.shape[2:]).mean(2) for n in SIZES],
        axis=1,
    )
    s = np.concatenate(pieces, axis=1)
    assert np.max(abs(s - grouped)) < 1e-12
    assert np.array_equal(grouped > EPS, s > EPS)
    assert np.array_equal(abs(grouped) <= EPS, abs(s) <= EPS)
    return dict(small=small, picked=s > EPS, ties=abs(s) <= EPS)


def token():
    return bench.frozen(sys.modules[__name__])


def batches(test):
    return ("test", TEST, HOLDOUT, TEST_PARTS) if test else ("panel", START, WIDTH * BLOCKS, PARTS)


def load(test):
    key, start, total, parts = batches(test)
    digest = token() if test else None
    result = []
    for j in range(parts):
        with np.load(STAGE / f"k_{key}_{j:02d}.npz") as z:
            ids = start + j * (total // parts) + np.arange(total // parts)
            assert np.array_equal(z["ids"], ids)
            assert z["error"] < 1e-10 and np.isfinite(z["data"]).all()
            if test:
                assert str(z["token"]) == digest
            result.append(z["data"])
    return np.concatenate(result)


def run(mode):
    pin()
    then = perf_counter()
    if mode == "pilot":
        x = [validate_task(PILOT + j, j < 3) for j in range(12)]
        mid = perf_counter()
        y, error = deploy_task(PILOT + 40, True)
        assert y.shape == (3, 2, 8) and x[0][0].shape == (3, 2, 2, 3, 3)
        assert np.isfinite(y).all() and all(np.isfinite(a).all() for a, _ in x)
        row = dict(
            validation=len(x),
            test=1,
            max_solve_error=max(error, *(e for _, e in x)),
            validation_seconds=mid - then,
            test_seconds=perf_counter() - mid,
        )
        assert row["max_solve_error"] < 1e-10
        save_csv(STAGE / "k_pilot.csv", [row])
        print(row)
        return
    if mode == "freeze":
        path = STAGE / "k_choices.npz"
        assert not path.exists() and not list(STAGE.glob("k_test*"))
        choices = choose(load(False))
        np.savez_compressed(path, **choices)
        path.with_suffix(".sha256").write_text(file_hash(path) + "\n")
        print("Frozen", choices["picked"].size, "choices", token())
        return
    assert mode in ("panel", "test")
    test = mode == "test"
    key, start, total, parts = batches(test)
    assert 0 <= TASK < parts and total % parts == 0
    extra = dict(token=token()) if test else {}
    path = STAGE / f"k_{key}_{TASK:02d}.npz"
    assert not path.exists()
    fn = deploy_task if test else validate_task
    ids = start + TASK * (total // parts) + np.arange(total // parts)
    data, err = zip(*(fn(int(i), j == 0) for j, i in enumerate(ids)))
    assert max(err) < 1e-10 and np.isfinite(data).all()
    np.savez_compressed(path, ids=ids, data=np.stack(data), error=max(err), **extra)
    print(path.name, ids[0], ids[-1], "max solve error", max(err), "seconds", perf_counter() - then)


if __name__ == "__main__":
    run(sys.argv[1])
