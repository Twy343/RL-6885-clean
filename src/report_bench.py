"""Shared disjoint tasks and frozen, graph-specific panel choices for H and I."""

import sys
from time import perf_counter

import numpy as np

from replay_core import STAGE, TASK, file_hash, pin, rng_for, save_csv
from replay_graph import graph_setup
from report_overlap import PROCESSES, check_kernel, world

BLOCKS, HOLDOUT, TEST_PARTS = 128, 256, 8
EPS = 1e-11


def events(design, check=False):
    prior, kernel = world(design)
    if check:
        check_kernel(prior, kernel, design[2])
    tape = rng_for("comparison-events", *design)
    cut = rng_for("comparison-cut", *design)
    h = [tape.choice(prior)]
    while len(h) < 48:
        h.append(tape.choice(kernel[h[-1]]))
    log = {a: [] for a in range(32, 48)}
    for a, b in zip(h, h[1:]):
        log[a].append(b)
    for j in range(16):
        curr = h[-1]
        pool = tuple(log[curr])
        if check:
            assert len(h) == 48 + j and pool == tuple(b for a, b in zip(h, h[1:]) if a == curr)
        n = cut.randrange(24, 73)
        target = tape.choice(kernel[curr])
        yield n, pool, target, kernel[curr]
        h.append(target)
        log[curr].append(target)


def validation(spec, i, check):
    rng = rng_for("comparison-design", i)
    f = rng.randrange(2)
    graphs = graph_setup(i, f)
    ctx = spec.prepare(graphs, i, f, True, check)
    a = spec.validate(ctx, (i, f, "iid", 0), check)
    b = (
        spec.validate(ctx, (i, f, rng.choice(("repeat", "cycle")), 0), check)
        if rng.random() < 2 / 3
        else a
    )
    c = spec.validate(ctx, (i, f, "hot", 0), check)
    return np.stack([a, b, c]), max(g.ev.error for g in graphs)


def deployment(spec, i, check):
    out = np.zeros((4, 2, len(spec.ARMS)))
    err = 0.0
    for f in range(2):
        graphs = graph_setup(i, f)
        ctx = spec.prepare(graphs, i, f, False, check)
        for j, kind in enumerate(PROCESSES):
            for rep in range(16):
                out[j] += spec.deploy(ctx, (i, f, kind, rep), check and rep == 0)
        err = max(err, *(g.ev.error for g in graphs))
    out /= 32
    return np.stack([out[0], out[:3].mean(axis=0), out[3]]), err


def frozen(spec):
    fn = STAGE / (spec.NAME + "_choices.npz")
    digest = file_hash(fn)
    assert digest == fn.with_suffix(".sha256").read_text().strip()
    return digest


def load(spec, test):
    n, start, parts, key = (
        (HOLDOUT, spec.TEST, TEST_PARTS, "test")
        if test
        else (BLOCKS * spec.WIDTH, spec.START, spec.PARTS, "panel")
    )
    batch = n // parts
    assert n == batch * parts
    rows = []
    for j in range(parts):
        with np.load(STAGE / f"{spec.NAME}_{key}_{j:02d}.npz") as z:
            assert np.array_equal(z["ids"], start + j * batch + np.arange(batch))
            assert z["error"] < 1e-10 and np.isfinite(z["data"]).all()
            if test:
                assert str(z["token"]) == frozen(spec)
            rows.append(z["data"])
    return np.concatenate(rows)


def main(spec):
    pin()
    mode = sys.argv[1]
    start = perf_counter()
    name = spec.NAME
    if mode == "pilot":
        scores = [validation(spec, spec.PILOT + j, j < 3) for j in range(12)]
        middle = perf_counter()
        held = deployment(spec, spec.PILOT + 40, True)
        row = dict(
            validation=len(scores),
            test=1,
            max_solve_error=max(x[1] for x in scores + [held]),
            validation_seconds=middle - start,
            test_seconds=perf_counter() - middle,
        )
        assert row["max_solve_error"] < 1e-10
        save_csv(STAGE / (name + "_pilot.csv"), [row])
        print(row, "dimensions", scores[0][0].shape, held[0].shape)
        return
    if mode == "freeze":
        path = STAGE / (name + "_choices.npz")
        assert not path.exists() and not list(STAGE.glob(name + "_test*"))
        z = spec.choose(load(spec, False))
        np.savez_compressed(path, **z)
        path.with_suffix(".sha256").write_text(file_hash(path) + "\n")
        print("Frozen", z["picked"].size, "choices", frozen(spec))
        return
    if mode == "panel":
        n = BLOCKS * spec.WIDTH // spec.PARTS
        assert 0 <= TASK < spec.PARTS
        first, fn, extra = spec.START, validation, {}
    else:
        assert mode == "test" and 0 <= TASK < TEST_PARTS
        first, n, fn = spec.TEST, HOLDOUT // TEST_PARTS, deployment
        extra = dict(token=frozen(spec))
    path = STAGE / f"{name}_{mode}_{TASK:02d}.npz"
    assert not path.exists()
    ids = first + TASK * n + np.arange(n)
    data, errors = zip(*(fn(spec, int(i), j == 0) for j, i in enumerate(ids)))
    assert max(errors) < 1e-10 and np.isfinite(data).all()
    np.savez_compressed(path, data=np.stack(data), ids=ids, error=max(errors), **extra)
    print(
        path.name,
        ids[0],
        ids[-1],
        "max solve error",
        max(errors),
        "seconds",
        perf_counter() - start,
    )
