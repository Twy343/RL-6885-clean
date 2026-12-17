"""Prospective tests of the nine percent retention prediction and nested panel effects."""

import sys
from itertools import product

import numpy as np

import report_size as size
from replay_core import STAGE, pin, save_csv
from report_record_results import GRAPHS, graph
from report_stats import add, compare_outputs, distribution, primary, samples, summary


def analyze(data, test):
    rng = np.random.default_rng(688655)
    wp = distribution(size.BLOCKS, rng)
    wl = distribution(size.HOLDOUT, rng)
    y, q, tie = (samples(data[k], wp) for k in ("scores", "picked", "ties"))
    v = samples(test, wl)
    gap, delta = v[:, :, 0], v[:, :, 1] - v[:, :, 0]
    tests, scores, cross, rates, changes = [], [], [], [], []
    for m, g in product(range(2), range(3)):
        meta = dict(scoring=size.METHODS[m], graph=GRAPHS[g])
        left, right = (graph(y[:, :, m, j], g) for j in (0, 3))
        valid = (left < 0) & (right > 0)
        row = dict(**meta, rising=valid[3:].mean(), estimate="", lo="", hi="")
        if valid[0] and row["rising"] >= 0.975:
            keep = valid[3:]
            x = -left[3:][keep] / (right[3:][keep] - left[3:][keep])
            lo, hi = np.quantile(x, [0.025, 0.975])
            row.update(estimate=-left[0] / (right[0] - left[0]), lo=lo, hi=hi)
        cross.append(row)
        if m == 0 and g < 2:
            tests.append(
                primary(
                    dict(**meta, outcome="nine_score"),
                    graph(y[:, :, m, 1], g),
                    "positive" if g == 0 else "negative",
                    6,
                )
            )
            tests.append(
                primary(dict(**meta, outcome="forecast_minus_gap"), graph(delta, g), "negative", 6)
            )
        for r, name in enumerate(size.RULES):
            spec = dict(**meta, rule=name)
            row = dict(**spec, **summary(graph(y[:, :, m, r], g)))
            add(row, "truth", graph(delta, g))
            add(row, "gap", graph(gap, g))
            scores.append(row)
            for j, width in enumerate(size.SIZES):
                prob = q[:, :, m, r, j]
                t = tie[:, :, m, r, j]
                row = dict(**spec, width=width)
                for key, x in (
                    ("select", prob),
                    ("tie", t),
                    ("gain", prob * delta),
                    ("return", gap + prob * delta),
                    ("fair_gain", (prob + t / 2) * delta),
                ):
                    add(row, key, graph(x, g))
                rates.append(row)
            diff = q[:, :, m, r, 3] - q[:, :, m, r, 1]
            dt = tie[:, :, m, r, 3] - tie[:, :, m, r, 1]
            gain = graph(diff * delta, g)
            row = dict(**spec, **summary(gain))
            add(row, "selection", graph(diff, g))
            add(row, "fair", graph((diff + dt / 2) * delta, g))
            changes.append(row)
            if m == 0 and g == 2 and r in (0, 2):
                tests.append(
                    primary(
                        dict(**meta, outcome=name + "_256_minus_16"),
                        gain,
                        "positive" if r == 0 else "negative",
                        6,
                    )
                )
    assert len(tests) == 6
    return dict(primary=tests, scores=scores, crossings=cross, rates=rates, changes=changes)


def main(verify):
    size.path_hash()
    data = size.selections()
    with np.load(STAGE / "size_choices.npz") as z:
        assert all(np.array_equal(x, z[key]) for key, x in data.items())
    test = size.load(True)
    np.savez_compressed(
        STAGE / "size_return.npz", ids=np.arange(size.TEST, size.TEST + size.HOLDOUT), data=test
    )
    files = ["size_choices.npz", "size_choices.sha256", "size_return.npz"]
    for name, rows in analyze(data, test).items():
        path = STAGE / f"size_{name}.csv"
        save_csv(path, rows)
        files.append(path.name)
        if name == "primary":
            print("Size tests", [(r["graph"], r["outcome"], r["mean"], r["passed"]) for r in rows])
    if verify:
        for key, count in (("panel", size.VAL_PARTS), ("test", size.TEST_PARTS)):
            files.extend(f"size_{key}_{i:02d}.npz" for i in range(count))
        compare_outputs("size", files)


if __name__ == "__main__":
    pin()
    main(sys.argv[1] == "verify")
