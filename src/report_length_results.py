"""Prospective score extrapolation and effects of increasing the number of tasks."""

import sys
from itertools import product

import numpy as np

import report_length as length
from replay_core import STAGE, pin, save_csv
from report_length_model import HISTORY, laws
from report_record_results import GRAPHS, graph
from report_stats import add, compare_outputs, distribution, primary, samples, summary


def analyze(z, test):
    assert np.array_equal(z["scores"] > 1e-11, z["picked"][:, -1])
    assert not np.any(z["ties"] & z["picked"])
    rng = np.random.default_rng(688657)
    wp = distribution(length.BLOCKS, rng)
    wl = distribution(length.HOLDOUT, rng)
    y = samples(z["scores"], wp)
    hits = samples(z["hits"], wp)
    v = samples(test, wl)

    def by_size(data):
        return samples(np.stack([data[:, :16].mean(axis=1), data[:, -1]], axis=-1), wp)

    prob, ties = by_size(z["picked"]), by_size(z["ties"])
    scores, changes, rules, checks, tests = [], [], [], [], []
    law = laws()
    for i, h in enumerate(HISTORY):
        u, m = law[h]
        for j, name in enumerate(
            (
                "support",
                "integrated_match",
                "chronological_match",
                "sampled_match",
                "record_probability",
            )
        ):
            checks.append(
                dict(
                    history=h, metric=name, model=(u, m, u / 16, m, "")[j], **summary(hits[:, i, j])
                )
            )
        gap, advantage = v[:, i, :, 0], v[:, i, :, 1]
        for method, g, rule in product(range(2), range(3), range(3)):
            key = dict(
                history=h, scoring=length.METHODS[method], graph=GRAPHS[g], rule=length.RULES[rule]
            )
            score = graph(y[:, i, :, method, rule], g)
            row = dict(**key, **summary(score))
            add(row, "advantage", graph(advantage, g))
            add(row, "gap", graph(gap, g))
            add(row, "optimism", score - graph(advantage, g))
            scores.append(row)
            if rule == 0 and method == 0 and g < 2 and i > 0:
                tests.append(
                    primary(
                        dict(**key, outcome="score"),
                        score,
                        "positive" if (i, g) == (1, 0) else "negative",
                        6,
                    )
                )
            q = prob[:, i, :, method, rule]
            t = ties[:, i, :, method, rule]
            for j, n in enumerate(length.SIZES):
                row = dict(**key, width=n)
                for label, data in (
                    ("select", q[:, :, j]),
                    ("tie", t[:, :, j]),
                    ("gain", q[:, :, j] * advantage),
                    ("return", gap + q[:, :, j] * advantage),
                ):
                    add(row, label, graph(data, g))
                rules.append(row)
            ds = q[:, :, 1] - q[:, :, 0]
            dt = t[:, :, 1] - t[:, :, 0]
            gain = graph(ds * advantage, g)
            row = dict(**key, **summary(gain))
            add(row, "selection", graph(ds, g))
            add(row, "fair", graph((ds + dt / 2) * advantage, g))
            changes.append(row)
            if rule == 0 and method == 1 and g == 2 and i != 1:
                tests.append(
                    primary(
                        dict(**key, outcome="return_256_minus_16"),
                        gain,
                        "negative" if i == 0 else "positive",
                        6,
                    )
                )
    assert len(tests) == 6
    return dict(primary=tests, scores=scores, rules=rules, changes=changes, matching=checks)


def main(verify):
    length.choice_hash()
    z = length.choices()
    with np.load(STAGE / "length_choices.npz") as saved:
        assert all(np.array_equal(x, saved[k]) for k, x in z.items())
    test, _ = length.load(True)
    np.savez_compressed(
        STAGE / "length_return.npz",
        data=test,
        ids=np.arange(length.TEST, length.TEST + length.HOLDOUT),
    )
    files = [
        "length_return.npz",
        "length_choices.npz",
        "length_choices.sha256",
        "length_roots.csv",
        "length_predictions.csv",
    ]
    for name, rows in analyze(z, test).items():
        path = STAGE / f"length_{name}.csv"
        save_csv(path, rows)
        files.append(path.name)
        if name == "primary":
            print("Length", [(r["history"], r["graph"], r["mean"], r["passed"]) for r in rows])
    if verify:
        for key, count in (("panel", length.VAL_PARTS), ("test", length.TEST_PARTS)):
            files.extend(f"length_{key}_{i:02d}.npz" for i in range(count))
        compare_outputs("length", files)


if __name__ == "__main__":
    pin()
    main(sys.argv[1] == "verify")
