"""Estimate how partial overlap changes selection between two fixed schedulers."""

import sys
from itertools import product

import numpy as np

import report_overlap as multi
from replay_core import STAGE, pin, save_csv
from report_record_results import GRAPHS, graph
from report_stats import add, compare_outputs, distribution, primary, samples, summary


def analyze(scores, picked, hits, test):
    assert np.array_equal(picked, scores > 1e-11)
    x = scores[..., 2, :]
    for k in (1, 2):
        assert np.max(abs((3 - k) * x[..., 0] + k * x[..., 3] - 3 * x[..., k])) < 1e-11
    rng = np.random.default_rng(688654)
    wp = distribution(len(scores), rng)
    wl = distribution(len(test), rng)
    val, prob = samples(scores, wp), samples(picked.astype(float), wp)
    matches, target = samples(hits, wp), samples(test, wl)
    effects, totals, tests, match = [], [], [], []
    for i, demand in enumerate(multi.DEMAND):
        gap = target[:, i, :, 0]
        advantage = target[:, i, :, 1] - gap
        for j, item in enumerate(("distinct", *multi.RULES[:-1])):
            match.append(dict(demand=demand, measure=item, **summary(matches[:, i, j])))
        for m, g in product(range(3), range(3)):
            meta = dict(demand=demand, scoring=multi.SCORING[m], graph=GRAPHS[g])
            y, q = val[:, i, :, m], prob[:, i, :, m]
            for r, name in enumerate(multi.RULES):
                s, f = y[:, :, r], q[:, :, r]
                row = dict(**meta, rule=name)
                for label, v in (
                    ("score", s),
                    ("select", f),
                    ("gap", gap),
                    ("advantage", advantage),
                    ("return", gap + f * advantage),
                    ("optimism", s - advantage),
                    ("kernel_error", s - y[:, :, 6]),
                    ("regret", np.maximum(advantage, 0) - f * advantage),
                ):
                    add(row, label, graph(v, g))
                totals.append(row)
                if r == 0:
                    continue
                ds = graph(s - y[:, :, 0], g)
                dq = q[:, :, 0] - f
                gain = graph(dq * advantage, g)
                row = dict(**meta, control=name, **summary(gain))
                add(row, "selection", graph(dq, g))
                add(row, "extra_score", ds)
                effects.append(row)
                if (m, g, r) == (0, 2, 3):
                    tests.append(
                        primary(dict(**meta, outcome="full_minus_zero_score"), ds, "positive", 6)
                    )
                    direction = ("positive", "negative", "either")[i]
                    tests.append(
                        primary(dict(**meta, outcome="zero_minus_full_return"), gain, direction, 6)
                    )
    assert len(tests) == 6
    return dict(primary=tests, rules=totals, effects=effects, matching=match)


def main(verify):
    with np.load(multi.choices()) as z:
        scores, hits = multi.load(False)
        assert np.array_equal(z["scores"], scores) and np.array_equal(z["hits"], hits)
        test = multi.load(True)
        tables = analyze(scores, z["picked"], hits, test)
    target = STAGE / "overlap_return.npz"
    np.savez_compressed(target, ids=np.arange(multi.TEST, multi.TEST + multi.HOLDOUT), data=test)
    files = [target.name, "overlap_choices.npz", "overlap_choices.sha256"]
    for name, rows in tables.items():
        path = STAGE / f"overlap_{name}.csv"
        save_csv(path, rows)
        files.append(path.name)
    print(
        "Overlap tests",
        [(r["demand"], r["outcome"], r["mean"], r["passed"]) for r in tables["primary"]],
    )
    if verify:
        for key, count in (("panel", multi.VAL_PARTS), ("test", multi.TEST_PARTS)):
            files.extend(f"overlap_{key}_{i:02d}.npz" for i in range(count))
        compare_outputs("overlap", files)


if __name__ == "__main__":
    pin()
    main(sys.argv[1] == "verify")
