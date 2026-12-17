"""Graph-specific selection followed by independent chronological evaluation."""

import sys
from itertools import product

import numpy as np

import report_records as record
from replay_core import STAGE, pin, save_csv
from report_stats import add, compare_outputs, distribution, primary, samples, summary

GRAPHS = ("away", "home", "pooled")


def graph(z, g):
    return z[:, g] if g < 2 else z.mean(axis=1)


def analyze(scores, picked, hits, test, seed=688651):
    assert np.array_equal(picked, scores > 1e-11)
    rng = np.random.default_rng(seed)
    wp = distribution(len(scores), rng)
    wl = distribution(len(test), rng)
    marginal = samples(scores, wp)
    select = samples(picked.astype(float), wp)
    match = samples(hits, wp)
    actual = samples(test, wl)
    tests, effects, rules, matches = [], [], [], []
    for d, k in product(range(2), range(3)):
        tag = dict(demand=record.DEMAND[d], predictor=record.PREDICTORS[k])
        h = match[:, d, k]
        for i, key in enumerate(
            ("supported", "eligible", "distinct", "expected_excess", *record.RULES)
        ):
            matches.append(dict(**tag, measure=key, **summary(h[:, i])))
        matches.append(dict(**tag, measure="observed_excess", **summary(h[:, 5] - h[:, 4])))
        gap = actual[:, d, :, 0]
        advantage = actual[:, d, :, k + 1] - gap
        for m, g in product(range(3), range(3)):
            meta = dict(**tag, scoring=record.SCORING[m], graph=GRAPHS[g])
            for r, name in enumerate(record.RULES):
                score = marginal[:, d, :, k, m, r]
                prob = select[:, d, :, k, m, r]
                value = gap + prob * advantage
                best = gap + np.maximum(advantage, 0)
                row = dict(**meta, rule=name)
                for key, z in (
                    ("score", score),
                    ("select", prob),
                    ("return", value),
                    ("gain", prob * advantage),
                    ("gap", gap),
                    ("advantage", advantage),
                    ("optimism", score - advantage),
                    ("regret", best - value),
                ):
                    add(row, key, graph(z, g))
                rules.append(row)
                if r == 0:
                    continue
                ds = marginal[:, d, :, k, m, 0] - score
                dq = select[:, d, :, k, m, 0] - prob
                effect = graph(dq * advantage, g)
                change = graph(ds, g)
                row = dict(**meta, control=name, **summary(effect))
                add(row, "selection", graph(dq, g))
                add(row, "score", change)
                effects.append(row)
                if (d, m, g, r) == (0, 0, 2, 1):
                    for label, v, direction in (
                        ("score", change, "negative"),
                        ("return", effect, "positive"),
                    ):
                        tests.append(primary(dict(**meta, outcome=label), v, direction, 6))
    assert len(tests) == 6
    return dict(primary=tests, effects=effects, rules=rules, matching=matches)


def main(verify):
    with np.load(record.verify_choices(STAGE)) as data:
        scores, hits = record.aggregate(STAGE, False)
        assert np.array_equal(data["scores"], scores) and np.array_equal(data["hits"], hits)
        test = record.aggregate(STAGE, True)
        tables = analyze(scores, data["picked"], hits, test)
    target = STAGE / "record_return.npz"
    np.savez_compressed(target, ids=np.arange(record.TEST, record.TEST + record.HOLDOUT), data=test)
    files = [target.name, "record_choices.npz", "record_choices.sha256"]
    for key, rows in tables.items():
        name = f"record_{key}.csv"
        save_csv(STAGE / name, rows)
        files.append(name)
    print(
        "Record tests",
        [(r["predictor"], r["outcome"], r["mean"], r["passed"]) for r in tables["primary"]],
    )
    if verify:
        for key, count in (("panel", record.VAL_PARTS), ("test", record.TEST_PARTS)):
            files.extend(f"record_{key}_{i:02d}.npz" for i in range(count))
        compare_outputs("record", files)


if __name__ == "__main__":
    pin()
    main(sys.argv[1] == "verify")
