"""Keep both graph variants and all four layout draws together for each user-day."""

import sys

import numpy as np

import report_traffic as traffic
from replay_core import STAGE, pin, save_csv
from report_record_results import GRAPHS, graph
from report_stats import add, compare_outputs, distribution, primary, samples, summary


def analyze(z, test, test_hits):
    rng = np.random.default_rng(688656)
    wp = distribution(traffic.PANELS, rng)
    wl = distribution(traffic.HOLDOUT, rng)
    val = samples(z["scores"], wp)
    prob = samples(z["picked"].astype(float), wp)
    actual = samples(test, wl)
    diagnostics = samples(z["hits"], wp)
    matched = samples(test_hits[..., :3], wl)
    tests, rules, effects, checks = [], [], [], []
    for i, timeline in enumerate(traffic.ORDERS):
        for j, name in enumerate(
            ("support", "eligible", "chronological", "copy", "other", "different")
        ):
            checks.append(
                dict(
                    order=timeline, split="validation", metric=name, **summary(diagnostics[:, i, j])
                )
            )
            if j < 3:
                checks.append(
                    dict(order=timeline, split="test", metric=name, **summary(matched[:, i, j]))
                )
        gap = actual[:, i, :, 0]
        advantage = actual[:, i, :, 1]
        for g, graph_name in enumerate(GRAPHS):
            meta = dict(order=timeline, graph=graph_name)
            for j, name in enumerate(traffic.RULES):
                y, q = val[:, i, :, j], prob[:, i, :, j]
                spec = dict(**meta, rule=name)
                row = dict(**spec)
                for key, v in (
                    ("score", y),
                    ("select", q),
                    ("advantage", advantage),
                    ("gap", gap),
                    ("gain", q * advantage),
                    ("return", gap + q * advantage),
                    ("optimism", y - advantage),
                ):
                    add(row, key, graph(v, g))
                rules.append(row)
                if j > 0:
                    diff = prob[:, i, :, 0] - q
                    row = dict(**spec, **summary(graph(diff * advantage, g)))
                    add(row, "score", graph(val[:, i, :, 0] - y, g))
                    add(row, "selection", graph(diff, g))
                    effects.append(row)
    outcomes = [
        ("other_minus_copy_score", val[:, 0, :, 1] - val[:, 0, :, 0], "positive"),
        ("other_minus_chronological_score", val[:, 0, :, 1] - val[:, 0, :, 2], "either"),
        ("forecast_minus_gap", actual[:, 0, :, 1], "positive"),
        ("observed_minus_shuffled_advantage", actual[:, 0, :, 1] - actual[:, 1, :, 1], "positive"),
    ]
    for label, values, direction in outcomes:
        tests.append(primary(dict(test=label), graph(values, 2), direction, 4))
    return dict(primary=tests, rules=rules, effects=effects, matching=checks)


def main(verify):
    traffic.choice_hash()
    z = traffic.choices()
    with np.load(STAGE / "traffic_choices.npz") as saved:
        assert all(np.array_equal(x, saved[key]) for key, x in z.items())
    test, hits = traffic.load(True)
    np.savez_compressed(STAGE / "traffic_return.npz", data=test, matches=hits[..., :3])
    files = ["traffic_return.npz", "traffic_choices.npz", "traffic_choices.sha256"]
    for name, rows in analyze(z, test, hits).items():
        path = STAGE / f"traffic_{name}.csv"
        save_csv(path, rows)
        files.append(path.name)
        if name == "primary":
            print("Traffic tests", [(r["test"], r["mean"], r["passed"]) for r in rows])
    if verify:
        for key in ("panel", "test"):
            files.extend(f"traffic_{key}_{i:02d}.npz" for i in range(traffic.PARTS))
        compare_outputs("traffic", files)


if __name__ == "__main__":
    pin()
    main(sys.argv[1] == "verify")
