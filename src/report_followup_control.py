"""Analytic guard against sign, tie and graph-pooling errors in the K calculation."""

import numpy as np

import report_k as k
from replay_core import STAGE, pin, save_csv
from report_k_results import analysis


def control():
    # Repeated groups of four small panels. The second graph has opposite margins.
    # For full reuse the small-panel pick rates are 1/4 and 1/2, with 1/4 ties.
    # The large panels select the base arm on graph 0 and forecast on graph 1.
    pattern = np.repeat(np.tile([-3.0, -1.0, 0.0, 1.0], 4), 16)
    x = np.tile(pattern, 128).reshape(-1, 1, 1, 1, 1, 1)
    graph = np.array([1.0, -1.0]).reshape(1, 1, 2, 1, 1, 1)
    rule = np.array([1.0, -1.0, 0.0]).reshape(1, 1, 1, 1, 3, 1)
    raw = np.broadcast_to(x * graph * rule, (32768, 3, 2, 2, 3, 3))
    z = k.choose(raw)
    del raw
    # Known forecast advantages +1 and -2. Multiplying pooled rates by a pooled
    # advantage would give the wrong answer in each nontrivial case.
    v = np.zeros((1024, 3, 2, 8))
    for j in (1, 4, 7):
        v[:, :, 0, j] = 1.0
        v[:, :, 1, j] = -2.0
    results = analysis(z, v)
    expected = {"full": (-0.625, -0.5625), "exclude": (0.5, 0.5625), "chronological": (0.0, 0.0)}
    for r in results["primary"]:
        target = expected[r["rule"]][0]
        assert all(r[key] == target for key in ("mean", "lo", "hi", "half1", "half2"))
    comparisons = []
    for row in results["changes"]:
        if row["graph"] == "pooled":
            actual = row["mean"], row["split_ties_mean"]
            assert actual == expected[row["rule"]]
            if (
                row["pair"] == "evb"
                and row["demand"] == "iid"
                and row["mode"] == "value"
                and row["width"] == 256
            ):
                comparisons.append(
                    dict(
                        rule=row["rule"],
                        expected=expected[row["rule"]][0],
                        estimated=actual[0],
                        expected_ties=expected[row["rule"]][1],
                        estimated_ties=actual[1],
                    )
                )
    assert len(comparisons) == 3
    save_csv(STAGE / "synthetic_check.csv", comparisons)
    print("Synthetic only", comparisons)


if __name__ == "__main__":
    pin()
    control()
