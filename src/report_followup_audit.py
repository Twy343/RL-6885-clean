"""Rebuild the two checks from archived units without the simulation or analysis modules."""

import csv
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from replay_core import STAGE, pin, save_csv
from report_inventory import ERRORS, compare, means, quantile

BASE = Path(os.environ.get("FOLLOWUP_ARCHIVE", "results/followup"))
PREVIOUS = Path("results/comparison")
DEMAND = ("iid", "mix", "hot")
GRAPHS = ("away", "home", "pooled")
SETS = {"original": (0, 1), "evb": (3, 4), "pass": (6, 7)}
RULES = ("full", "exclude", "chronological")
WIDTH = {16: slice(0, 16), 64: slice(16, 20), 256: slice(20, 21)}
EPS = 1e-11


def rows(name):
    with (BASE / (name + ".csv")).open() as source:
        return list(csv.DictReader(source))


def load(name):
    root = PREVIOUS if name == "h" else BASE
    path = root / (name + "_choices.npz")
    assert sha256(path.read_bytes()).hexdigest() == path.with_suffix(".sha256").read_text().strip()
    with np.load(path) as x, np.load(root / (name + "_return.npz")) as y:
        v, p = y["data"], x["picked"]
        if name == "h":
            s = x["scores"]
            assert s.shape == (128, 21, 3, 2, 15) and v.shape == (256, 3, 2, 2)
            assert np.array_equal(y["ids"], np.arange(8200000, 8200256))
        else:
            assert v.shape == (1024, 3, 2, 8)
            assert np.array_equal(y["ids"], np.arange(8700000, 8701024))
            first = x["small"]
            assert first.shape == (128, 16, 3, 2, 2, 3, 3)
            groups = [first[:, j : j + 4].sum(1) / 4 for j in range(0, 16, 4)]
            s = np.concatenate(
                [first, np.stack(groups, axis=1), first.mean(1, keepdims=True)], axis=1
            )
        assert np.isfinite(s).all() and np.isfinite(v).all()
        assert np.array_equal(s > EPS, p) and np.array_equal(abs(s) <= EPS, x["ties"])
    return s, p, v


def reconstruct_j():
    s, p, v = load("h")
    truth = v.mean(0)
    diff = truth[..., 1] - truth[..., 0]
    assert np.all(abs(diff) > EPS)
    checks = rows("j_pairs")
    assert len(checks) == 18
    for r in checks:
        d = DEMAND.index(r["demand"])
        indices = {1: (1, 9), 4: (7, 3)}[int(r["draws"])]
        left, right = [
            p[:, WIDTH[int(r["width"])], d, :, j].reshape(-1, 2).astype(int) for j in indices
        ]
        a, b = [truth[d][np.arange(2), q] for q in (left, right)]
        assert int(r["decisions"]) == a.size and int(r["changed"]) == (left != right).sum()
        assert (
            int(r["exclusion_better"]) == (a > b).sum() and int(r["split_better"]) == (b > a).sum()
        )
        for field, x, y in (("return", a, b), ("error", a < truth[d].max(1), b < truth[d].max(1))):
            compare(x.mean(), r["exclusion_" + field + "_mean"])
            compare(y.mean(), r["split_" + field + "_mean"])
            compare(x.mean() - y.mean(), r["delta_" + field + "_mean"])
    rng = np.random.default_rng(688662)
    # Recompute signed switches from the stored margins in H, before bootstrapping.
    switches = (s[:, 20, ..., 7] > EPS).astype(int) - (s[:, 20, ..., 3] > EPS).astype(int)
    changes = means(switches, rng)
    gap = means(v[..., 1] - v[..., 0], rng)
    answers = {}
    for d, name in enumerate(DEMAND):
        answers[name, "return"] = (changes[:, d] * gap[:, d]).mean(1)
        winner = np.where(abs(gap[:, d]) <= EPS, 0, np.sign(gap[:, d]))
        answers[name, "error"] = -(changes[:, d] * winner).mean(1)
    return p.size, answers


def position(row):
    return (
        DEMAND.index(row["demand"]),
        GRAPHS.index(row["graph"]),
        ("value", "episode").index(row["mode"]),
        RULES.index(row["rule"]),
        list(SETS).index(row["pair"]),
    )


def reconstruct_k():
    s, p, v = load("k")
    truth = v.mean(0)
    points = {}
    widths = rows("k_widths")
    assert len(widths) == 486
    for row in widths:
        d, graph, mode, rule, pair = position(row)
        n = int(row["width"])
        mask = s[:, WIDTH[n], d, :, mode, rule, pair].reshape(-1, 2)
        arms = list(SETS[row["pair"]])
        chosen = np.where(mask > EPS, arms[1], arms[0])
        q = truth[d][np.arange(2), chosen]
        best = truth[d][:, arms].max(1)
        tied = abs(mask) <= EPS
        randomized = np.where(tied, truth[d][:, arms].mean(1), q)
        idx = slice(None) if graph == 2 else graph
        for name, z in (
            ("return", q),
            ("select", chosen == arms[1]),
            ("tie", tied),
            ("regret", best - q),
            ("error", q < best - EPS),
        ):
            compare(row[name + "_mean"], z[:, idx].mean())
        key = (d, graph, mode, rule, pair)
        points[key, n] = np.array([q[:, idx].mean(), randomized[:, idx].mean()])
    changes = rows("k_changes")
    assert len(changes) == 324
    for row in changes:
        key = position(row)
        a, b = points[key, int(row["width"])] - points[key, 16]
        compare(row["mean"], a)
        compare(row["split_ties_mean"], b)
    rng = np.random.default_rng(688663)
    # Independent integer counts. Pair the two widths before the resampling step.
    direct = p[..., 0, :2, 1:]
    switch = 16 * direct[:, 20].astype(int) - direct[:, :16].sum(1)
    rates = means(switch, rng) / 16
    advantage = means(v[..., [4, 7]] - v[..., [3, 6]], rng)
    answers = {}
    for d, name in enumerate(DEMAND):
        for j, pair in enumerate(("evb", "pass")):
            for r, rule in enumerate(("full", "exclude")):
                effect = rates[:, d, :, r, j] * advantage[:, d, :, j]
                answers[name, pair, rule] = (effect[:, 0] + effect[:, 1]) / 2
    return p.size, answers


def audit(name):
    ERRORS.clear()
    decisions, answers = (reconstruct_j if name == "j" else reconstruct_k)()
    secondary = ERRORS.copy()
    ERRORS.clear()
    family = len(answers)
    assert family == (6 if name == "j" else 12)
    for r in rows(name + "_primary"):
        key = (r["demand"], r["metric"]) if name == "j" else (r["demand"], r["pair"], r["rule"])
        quantile(r, answers.pop(key), family)
    assert not answers and len(ERRORS) == 6 * family
    return dict(
        study=name,
        choices_checked=decisions,
        endpoints=family,
        primary_checks=len(ERRORS),
        max_primary_error=max(ERRORS),
        secondary_checks=len(secondary),
        max_secondary_error=max(secondary),
    )


if __name__ == "__main__":
    pin()
    mode = sys.argv[1]
    assert mode in ("j", "all")
    result = [audit(k) for k in (("j",) if mode == "j" else ("j", "k"))]
    print(result)
    save_csv(STAGE / ("j_checks.csv" if mode == "j" else "followup_checks.csv"), result)
