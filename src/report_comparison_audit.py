"""Reconstruct H and I from compact units without importing either study or analysis."""

import csv
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from replay_core import STAGE, pin, save_csv
from report_inventory import ERRORS, means, quantile

BASE = Path(os.environ.get("COMPARISON_ARCHIVE", "results/comparison"))
DEMAND = ("iid", "mix", "hot")
GRAPHS = ("away", "home", "pooled")
H_RULES = (
    "full",
    "exclude",
    "chronological",
    "ssr4",
    "ibes",
    "kernel",
    "full4",
    "exclude4",
    "chronological4",
    "ssr1",
    "full_value",
    "exclude_value",
    "chronological_value",
    "ssr4_value",
    "exact_be",
)
I_RULES = ("full", "exclude", "chronological", "kernel")
SETS = {
    "original": (0, 1),
    "evb": (3, 4),
    "sweep": (2, 4),
    "forecast_ps": (2, 1),
    "blind": (0, 2),
    "pass": (6, 7),
    "pass_sweep": (5, 7),
    "all": (0, 1, 2, 3, 4),
    "restricted": (0, 1, 5, 6, 7),
}


def rows(name):
    with (BASE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def load(name):
    digest = sha256((BASE / (name + "_choices.npz")).read_bytes()).hexdigest()
    assert digest == (BASE / (name + "_choices.sha256")).read_text().strip()
    with np.load(BASE / (name + "_choices.npz")) as a, np.load(BASE / (name + "_return.npz")) as b:
        s, p, ties, test = a["scores"], a["picked"], a["ties"], b["data"]
        start = 8200000 if name == "h" else 8400000
        assert np.array_equal(b["ids"], np.arange(start, start + 256))
        assert (
            len(test) == 256 and len(s) == 128 and np.isfinite(test).all() and np.isfinite(s).all()
        )
    if name == "h":
        assert np.array_equal(s > 1e-11, p) and np.array_equal(abs(s) <= 1e-11, ties)
        assert s.shape == (128, 21, 3, 2, 15)
        for j in range(4):
            assert np.max(abs(s[:, 4 * j : 4 * j + 4].mean(1) - s[:, 16 + j])) < 1e-12
        assert np.max(abs(s[:, 16:20].mean(1) - s[:, 20])) < 1e-12
    else:
        assert s.shape == (128, 3, 2, 4, 8)
        for j, subset in enumerate(SETS.values()):
            high = np.maximum.reduce([s[..., k] for k in subset])
            count = np.zeros_like(high, dtype=int)
            winner = np.full_like(count, -1)
            for k in reversed(subset):
                close = high - s[..., k] <= 1e-11
                winner[close] = k
                count += close
            assert np.array_equal(winner, p[..., j]) and np.array_equal(count > 1, ties[..., j])
    return s, p, test


def reconstruct_h(s, p, test):
    rng = np.random.default_rng(688659)
    wide = p[:, -1].astype(float)
    changes = {"exclude_minus_" + H_RULES[j]: wide[..., 1] - wide[..., j] for j in (0, 2, 3, 4, 5)}
    for j in (0, 1):
        changes[H_RULES[j] + "_256_minus_16"] = wide[..., j] - p[:, :16, ..., j].mean(1)
    dp = means(np.stack(list(changes.values()), axis=-1), rng)
    diff = means(test[..., 1] - test[..., 0], rng)
    result = (dp * diff[..., None]).mean(2)
    return {k: result[..., j] for j, k in enumerate(changes)}


def reconstruct_i(s, p, test):
    rng = np.random.default_rng(688660)
    margin = s[..., 4] - s[..., 3]
    pick = (margin > 1e-11).astype(float)
    x = means(
        np.stack((margin[..., 0] - margin[..., 2], pick[..., 1] - pick[..., 0]), axis=-1), rng
    )
    v = means(
        np.stack(
            (test[..., 2] - test[..., 0], test[..., 4] - test[..., 0], test[..., 4] - test[..., 3]),
            axis=-1,
        ),
        rng,
    )
    return dict(
        ps_minus_gap=v[..., 0].mean(2),
        evb_f_minus_gap=v[..., 1].mean(2),
        full_minus_chronological_score=x[..., 0].mean(2),
        exclude_minus_full_return=(x[..., 1] * v[..., 2]).mean(2),
    )


def rule_checks(name, p, test):
    # Directly index selected arms on the independent test means, including all ties.
    truth = test.mean(0)
    checks = []
    for r in rows(name + "_rules"):
        d, g = DEMAND.index(r["demand"]), GRAPHS.index(r["graph"])
        if name == "h":
            sub = {16: slice(0, 16), 64: slice(16, 20), 256: slice(20, 21)}[int(r["width"])]
            pick = p[:, sub, d, :, H_RULES.index(r["rule"])].reshape(-1, 2).astype(int)
            options = (0, 1)
        else:
            k = r["candidates"]
            pick = p[:, d, :, I_RULES.index(r["rule"]), list(SETS).index(k)]
            options = SETS[k]
        best = truth[d][:, list(options)].max(1)
        chosen = truth[d][np.arange(2), pick]
        for col, x in (
            ("return", chosen),
            ("regret", best - chosen),
            ("error", chosen < best - 1e-11),
            ("gain", chosen - truth[d, :, 0]),
        ):
            value = x.mean() if g == 2 else x[:, g].mean()
            checks.append(abs(value - float(r[col + "_mean"])))
    assert len(checks) == 4 * (405 if name == "h" else 324) and max(checks) < 1e-12
    return len(checks), max(checks)


def audit(name, family, rebuild):
    s, p, test = load(name)
    ERRORS.clear()
    stats = rebuild(s, p, test)
    table = rows(name + "_primary")
    assert len(set((r["contrast"], r["demand"]) for r in table)) == len(table) == family
    for r in table:
        quantile(r, stats[r["contrast"]][:, DEMAND.index(r["demand"])], family)
    assert len(ERRORS) == family * 6
    n, err = rule_checks(name, p, test)
    return dict(
        study=name,
        decisions=p.size,
        endpoints=family,
        primary_checks=len(ERRORS),
        max_primary_error=max(ERRORS),
        secondary_checks=n,
        max_secondary_error=err,
    )


if __name__ == "__main__":
    pin()
    result = [audit("h", 17, reconstruct_h), audit("i", 12, reconstruct_i)]
    print(result)
    save_csv(STAGE / "comparison_checks.csv", result)
