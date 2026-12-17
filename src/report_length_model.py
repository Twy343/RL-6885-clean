"""Marginalize iid histories when restart sampling keeps the entire matching pool."""

import os
from itertools import product
from pathlib import Path

import numpy as np

from replay_core import STAGE, pin, save_csv
from report_stats import distribution, samples, summary

HISTORY = (48, 448, 1536)
BASE = Path(os.environ.get("REPORT_ARCHIVE", "results/report"))


def match(n, k=16):
    """Return mass on a supported forecast and unconditional match, n+1 past labels."""
    m = np.arange(1, n + 1, dtype=float)
    step = (n + 1 - m) / (m * (k - 1))
    prob = np.cumprod(step) * ((k - 1) / k) ** n
    other = (m * (m - 1) + (n - m) * (n - m - 1) / (k - 1)) / (n * (n - 1))
    support = prob.sum()
    assert abs(support + (1 - 1 / k) ** n - 1) < 1e-12
    return np.array([support, prob @ (1 / m + (1 - 1 / m) * other)])


def exhaustive():
    worst = 0.0
    for k in (2, 3, 4):
        for n in range(2, 8):
            total = hits = 0
            for prefix in product(range(k), repeat=n):
                seq = prefix + (0,)
                log = [b for a, b in zip(seq, seq[1:]) if a == 0]
                if log:
                    total += 1
                    hits += log.count(log[-1]) / len(log)
            err = np.max(abs(np.array([total, hits]) / k**n - match(n, k)))
            worst = max(worst, err)
    assert worst < 1e-12
    return worst


def laws():
    table = np.array([match(i - 1) for i in range(48, 1536 + 16)])
    return {h: table[h - 48 : h - 48 + 16].mean(axis=0) for h in range(48, 1537)}


def predict():
    print("Exhaustive error", exhaustive())
    law = laws()
    s, a = law[48]
    with np.load(BASE / "record_choices.npz") as z:
        # A, independent demand, both graphs, latest predictor, integrated scores.
        data = z["scores"][:, 0, :, 0, 2, 3:5]
    estimates = samples(data, distribution(len(data), np.random.default_rng(688658)))
    grid, roots = [], []
    for g, name in enumerate(("away", "home")):
        b = estimates[:, g, 0] / s
        d = (estimates[:, g, 1] - estimates[:, g, 0]) / (a - s / 16)
        assert np.all(d > 0)
        threshold = -b / d
        fraction = np.array([m / u - 1 / 16 for u, m in law.values()])
        assert np.all(np.diff(fraction) < 0)
        # First integer H with predicted margin <= 0. Flag any extrapolations.
        root = 48 + np.searchsorted(-fraction, -threshold, side="left")
        ok = (root[3:] > 48) & (root[3:] <= 1536)
        assert ok.mean() > 0.975 and 48 < root[0] <= 1536
        lo, hi = np.percentile(root[3:][ok], [2.5, 97.5])
        row = dict(
            graph=name,
            b=b[0],
            d=d[0],
            bracket_rate=ok.mean(),
            first_nonpositive=root[0],
            lo=lo,
            hi=hi,
        )
        roots.append(row)
        print(row)
        for h in sorted(set(HISTORY) | set(range(48, 1537, 16))):
            u, m = law[h]
            row = dict(
                graph=name, history=h, support=u, match=m, **summary(u * b + (m - u / 16) * d)
            )
            grid.append(row)
            if h in HISTORY:
                print(row)
    save_csv(STAGE / "length_predictions.csv", grid)
    save_csv(STAGE / "length_roots.csv", roots)


if __name__ == "__main__":
    pin()
    predict()
