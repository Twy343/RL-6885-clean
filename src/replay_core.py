"""Random streams, exact values, paired resampling and file utilities."""

import csv
import hashlib
import os
from pathlib import Path
from random import Random

import numpy as np

from replay_model import Oracle, markov, reference

STAGE = Path(os.environ["REPLAY_STAGE"])
TASK = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))


def pin():
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    assert __debug__


def rng_for(*items):
    return Random("|".join(map(str, ("688581", *items))))


def trace(i, f, stream, rep):
    # Disjoint history keys. All chains have a uniform marginal over 16 labels.
    z = markov(1000 * i + 100 * f + rep, f)[stream]
    rng = rng_for("deadline", i, f, stream, rep)
    limits = [rng.randrange(21000, 59000) for _ in range(16)]
    seq = [reference(z.warm + z.future[:j]) for j in range(16)]
    return z, limits, seq


def save_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Evaluation:
    def __init__(self, m):
        self.oracle = Oracle(m)
        self.m = m
        self.cache = {}
        self.error = 0.0

    def values(self, mask):
        mask = int(mask)
        if mask not in self.cache:
            a, b, _ = self.oracle.system(mask)
            v = np.linalg.solve(a, b)
            rhs = [
                self.m.safe[s]
                if mask >> s & 1
                else self.m.reward[s] + sum(w * v[t] for t, w in row)
                for s, row in enumerate(self.m.edges)
            ]
            self.error = max(self.error, float(np.max(abs(v - rhs))))
            assert self.error < 1e-10
            self.cache[mask] = v[32:].copy()
        return self.cache[mask]


def bootstrap(arrays, seed, draws=20000):
    """Keep the same resample weights for every input. Stream to stay under 1 GiB."""
    n = len(arrays[0])
    data = np.column_stack([a.reshape(n, -1) for a in arrays])
    rng = np.random.default_rng(seed)
    assert draws % 500 == 0
    result = np.empty((draws + 1, data.shape[1]))
    result[0] = data.mean(axis=0)
    for first in range(1, draws + 1, 500):
        w = rng.multinomial(n, [1 / n] * n, size=500)
        result[first : first + 500] = (w / n) @ data
    cuts = np.cumsum([a[0].size for a in arrays])[:-1]
    return [
        z.reshape(len(result), *a.shape[1:]) for z, a in zip(np.split(result, cuts, axis=1), arrays)
    ]


def estimate(point, draws, alpha=0.05):
    lo, hi = np.quantile(draws, (alpha / 2, 1 - alpha / 2))
    return dict(mean=point, lo=lo, hi=hi)
