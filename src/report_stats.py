"""Paired resampling and reconstruction checks shared across the report experiments."""

import csv
import os
from pathlib import Path

import numpy as np

from replay_core import STAGE, estimate, file_hash, save_csv

SOURCE = Path(os.environ.get("REPORT_SOURCE", STAGE))
DRAWS = 20000


def distribution(n, rng):
    return rng.multinomial(n, [1 / n] * n, DRAWS) / n


def samples(x, weights):
    """Prefix bootstrap draws with full and split-sample point estimates."""
    assert not len(x) % 2
    heads = np.stack([x.mean(axis=0), *(p.mean(axis=0) for p in np.split(x, 2))])
    sims = (weights @ x.reshape(len(x), -1)).reshape(len(weights), *x.shape[1:])
    return np.concatenate([heads, sims])


def summary(x, family=1):
    return dict(**estimate(x[0], x[3:], 0.05 / family), half1=x[1], half2=x[2])


def add(row, name, x):
    for k, v in estimate(x[0], x[3:]).items():
        row[name + "_" + k] = v


def primary(meta, value, sign, family):
    stats = summary(value, family)
    ok = {
        "positive": stats["lo"] > 0,
        "negative": stats["hi"] < 0,
        "either": stats["lo"] > 0 or stats["hi"] < 0,
    }
    return dict(**meta, **stats, confidence=1 - 0.05 / family, expected=sign, passed=bool(ok[sign]))


def compare_outputs(prefix, files):
    """Require identical designs, choices and labels. Measure residual floating point differences."""
    assert SOURCE.resolve() != STAGE.resolve()
    rows = []
    token_file = prefix + "_choices.npz"
    if token_file in files:
        fingerprints = tuple(file_hash(root / token_file) for root in (SOURCE, STAGE))
        for root, digest in zip((SOURCE, STAGE), fingerprints, strict=True):
            assert (root / (prefix + "_choices.sha256")).read_text().strip() == digest
        with np.load(SOURCE / token_file) as a, np.load(STAGE / token_file) as b:
            # Floating point validation margins can differ slightly by architecture.
            # Require every discrete decision and every tie count to agree exactly.
            for key in ("picked", "ties"):
                if key in a.files or key in b.files:
                    assert np.array_equal(a[key], b[key]), key
    for name in files:
        a, b = (folder / name for folder in (SOURCE, STAGE))
        ha, hb = file_hash(a), file_hash(b)
        worst, n = 0.0, ""
        if name.endswith(".csv"):
            with a.open() as left, b.open() as right:
                for i, (x, y) in enumerate(zip(csv.reader(left), csv.reader(right), strict=True)):
                    for u, v in zip(x, y, strict=True):
                        if u != v:
                            delta = abs(float(u) - float(v))
                            assert delta < 1e-12, (name, i, u, v)
                            worst = max(worst, delta)
                n = i
        elif name == prefix + "_choices.sha256":
            assert (
                token_file in files
                and (a.read_text().strip(), b.read_text().strip()) == fingerprints
            )
        elif ha != hb and name.endswith(".npz"):
            with np.load(a) as left, np.load(b) as right:
                assert left.files == right.files
                for key in left.files:
                    x, y = left[key], right[key]
                    assert x.shape == y.shape and x.dtype == y.dtype
                    if key == "token":
                        assert token_file in files and (str(x), str(y)) == fingerprints
                    elif x.dtype.kind == "f":
                        # Held-out length batches have no validation match diagnostics.
                        # Both shapes and dtypes have already been compared.
                        err = np.max(abs(x - y), initial=0.0)
                        print(name, key, "max error", err)
                        assert err < 1e-12, (name, key, err)
                        worst = max(worst, err)
                    else:
                        assert np.array_equal(x, y), (name, key)
        else:
            assert ha == hb, name
        rows.append(
            dict(file=name, rows=n, identical=ha == hb, max_error=worst, sha256=ha, rerun=hb)
        )
    save_csv(STAGE / (prefix + "_audit.csv"), rows)
    print(
        "Verified",
        len(rows),
        "outputs, identical",
        sum(r["identical"] for r in rows),
        "max error",
        max(r["max_error"] for r in rows),
        flush=True,
    )
