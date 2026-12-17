"""Independently reconstruct every primary interval from the compact, archived units."""

import csv
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from replay_core import STAGE, pin, save_csv

BASE = Path(os.environ.get("REPORT_ARCHIVE", "results/report"))
DRAWS = 20000
ERRORS = []


def rows(name):
    with (BASE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def compare(got, expected):
    err = abs(float(got) - float(expected))
    assert err < 1e-12, (got, expected)
    ERRORS.append(err)


def quantile(row, x, family):
    # First three estimates are the point estimate and the two ordered halves.
    assert len(x) == DRAWS + 3
    lo, hi = np.percentile(x[3:], [2.5 / family, 100 - 2.5 / family])
    for k, v in zip(
        ("mean", "half1", "half2", "lo", "hi", "confidence"),
        (*x[:3], lo, hi, 1 - 0.05 / family),
        strict=True,
    ):
        compare(row[k], v)
    decision = {"positive": lo > 0, "negative": hi < 0, "either": lo > 0 or hi < 0}
    assert (row["passed"] == "True") == decision[row["expected"]]
    if "above_scale" in row:
        assert (row["above_scale"] == "True") == (lo > 0.005)


def means(x, rng):
    """Use integer bootstrap counts in blocks, then divide the sums."""
    n = len(x)
    x = np.asarray(x, dtype=float)
    flat = x.reshape(n, -1)
    result = np.empty((DRAWS + 3, flat.shape[1]))
    result[:3] = [part.sum(axis=0) / len(part) for part in (flat, flat[: n // 2], flat[n // 2 :])]
    for j in range(3, len(result), 250):
        count = rng.multinomial(n, np.full(n, 1 / n), size=250)
        result[j : j + 250] = count @ flat / n
    return result.reshape(DRAWS + 3, *x.shape[1:])


def decision_data(name, panels, tests):
    path = BASE / (name + "_choices.npz")
    assert (
        sha256(path.read_bytes()).hexdigest()
        == (BASE / (name + "_choices.sha256")).read_text().strip()
    )
    with np.load(path) as a, np.load(BASE / (name + "_return.npz")) as b:
        score, picks, test = a["scores"], a["picked"], b["data"]
        assert len(score) == len(picks) == panels and len(test) == tests
        if name == "size":
            assert np.array_equal(picks[..., -1], score > 1e-11)
            assert np.all(picks + a["ties"] <= 1)
            for j, m in enumerate((64, 16, 4, 1)):
                assert np.all(picks[..., j] * m == np.round(picks[..., j] * m))
        else:
            assert np.array_equal(picks, score > 1e-11)
        if name != "traffic":
            start = dict(record=7100000, overlap=7500000, size=7700000)[name]
            assert np.array_equal(b["ids"], np.arange(start, start + tests))
    return score, picks.astype(float), test


def selection(name, rng):
    score, picks, test = decision_data(name, 256, 256)
    if name == "record":
        # iid, each graph, three predictors, episode validation
        s = score[:, 0, :, :, 0, 0] - score[:, 0, :, :, 0, 1]
        p = picks[:, 0, :, :, 0, 0] - picks[:, 0, :, :, 0, 1]
        v = test[:, 0, :, 1:] - test[:, 0, :, :1]
        keys = ("latest", "second", "random")
        labels = ("score", "return")
    else:
        s = (score[:, :, :, 0, 3] - score[:, :, :, 0, 0]).transpose(0, 2, 1)
        p = (picks[:, :, :, 0, 0] - picks[:, :, :, 0, 3]).transpose(0, 2, 1)
        v = (test[..., 1] - test[..., 0]).transpose(0, 2, 1)
        keys = ("iid", "mix", "hot")
        labels = ("full_minus_zero_score", "zero_minus_full_return")
    z, rate = np.split(means(np.concatenate([s, p], axis=2), rng), 2, axis=2)
    gain = rate * means(v, rng)
    return {
        (key, label): value[:, :, k].mean(axis=1)
        for k, key in enumerate(keys)
        for label, value in zip(labels, (z, gain), strict=True)
    }


def size_check(rng):
    score, picks, test = decision_data("size", 128, 256)
    nine = score[:, :, 0, 1]
    p = picks[:, :, 0, :, 3] - picks[:, :, 0, :, 1]
    z = means(np.concatenate([nine[:, :, None], p], axis=2), rng)
    v = means(test[:, :, 1] - test[:, :, 0], rng)
    result = {}
    for g, name in enumerate(("away", "home")):
        result[name, "nine_score"] = z[:, g, 0]
        result[name, "forecast_minus_gap"] = v[:, g]
    for j, label in ((1, "zero"), (3, "quarter")):
        result["pooled", label + "_256_minus_16"] = (v * z[:, :, j]).mean(axis=1)
    return result


def length_check(rng):
    path = BASE / "length_choices.npz"
    assert (
        sha256(path.read_bytes()).hexdigest()
        == (BASE / "length_choices.sha256").read_text().strip()
    )
    with np.load(path) as a, np.load(BASE / "length_return.npz") as b:
        margin, choices, test = a["scores"], a["picked"], b["data"]
        assert np.array_equal(b["ids"], 8000000 + np.arange(256))
        assert np.array_equal(choices[:, -1], margin > 1e-11)
        assert choices.shape == (128, 17, 3, 2, 2, 3)
    p = choices[:, :, :, :, 1, 0].astype(float)
    change = p[:, 16] - p[:, :16].sum(axis=1) / 16
    z = means(np.stack([margin[..., 0, 0], change], axis=-1), rng)
    held = means(test[..., 1], rng)
    gain = np.sum(z[..., 1] * held, axis=2) / 2
    result = {
        (str(h), g): z[:, j, k, 0]
        for j, h in [(1, 448), (2, 1536)]
        for k, g in enumerate(("away", "home"))
    }
    result["48", "pooled"] = gain[:, 0]
    result["1536", "pooled"] = gain[:, 2]
    return result


def traffic_check(rng):
    score, _, test = decision_data("traffic", 32, 520)
    s = means(score[:, 0].mean(axis=1), rng)
    y = means(test[:, :, :, 1].mean(axis=2), rng)
    return {
        ("other_minus_copy_score",): s[:, 1] - s[:, 0],
        ("other_minus_chronological_score",): s[:, 1] - s[:, 2],
        ("forecast_minus_gap",): y[:, 0],
        ("observed_minus_shuffled_advantage",): y[:, 0] - y[:, 1],
    }


def schedule(name, table, rng):
    if name == "prefix":
        names = ("first", "middle", "last", "before", "shuffle", "after_home")
        start = 7200000
    else:
        names = (
            "middle",
            "reader",
            "before",
            "after_home",
            "early_before",
            "early_home",
            "reader_before",
            "reader_home",
        )
        start = 7300000
    raw = {}
    with np.load(BASE / (name + "_units.npz")) as data:
        assert np.array_equal(data["ids"], np.arange(start, start + 2048))
        if name == "release":
            for i, j in ((0, 1), (2, 4), (2, 6), (3, 5), (3, 7)):
                assert np.array_equal(data["full"][..., i], data["full"][..., j])
        for row in table:
            key = tuple(row[k] for k in ("fees", "law", "left", "right"))
            fee, law, a, b = key
            c = int(fee == "rank")
            x = data[law][:, c]
            lhs = 3 + 2 * c if a == "rule" else names.index(a)
            raw[key] = x[:, lhs] - x[:, names.index(b)]
    return dict(zip(raw, means(np.column_stack(list(raw.values())), rng).T, strict=True))


def check(name, seed, fields, count):
    table = rows(name + "_primary")
    assert len(table) == count
    rng = np.random.default_rng(seed)
    if name in ("prefix", "release"):
        result = schedule(name, table, rng)
    elif name == "length":
        result = length_check(rng)
    elif name == "traffic":
        result = traffic_check(rng)
    elif name == "size":
        result = size_check(rng)
    else:
        result = selection(name, rng)
    start = len(ERRORS)
    for row in table:
        quantile(row, result.pop(tuple(row[f] for f in fields)), count)
    assert not result
    return dict(
        study=name,
        intervals=count,
        checks=len(ERRORS) - start,
        max_error=max(ERRORS[start:]),
        supported=sum(r["passed"] == "True" for r in table),
    )


if __name__ == "__main__":
    pin()
    specs = [
        ("record", 688651, ("predictor", "outcome"), 6),
        ("prefix", 688652, ("fees", "law", "left", "right"), 16),
        ("release", 688653, ("fees", "law", "left", "right"), 7),
        ("overlap", 688654, ("demand", "outcome"), 6),
        ("size", 688655, ("graph", "outcome"), 6),
        ("traffic", 688656, ("test",), 4),
        ("length", 688657, ("history", "graph"), 6),
    ]
    mode = sys.argv[1]
    count = {"initial": 3, "all": 6, "final": 7}[mode]
    output = []
    for spec in specs[:count]:
        output.append(check(*spec))
        print(output[-1])
    save_csv(STAGE / ("inventory_" + mode + ".csv"), output)
