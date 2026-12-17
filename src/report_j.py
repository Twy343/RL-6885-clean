"""J. Post-hoc paired exclusion versus split selection at matched rollout counts."""

import csv
import sys
from pathlib import Path

import numpy as np

import report_h as h
from replay_core import STAGE, file_hash, pin, save_csv
from report_bench import EPS
from report_overlap import DEMAND
from report_stats import add, compare_outputs, distribution, primary, samples

BASE = Path("results/comparison")
DRAWS = {1: ("exclude", "ssr1"), 4: ("exclude4", "ssr4")}
SEED = 688662


def archived():
    # Compare the input files with the H archive as committed, including the tie rule.
    fingerprints = {}
    for line in Path("results/SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        fingerprints[Path(name)] = digest
    for name in ("h_choices.npz", "h_choices.sha256", "h_return.npz", "h_rules.csv"):
        assert file_hash(BASE / name) == fingerprints[BASE / name]
    assert file_hash(BASE / "h_choices.npz") == (BASE / "h_choices.sha256").read_text().strip()
    with np.load(BASE / "h_choices.npz") as z, np.load(BASE / "h_return.npz") as y:
        x, p, v = z["scores"], z["picked"], y["data"]
        assert x.shape == (128, 21, 3, 2, 15) and v.shape == (256, 3, 2, 2)
        assert np.array_equal(p, x > EPS) and np.array_equal(z["ties"], abs(x) <= EPS)
        assert np.array_equal(y["ids"], np.arange(h.TEST, h.TEST + 256))
    with (BASE / "h_rules.csv").open() as f:
        rules = {
            (int(r["width"]), r["demand"], r["rule"]): r
            for r in csv.DictReader(f)
            if r["graph"] == "pooled"
        }
    return p, v, rules


def analyze():
    picks, test, rules = archived()
    rng = np.random.default_rng(SEED)
    block = distribution(len(picks), rng)
    values = samples(test, distribution(len(test), rng))
    tests, results = [], []
    offset = 0
    for n in h.SIZES:
        end = offset + h.WIDTH // n
        for draws, methods in DRAWS.items():
            x = picks[:, offset:end, ..., [h.RULES.index(m) for m in methods]]
            assert x.shape == (128, 256 // n, 3, 2, 2)
            rates = samples(x.mean(1), block)
            for d, demand in enumerate(DEMAND):
                meta = dict(demand=demand, width=n, draws=draws)
                a, b = values[:, d, :, 0], values[:, d, :, 1]
                advantage = b - a
                left, right = rates[:, d, :, 0], rates[:, d, :, 1]
                pair = x[:, :, d]
                delta = pair[..., 0].astype(int) - pair[..., 1].astype(int)
                estimated = delta * advantage[0]
                ne, ns = int((estimated > EPS).sum()), int((estimated < -EPS).sum())
                change = (left - right) * advantage
                error_change = (left - right) * ((advantage < -EPS) * 1.0 - (advantage > EPS))
                row = dict(
                    **meta,
                    decisions=delta.size,
                    changed=int(np.count_nonzero(delta)),
                    exclusion_better=ne,
                    split_better=ns,
                )
                assert ne + ns == row["changed"]
                for name, p, method in zip(
                    ("exclusion", "split"), (left, right), methods, strict=True
                ):
                    value = (a + p * advantage).mean(1)
                    error = (p * (advantage < -EPS) + (1 - p) * (advantage > EPS)).mean(1)
                    for label, q in (("return", value), ("error", error)):
                        add(row, name + "_" + label, q)
                        old = rules[n, demand, method][label + "_mean"]
                        assert abs(float(old) - q[0]) < 1e-12
                for label, measure in (("return", change.mean(1)), ("error", error_change.mean(1))):
                    add(row, "delta_" + label, measure)
                    assert (
                        abs(
                            row["exclusion_" + label + "_mean"]
                            - row["split_" + label + "_mean"]
                            - measure[0]
                        )
                        < 1e-12
                    )
                    if n == 256 and draws == 4:
                        tests.append(primary(dict(**meta, metric=label), measure, "either", 6))
                results.append(row)
        offset = end
    assert offset == 21 and len(tests) == 6 and len(results) == 18
    return tests, results


if __name__ == "__main__":
    pin()
    mode = sys.argv[1]
    assert mode in ("report", "verify")
    tests, rows = analyze()
    for name, data in (("j_primary.csv", tests), ("j_pairs.csv", rows)):
        save_csv(STAGE / name, data)
    for r in tests:
        print(r["demand"], r["metric"], r["mean"], r["lo"], r["hi"])
    if mode == "verify":
        compare_outputs("j", ["j_primary.csv", "j_pairs.csv"])
