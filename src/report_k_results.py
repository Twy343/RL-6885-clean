"""K. Effect of validation panel width with paired validation and deployment draws."""

import sys
from itertools import product

import numpy as np

import report_k as k
from replay_core import STAGE, pin, save_csv
from report_overlap import DEMAND
from report_record_results import GRAPHS, graph
from report_stats import add, compare_outputs, distribution, primary, samples, summary

SEED = 688663


def collect():
    k.token()
    choices = k.choose(k.load(False))
    with np.load(STAGE / "k_choices.npz") as frozen:
        for name, data in choices.items():
            assert np.array_equal(data, frozen[name])
    held = k.load(True)
    assert held.shape == (k.HOLDOUT, 3, 2, 8)
    np.savez_compressed(STAGE / "k_return.npz", data=held, ids=k.TEST + np.arange(k.HOLDOUT))
    return choices, held


def analysis(z, held):
    rng = np.random.default_rng(SEED)
    blocks = distribution(k.BLOCKS, rng)
    truth = samples(held, distribution(k.HOLDOUT, rng))
    gaps = truth[..., k.HIGH] - truth[..., k.LOW]
    scores = samples(z["small"].mean(1), blocks)
    tests, changes, rules, arms, margins = [], [], [], [], []
    for d, g, j in product(range(3), range(3), range(3)):
        tag = dict(demand=DEMAND[d], graph=GRAPHS[g], pair=k.PAIRS[j])
        v = gaps[:, d, :, j]
        row = dict(**tag, **summary(graph(v, g)))
        add(row, "base", graph(truth[:, d, :, k.LOW[j]], g))
        add(row, "forecast", graph(truth[:, d, :, k.HIGH[j]], g))
        arms.append(row)
        for a, b in product(range(2), range(3)):
            s = scores[:, d, :, a, b, j]
            row = dict(**tag, mode=k.MODES[a], rule=k.RULES[b], **summary(graph(s, g)))
            add(row, "bias", graph(s - v, g))
            add(row, "relative_to_chronology", graph(s - scores[:, d, :, a, 2, j], g))
            margins.append(row)

    first = 0
    for n in k.SIZES:
        end = first + k.WIDTH // n
        pick = samples(z["picked"][:, first:end].mean(1), blocks)
        tie = samples(z["ties"][:, first:end].mean(1), blocks)
        if n == 16:
            small, small_tie = pick, tie
        for d, j, a, b in product(range(3), range(3), range(2), range(3)):
            tag = dict(demand=DEMAND[d], pair=k.PAIRS[j], mode=k.MODES[a], rule=k.RULES[b])
            v = gaps[:, d, :, j]
            p, t = pick[:, d, :, a, b, j], tie[:, d, :, a, b, j]
            base = truth[:, d, :, k.LOW[j]]
            start = small[:, d, :, a, b, j]
            t0 = small_tie[:, d, :, a, b, j]
            dp = p - start
            # Each graph gets its own independently selected arm. Multiply before pooling.
            gain = dp * v
            half_tie = (dp + 0.5 * (t - t0)) * v
            error = p * (v < -k.EPS) + (1 - p) * (v > k.EPS)
            for g in range(3):
                meta = dict(**tag, graph=GRAPHS[g], width=n)
                row = dict(**meta)
                for name, x in (
                    ("select", p),
                    ("tie", t),
                    ("return", base + p * v),
                    ("regret", np.maximum(v, 0) - p * v),
                    ("error", error),
                ):
                    add(row, name, graph(x, g))
                rules.append(row)
                if n > 16:
                    row = dict(**meta, **summary(graph(gain, g)))
                    add(row, "selection", graph(dp, g))
                    add(row, "split_ties", graph(half_tie, g))
                    changes.append(row)
                if (n, a, g) == (256, 0, 2) and j > 0 and b < 2:
                    tests.append(
                        primary(dict(**meta, contrast="256_minus_16"), graph(gain, g), "either", 12)
                    )
        first = end
    assert first == 21 and len(tests) == 12 and len(changes) == 324 and len(rules) == 486
    return dict(primary=tests, arms=arms, margins=margins, widths=rules, changes=changes)


if __name__ == "__main__":
    pin()
    mode = sys.argv[1]
    assert mode in ("report", "verify")
    tables = analysis(*collect())
    files = ["k_choices.npz", "k_choices.sha256", "k_return.npz"]
    for key, data in tables.items():
        path = STAGE / f"k_{key}.csv"
        save_csv(path, data)
        files.append(path.name)
        print(key, len(data))
    for row in tables["primary"]:
        print(*(row[t] for t in ("demand", "pair", "rule", "mean", "lo", "hi", "passed")))
    if mode == "verify":
        for test in (False, True):
            key, _, _, count = k.batches(test)
            files.extend(f"k_{key}_{i:02d}.npz" for i in range(count))
        compare_outputs("k", files)
