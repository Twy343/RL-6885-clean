"""Average returns at paired interruption points and keep the entire descriptive curve."""

import sys

import numpy as np

from replay_core import STAGE, bootstrap, pin, save_csv
from report_prefix import CUTS, ORDERS, PARTS, START, N, read
from report_stats import DRAWS, compare_outputs, primary, summary

FEES = ("free", "rank")
LAWS = {"full": CUTS == 80, "uniform": CUTS >= 32, "late": CUTS >= 64}
SEED = 688652


def stream(v, seed):
    (draws,) = bootstrap([v], seed, DRAWS)
    return np.concatenate(
        [draws[:1], np.stack([a.mean(axis=0) for a in np.split(v, 2)]), draws[1:]]
    )


def row(meta, z, raw):
    return dict(**meta, **summary(z), win=np.mean(raw > 1e-12), tie=np.mean(abs(raw) <= 1e-12))


def compare(v, u):
    assert v.shape == (N, 2, 6, 49) and u.shape == (N, 6, 49)
    assert np.max(abs(v[:, :, 1:, 0] - v[:, :, 1:2, 0])) < 1e-11
    z = stream(v, SEED)
    tests, effects, scores, curve, by_cut = [], [], [], [], []
    for c, fee in enumerate(FEES):
        rule = 3 if c == 0 else 5
        pairs = [("rule", rule, j) for j in range(6)] + [("after_home", 5, 3)]
        for name, keep in LAWS.items():
            raw = v[:, c][:, :, keep].mean(axis=2)
            sims = z[:, c][:, :, keep].mean(axis=2)
            for j, order in enumerate(ORDERS):
                scores.append(
                    dict(
                        fees=fee,
                        law=name,
                        order=order,
                        **summary(sims[:, j]),
                        unfinished=u[:, j][:, keep].mean(),
                    )
                )
            for label, a, b in pairs:
                meta = dict(fees=fee, law=name, left=label, right=ORDERS[b])
                diff = sims[:, a] - sims[:, b]
                effects.append(row(meta, diff, raw[:, a] - raw[:, b]))
                if name == "late" or (label == "rule" and b not in (1, 2, 4)):
                    continue
                direction = "negative" if label == "after_home" and c == 0 else "positive"
                result = primary(meta, diff, direction, 16)
                tests.append(dict(**result, above_scale=result["lo"] > 0.005))
        for t, cutoff in enumerate(CUTS):
            for j, order in enumerate(ORDERS):
                curve.append(
                    dict(
                        fees=fee,
                        cutoff=cutoff,
                        order=order,
                        **summary(z[:, c, j, t]),
                        unfinished=u[:, j, t].mean(),
                    )
                )
            for label, a, b in pairs:
                meta = dict(fees=fee, cutoff=cutoff, left=label, right=ORDERS[b])
                by_cut.append(
                    row(meta, z[:, c, a, t] - z[:, c, b, t], v[:, c, a, t] - v[:, c, b, t])
                )
    assert len(tests) == 16
    return dict(primary=tests, effects=effects, returns=scores, curve=curve, contrasts=by_cut)


def main(verify):
    v, u, codes = read()
    tables = compare(v, u)
    units = STAGE / "prefix_units.npz"
    np.savez_compressed(
        units,
        ids=np.arange(START, START + N),
        codes=codes,
        **{law: v[..., keep].mean(axis=-1) for law, keep in LAWS.items()},
    )
    files = [units.name]
    for key, rows in tables.items():
        name = "prefix_" + key + ".csv"
        save_csv(STAGE / name, rows)
        files.append(name)
    print(
        "Prefix tests",
        [
            (r["fees"], r["law"], r["left"], r["right"], r["mean"], r["passed"])
            for r in tables["primary"]
        ],
    )
    if verify:
        compare_outputs("prefix", files + [f"prefix_{i:02d}.npz" for i in range(PARTS)])


if __name__ == "__main__":
    pin()
    main(sys.argv[1] == "verify")
