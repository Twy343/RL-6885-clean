"""Separate a change in entrance ordering from moving the same writes earlier."""

import sys

import numpy as np

from replay_core import STAGE, pin, save_csv
from report_prefix import read
from report_prefix_results import CUTS, FEES, LAWS, row, stream
from report_release import ORDERS, PARTS, START, N, validate
from report_stats import compare_outputs, primary, summary


def analyze(v, u):
    validate(v, u)
    tests, totals, changes, curve, thresholds = [], [], [], [], []
    z = stream(v, 688653)
    for c, label in enumerate(FEES):
        pairs = [
            (4 + c, 2 + c),
            (4 + c, 6 + c),
            (4 + c, 0),
            (6 + c, 2 + c),
            (1, 0),
            (2 + c, 1),
            (4, 2),
        ]
        if c:
            pairs.append((4, 5))
        pairs = list(dict.fromkeys(pairs))
        for law, keep in LAWS.items():
            x = v[:, c][:, :, keep].mean(axis=2)
            y = z[:, c][:, :, keep].mean(axis=2)
            for j, key in enumerate(ORDERS):
                totals.append(
                    dict(
                        fees=label,
                        law=law,
                        order=key,
                        **summary(y[:, j]),
                        unfinished=u[:, j][:, keep].mean(),
                    )
                )
            for a, b in pairs:
                meta = dict(fees=label, law=law, left=ORDERS[a], right=ORDERS[b])
                change = y[:, a] - y[:, b]
                changes.append(row(meta, change, x[:, a] - x[:, b]))
                if law == "uniform" and ((a, b) in pairs[:3] or (a, b) == (4, 5)):
                    sign = "positive" if (a, b) in pairs[:2] else "either"
                    tests.append(primary(meta, change, sign, 7))
        for j in sorted({1, 2 + c, 4, 4 + c, 6 + c}):
            diff = z[:, c, j] - z[:, c, 0]
            for t, cutoff in enumerate(CUTS):
                curve.append(
                    dict(
                        fees=label,
                        cutoff=cutoff,
                        order=ORDERS[j],
                        unfinished=u[:, j, t].mean(),
                        **summary(diff[:, t]),
                    )
                )
            if j not in (2 + c, 4 + c, 4):
                continue
            a, b = diff.mean(axis=1), diff[:, -1]
            ok = (a < 0) & (b > 0)
            record = dict(
                fees=label,
                order=ORDERS[j],
                uniform=a[0],
                full=b[0],
                rising=ok[3:].mean(),
                threshold="",
                lo="",
                hi="",
            )
            if ok[0] and record["rising"] >= 0.975:
                good = ok[3:]
                roots = -a[3:][good] / (b[3:][good] - a[3:][good])
                lo, hi = np.quantile(roots, [0.025, 0.975])
                record.update(threshold=-a[0] / (b[0] - a[0]), lo=lo, hi=hi)
            thresholds.append(record)
    assert len(tests) == 7
    return dict(primary=tests, returns=totals, effects=changes, curve=curve, threshold=thresholds)


def main(verify):
    v, u, codes = read(STAGE, START, N, PARTS, "release")
    units = STAGE / "release_units.npz"
    np.savez_compressed(
        units,
        ids=np.arange(START, START + N),
        codes=codes,
        **{law: v[..., keep].mean(axis=-1) for law, keep in LAWS.items()},
    )
    files = [units.name]
    for name, rows in analyze(v, u).items():
        path = STAGE / f"release_{name}.csv"
        save_csv(path, rows)
        files.append(path.name)
        if name == "primary":
            print(
                "Release tests",
                [(r["fees"], r["left"], r["right"], r["mean"], r["passed"]) for r in rows],
            )
    if verify:
        compare_outputs("release", files + [f"release_{i:02d}.npz" for i in range(PARTS)])


if __name__ == "__main__":
    pin()
    main(sys.argv[1] == "verify")
