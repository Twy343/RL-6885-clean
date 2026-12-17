"""Paired comparisons on disjoint decision panels and held-out tasks."""

import sys
from itertools import product

import numpy as np

from replay_core import STAGE, pin, save_csv
from report_bench import BLOCKS, EPS, HOLDOUT, TEST_PARTS, frozen, load
from report_overlap import DEMAND
from report_record_results import GRAPHS, graph
from report_stats import add, compare_outputs, distribution, primary, samples, summary


def collect(spec):
    frozen(spec)
    z = spec.choose(load(spec, False))
    with np.load(STAGE / (spec.NAME + "_choices.npz")) as saved:
        assert all(np.array_equal(saved[k], x) for k, x in z.items())
    test = load(spec, True)
    assert test.shape == (HOLDOUT, 3, 2, len(spec.ARMS))
    np.savez_compressed(
        STAGE / (spec.NAME + "_return.npz"), data=test, ids=spec.TEST + np.arange(HOLDOUT)
    )
    return z, test


def finish(spec, tables, verify):
    name = spec.NAME
    files = [name + x for x in ("_choices.npz", "_choices.sha256", "_return.npz")]
    for key, rows in tables.items():
        path = STAGE / f"{name}_{key}.csv"
        save_csv(path, rows)
        files.append(path.name)
        print(key, len(rows))
        if key == "primary":
            for r in rows:
                print(r["demand"], r["contrast"], r["mean"], r["lo"], r["hi"], r["passed"])
    if verify:
        for key, n in (("panel", spec.PARTS), ("test", TEST_PARTS)):
            files.extend(f"{name}_{key}_{i:02d}.npz" for i in range(n))
        compare_outputs(name, files)


def binary(p, a, b):
    diff = b - a
    return (
        a + p * diff,
        np.maximum(diff, 0) - p * diff,
        p * (diff < -EPS) + (1 - p) * (diff > EPS),
    )


def h_results(spec, z, test):
    rng = np.random.default_rng(688659)
    wp = distribution(BLOCKS, rng)
    wl = distribution(HOLDOUT, rng)
    assert np.array_equal(z["picked"], z["scores"] > EPS)
    truth = samples(test, wl)
    margins = samples(z["scores"][:, -1], wp)
    tests, effects, rules, scores, changes = [], [], [], [], []
    first = 0
    for w in spec.SIZES:
        last = first + spec.WIDTH // w
        v = z["picked"][:, first:last]
        pick = samples(v.mean(axis=1), wp)
        tie = samples(z["ties"][:, first:last].mean(axis=1), wp)
        mismatch = samples((v != v[..., 1:2]).mean(axis=1), wp)
        if w == 16:
            small = pick.copy()
        for d, g in product(range(3), range(3)):
            label = dict(demand=DEMAND[d], graph=GRAPHS[g])
            a, b = truth[:, d, :, 0], truth[:, d, :, 1]
            adv = b - a
            for j, name in enumerate(spec.RULES):
                key = dict(**label, width=w, rule=name)
                p = pick[:, d, :, j]
                value, regret, wrong = binary(p, a, b)
                row = dict(**key)
                for field, x in (
                    ("select", p),
                    ("tie", tie[:, d, :, j]),
                    ("return", value),
                    ("gain", p * adv),
                    ("regret", regret),
                    ("error", wrong),
                ):
                    add(row, field, graph(x, g))
                rules.append(row)
                if w == 256:
                    s = margins[:, d, :, j]
                    be = name in ("ibes", "exact_be")
                    row = dict(
                        **label,
                        rule=name,
                        units="negative_loss_margin" if be else "return_margin",
                        **summary(graph(s, g)),
                    )
                    add(row, "advantage", graph(adv, g))
                    add(row, "gap", graph(a, g))
                    if not be:
                        add(row, "bias", graph(s - adv, g))
                    else:
                        row.update(bias_mean="", bias_lo="", bias_hi="")
                    scores.append(row)
                    ds = p - small[:, d, :, j]
                    delta = graph(ds * adv, g)
                    row = dict(**label, rule=name, **summary(delta))
                    add(row, "selection", graph(ds, g))
                    changes.append(row)
                    if (d, g) == (0, 2) and j < 2:
                        tests.append(
                            primary(
                                dict(demand=DEMAND[d], contrast=name + "_256_minus_16"),
                                delta,
                                "negative" if j == 0 else "positive",
                                17,
                            )
                        )
                if j != 1:
                    dp = pick[:, d, :, 1] - p
                    delta = graph(dp * adv, g)
                    row = dict(**key, **summary(delta))
                    add(row, "selection", graph(dp, g))
                    add(row, "disagree", graph(mismatch[:, d, :, j], g))
                    effects.append(row)
                    if w == 256 and j < 6 and g == 2:
                        tests.append(
                            primary(
                                dict(demand=DEMAND[d], contrast="exclude_minus_" + name),
                                delta,
                                "either",
                                17,
                            )
                        )
        first = last
    assert first == z["picked"].shape[1] and len(tests) == 17
    return dict(primary=tests, rules=rules, effects=effects, scores=scores, changes=changes)


def i_results(spec, z, test):
    rng = np.random.default_rng(688660)
    wp = distribution(BLOCKS, rng)
    wl = distribution(HOLDOUT, rng)
    truth = samples(test, wl)
    val = samples(z["scores"], wp)
    tests, arms, outcomes, contrasts, choices, pairs = [], [], [], [], [], []
    # Work on one candidate set at a time to keep peak memory low.
    for j, arm in enumerate(spec.ARMS):
        for d, g in product(range(3), range(3)):
            v = truth[:, d, :, j]
            row = dict(demand=DEMAND[d], graph=GRAPHS[g], arm=arm, **summary(graph(v, g)))
            rel = graph(v - truth[:, d, :, 0], g)
            add(row, "gain", rel)
            arms.append(row)
            if g == 2 and arm in ("ps", "evb_f"):
                tests.append(
                    primary(dict(demand=DEMAND[d], contrast=arm + "_minus_gap"), rel, "either", 12)
                )

    for k, (label, indices) in enumerate(spec.PAIRS.items()):
        pick = z["picked"][..., k]
        prob = samples(np.stack([pick == j for j in indices], axis=-1).astype(float), wp)
        assert np.max(abs(prob.sum(axis=-1) - 1)) < 1e-12
        ties = samples(z["ties"][..., k].astype(float), wp)
        changed = samples((pick != pick[..., :1]).astype(float), wp)
        for d in range(3):
            v = truth[:, d][:, :, list(indices)]
            best = v.max(axis=2)
            v0 = (prob[:, d, :, 0] * v).sum(axis=2)
            for g in range(3):
                tag = dict(demand=DEMAND[d], graph=GRAPHS[g], candidates=label)
                if len(indices) == 2:
                    a, b = indices
                    x = graph(v[:, :, 1] - v[:, :, 0], g)
                    pairs.append(dict(**tag, left=spec.ARMS[b], right=spec.ARMS[a], **summary(x)))
                for m, rule in enumerate(spec.RULES):
                    meta = dict(**tag, rule=rule)
                    p = prob[:, d, :, m]
                    expected = (p * v).sum(axis=2)
                    error = (p * (v < best[..., None] - EPS)).sum(axis=2)
                    row = dict(**meta)
                    for field, x in (
                        ("return", expected),
                        ("regret", best - expected),
                        ("error", error),
                        ("tie", ties[:, d, :, m]),
                        ("gain", expected - truth[:, d, :, 0]),
                    ):
                        add(row, field, graph(x, g))
                    outcomes.append(row)
                    for idx, arm in enumerate(indices):
                        choices.append(
                            dict(**meta, arm=spec.ARMS[arm], **summary(graph(p[:, :, idx], g)))
                        )
                    if not m:
                        continue
                    gain = graph(expected - v0, g)
                    row = dict(**meta, **summary(gain))
                    add(row, "disagree", graph(changed[:, d, :, m], g))
                    if len(indices) == 2:
                        a, b = indices
                        score = val[:, d, :, :, b] - val[:, d, :, :, a]
                        shift = graph(score[:, :, 0] - score[:, :, m], g)
                        add(row, "inflation", shift)
                        add(row, "full_margin", graph(score[:, :, 0], g))
                        add(row, "margin", graph(score[:, :, m], g))
                        if g == 2 and label == "evb" and m in (1, 2):
                            c = (
                                "exclude_minus_full_return"
                                if m == 1
                                else "full_minus_chronological_score"
                            )
                            tests.append(
                                primary(
                                    dict(demand=DEMAND[d], contrast=c),
                                    gain if m == 1 else shift,
                                    "either" if m == 1 else "positive",
                                    12,
                                )
                            )
                    else:
                        for key in ("inflation", "full_margin", "margin"):
                            for field in ("mean", "lo", "hi"):
                                row[key + "_" + field] = ""
                    contrasts.append(row)
    assert len(tests) == 12
    return dict(
        primary=tests, arms=arms, rules=outcomes, choices=choices, contrasts=contrasts, pairs=pairs
    )


if __name__ == "__main__":
    pin()
    study, mode = sys.argv[1].split("_")
    assert mode in ("report", "verify")
    if study == "h":
        import report_h as module

        method = h_results
    else:
        assert study == "i"
        import report_i as module

        method = i_results
    data, holdout = collect(module)
    finish(module, method(module, data, holdout), mode == "verify")
