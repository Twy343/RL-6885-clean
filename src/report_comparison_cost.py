"""Single-thread reference timings. No reuse across requests or alternative beliefs."""

import sys
from time import process_time_ns

import numpy as np

from replay_core import STAGE, pin, rng_for, save_csv
from replay_graph import graph_setup, rollout
from replay_model import GAMMA, policy
from report_bench import events
from report_h import RULES, Bellman, split
from report_i import ARMS, Schedules
from report_overlap import PROCESSES


def repair(c, n, key, arm):
    q = np.array(c.q)
    t, r, safe = c.ev.oracle.trans, np.array(c.m.reward), np.array(c.m.safe)
    if arm < 2:
        ends = list(c.gap[2:])
        if key and arm == 1:
            ends.remove(key)
            ends.insert(0, key)
        for s in ((list(c.mid) + ends) * 2)[:n]:
            q[s] = r[s] + t[s] @ np.maximum(q, safe)
    else:
        target = r + t @ np.maximum(q, safe)
        if arm > 2:
            start = np.zeros(48)
            start[32:] = 1 / 16
            if arm == 4 and key:
                start *= 0.25
                start[key] += 0.75
            dirty = True
        for _ in range(n):
            residual = abs(target - q)
            if arm == 2:
                s = np.argmax(residual)
            else:
                if dirty:
                    a = np.eye(48) - t * (q >= safe)[:, None]
                    need = np.maximum(np.linalg.solve(a.T, start), 0.0)
                gain = np.where((q < safe) != (target < safe), abs(target - safe), 0.0)
                ranks = need * gain
                s = np.argmax(np.where(ranks == ranks.max(), residual, -1.0))
                dirty = (target[s] < safe[s]) != (q[s] < safe[s])
            change = max(target[s], safe[s]) - max(q[s], safe[s])
            q[s] = target[s]
            target += change * t[:, s]
    return q, policy(q, safe)


def estimate(c, bank, q):
    v = np.append(np.maximum(q, c.m.safe), 0.0)
    delta = (c.m.reward - q)[:, None] + GAMMA * v[bank.dest]
    train = delta[:, :8].mean(axis=1)
    group = (np.bincount(bank.group, weights=train) / 16)[bank.group]
    fit = min((group, train), key=lambda pred: np.square(pred[:, None] - delta[:, 8:]).sum())
    return np.mean(fit * (2 * train - fit))


def evaluate(c, code):
    a, b, _ = c.ev.oracle.system(code)
    return np.linalg.solve(a, b)


def score(c, design, tape, fixed, method):
    # Time incremental validation once both full-history candidates are supplied.
    rng = rng_for("cost-draw", *design)
    bank = Bellman(c, *design[:2]) if method == "ibes" else None
    total = 0.0
    for (n, pool, target, kernel), ((qa, a), (qb, b)) in zip(tape, fixed, strict=True):
        if method == "ibes":
            total += estimate(c, bank, qa) - estimate(c, bank, qb)
        elif method == "kernel":
            total += (evaluate(c, b) - evaluate(c, a))[list(kernel)].mean()
        elif method == "ssr4":
            for _ in range(4):
                if len(pool) > 1:
                    key, held = split(pool, rng, False)
                    _, b = repair(c, n, key, 1)
                    start = held[0]
                else:
                    start = rng.randrange(32, 48)
                x, y = rollout(c, start, [a, b], [], rng)
                total += (y - x) / 4
        else:
            source = pool[:-1] if method == "exclude" else pool
            start = (
                target
                if method == "chronological"
                else (rng.choice(source) if source else rng.randrange(32, 48))
            )
            x, y = rollout(c, start, [a, b], [], rng)
            total += y - x
    return total


def benchmark(i, j):
    f = j // 4 % 2
    design = (i, f, PROCESSES[j % 4], 0)
    tape = list(events(design))
    methods = list(RULES[:6]) + list(ARMS[:5])
    for g, c in enumerate(graph_setup(i, f)):
        times = {m: [] for m in methods}
        schedules = Schedules(c, False)
        r = rng_for("cost-order", *design, g)
        args = [(n, pool[-1] if pool else 0) for n, pool, _, _ in tape]
        fixed = [[repair(c, n, y, k) for k in (0, 1)] for n, y in args]
        bank = Bellman(c, i, f)
        for (n, y), (a, b) in zip(args, fixed, strict=True):
            delta = estimate(c, bank, a[0]) - estimate(c, bank, b[0])
            ref = bank.scores(0, n, False)[0] - bank.scores(y, n, False)[0] if 32 < n < 48 else 0.0
            assert abs(delta - ref) < 1e-12
        expected = [schedules.policies(n, y)[:5] for n, y in args]
        for rep in range(4):
            for m in r.sample(methods, len(methods)):
                if m in RULES:
                    begin = process_time_ns()
                    x = score(c, design, tape, fixed, m)
                    elapsed = process_time_ns() - begin
                    assert np.isfinite(x)
                else:
                    k = ARMS.index(m)
                    begin = process_time_ns()
                    policies = [repair(c, n, y, k)[1] for n, y in args]
                    elapsed = process_time_ns() - begin
                    assert policies == [p[k] for p in expected], (design, g, m)
                if rep:
                    times[m].append(elapsed / 1e6)
        for m, values in times.items():
            yield dict(
                layout=i,
                fit=f,
                graph=("away", "home")[g],
                process=design[2],
                writes=sum(a[0] for a in args),
                study="h" if m in RULES else "i",
                method=m,
                ms1=values[0],
                ms2=values[1],
                ms3=values[2],
                median_ms=np.median(values),
            )


if __name__ == "__main__":
    pin()
    label = sys.argv[1]
    assert label in ("first", "second")
    rows = [r for j in range(24) for r in benchmark(8500000 + j, j)]
    save_csv(STAGE / f"cost_{label}.csv", rows)
    summary = []
    for m in RULES[:6] + ARMS[:5]:
        x = [r["median_ms"] for r in rows if r["method"] == m]
        assert len(x) == 48
        q = np.percentile(x, [25, 50, 75])
        summary.append(dict(method=m, q1=q[0], median=q[1], q3=q[2]))
        print(m, q)
    save_csv(STAGE / f"time_{label}.csv", summary)
