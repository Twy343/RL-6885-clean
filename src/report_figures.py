"""Generate the six static report figures from the verified, unrounded tables."""

import csv
import os
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import PercentFormatter

from replay_core import STAGE, pin

BASE = Path(os.environ.get("REPORT_ARCHIVE", "results/report"))
INK, NOTE, LIGHT = "#152D43", "#435C71", "#DCE5EB"
BLUE, ORANGE, GREEN, PLUM = "#146499", "#BA491D", "#007364", "#704A88"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "font.size": 10.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": LIGHT,
        "axes.labelpad": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": NOTE,
        "ytick.color": NOTE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)


@lru_cache(None)
def read(key):
    with (BASE / (key + ".csv")).open() as source:
        return list(csv.DictReader(source))


def rows(key, **fields):
    return [r for r in read(key) if all(r[k] == str(v) for k, v in fields.items())]


def one(key, **fields):
    (exact,) = rows(key, **fields)
    return exact


def vals(row, prefix="", scale=1):
    return np.array([float(row[prefix + s]) * scale for s in ("mean", "lo", "hi")])


def dot(ax, location, y, color, marker="o", horizontal=False):
    m, lo, hi = y
    err = np.array([[m - lo], [hi - m]])
    ax.errorbar(
        *((m, location) if horizontal else (location, m)),
        **({"xerr": err} if horizontal else {"yerr": err}),
        fmt=marker,
        color=color,
        markersize=7,
        capsize=3.5,
        linewidth=1.7,
        markeredgecolor=color,
        markerfacecolor="white",
        markeredgewidth=1.8,
        zorder=4,
    )


def sheet(i, title, note):
    fig = plt.figure(figsize=(12, 5.8), facecolor="white")
    fig.text(0.045, 0.936, "ADVANCE REPLAY    /    " + i, color=GREEN, size=10, weight="bold")
    fig.text(0.045, 0.856, title, size=18.5, weight="bold")
    fig.add_artist(Line2D([0.045, 0.96], [0.079, 0.079], color=LIGHT, lw=1))
    fig.text(0.045, 0.033, note, size=9.4, color=NOTE)
    return fig


def panel(f, left, width, title, bottom=0.235, top=0.721, axis="y"):
    ax = f.add_axes([left, bottom, width, top - bottom])
    ax.set_title(title, loc="left", fontweight="bold", size=11.7, pad=13, color=INK)
    ax.grid(axis=axis, color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left" if axis == "y" else "bottom"].set_visible(False)
    return ax


def labels(f, y, items):
    for x, text, color in items:
        f.text(x, y, text, color=color, weight="bold", size=10.3)


def protocol():
    f = sheet(
        "01     STUDY DESIGN",
        "How a past request can help grade its own prediction",
        "Illustrative history with distinct successors. Duplicates remain in the pool. All evaluations compare the same interrupted policies.",
    )
    a = f.add_axes([0.03, 0.11, 0.94, 0.71])
    a.set(xlim=(0, 100), ylim=(0, 38))
    a.axis("off")

    def text(x, y, label, color=INK, size=11, bold=False, ha="left"):
        a.text(
            x,
            y,
            label,
            ha=ha,
            va="center",
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    def box(x, y, w, h, face, border="none"):
        a.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=border, lw=1.1))

    def arrow(start, end, color=NOTE):
        a.add_patch(
            FancyArrowPatch(start, end, arrowstyle="-|>", color=color, mutation_scale=12, lw=1.4)
        )

    text(1.5, 35.7, "1   Plan before the next request", GREEN, 12.6, True)
    text(52, 35.7, "2   Score the same plans on different starts", GREEN, 12.6, True)
    a.plot([49, 49], [8.5, 36.5], color=LIGHT)
    text(1.5, 32.2, "One entrance leads to a cell in each room.", NOTE)
    for x, room, cell in ((2, "Room 1", (3, 1)), (33, "Room 2", (0, 2))):
        for i in range(4):
            for j in range(4):
                face = BLUE if (i, j) == cell else "#E1ECF3"
                box(x + i * 2.75, 18.2 + j * 2.75, 2.52, 2.52, face)
        text(x + 5.4, 16.4, room, NOTE, 10, ha="center")
    box(17.6, 21.3, 10.1, 4, "#D9F1EA")
    text(22.65, 23.3, "Entry D", GREEN, 10.7, True, "center")
    arrow((17.5, 23.3), (12.9, 22.3))
    arrow((27.8, 23.3), (33.1, 25.1))
    text(1.5, 12.9, "Gap repairs near-ties first. Forecast moves its", size=10.7)
    text(1.5, 10.7, "predicted entrance to the front of that pass.", size=10.7)
    text(52, 32.2, "Earlier successors of the current request A", NOTE)
    for x, s in zip((52, 62, 72), ("B", "C", "D")):
        box(x, 26.4, 8.5, 4, "#FBEBE2" if s == "D" else "#E1ECF3")
        text(x + 4.25, 28.4, "A → " + s, ORANGE if s == "D" else INK, 11, True, "center")
    text(82.5, 28.4, "Copy latest D", ORANGE, 10.5, True)
    for y, action, pool, hit, color in (
        (21.8, "Remove C", "B    D", "1 in 2", ORANGE),
        (17.7, "Remove D", "B    C", "0 in 2", BLUE),
    ):
        text(52, y, action, color, 11.3, True)
        box(66, y - 1.6, 10, 3.2, "#EFF4F7")
        text(71, y, pool, INK, 11, True, "center")
        arrow((77, y), (80, y))
        text(81, y, hit + " starts at D", color, 10.6, True)
    text(52, 12.9, "The actual next request stays hidden until", size=10.7)
    text(52, 10.7, "the interrupted policies are fixed.", size=10.7)
    box(1.5, 0.8, 97, 6.3, "#ECF4F5")
    for x, step in (
        (3, "Observe prefix"),
        (25, "Run 24–72 backups"),
        (52, "Freeze panel choice"),
        (78, "Test on new tasks"),
    ):
        text(x, 4.9, step, INK, 10.5, True)
    for x in (19, 46, 72):
        arrow((x, 4.9), (x + 4, 4.9))
    text(
        3,
        2.32,
        "One backup updates one state. A state may be updated twice. Each deployment task contains 16 requests.",
        NOTE,
        9.1,
    )
    return f


def identity():
    f = sheet(
        "02     RECORD IDENTITY",
        "The effect of removing a record follows the prediction across ages",
        "Change = remove copy minus remove comparison. Independent demand uses 99.17% intervals, mixture uses pointwise 95%. Returns sum 16 requests.",
    )
    a = panel(f, 0.139, 0.33, "Change in validation margin", axis="x")
    b = panel(f, 0.59, 0.355, "Change in held-out return", axis="x")
    labels(
        f,
        0.107,
        [(0.252, "○  Uniform independent", BLUE), (0.545, "◇  Two-thirds structured", ORANGE)],
    )
    for ax, lim, xt in (
        (a, (-82, 5), [-80, -60, -40, -20, 0]),
        (b, (-6.2, 6.2), [-6, -3, 0, 3, 6]),
    ):
        ax.set_xlim(*lim)
        ax.set_ylim(-0.5, 2.55)
        ax.set_xticks(xt)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks([2, 1, 0], ["Latest", "Second latest", "Random age"] if ax == a else [""] * 3)
        ax.set_xlabel("Return units × 1,000")
    for j, pred in enumerate(("latest", "second", "random")):
        for d, offset, col, mark in (("iid", 0.13, BLUE, "o"), ("mix", -0.13, ORANGE, "D")):
            row = one(
                "record_effects",
                graph="pooled",
                scoring="episode",
                demand=d,
                predictor=pred,
                control="other",
            )
            for ax, label, field in ((a, "score", "score_"), (b, "return", "")):
                point = (
                    vals(one("record_primary", predictor=pred, outcome=label), scale=1000)
                    if d == "iid"
                    else vals(row, field, 1000)
                )
                dot(ax, 2 - j + offset, point, col, mark, True)
    return f


def retention():
    f = sheet(
        "03     CONTROLLED REUSE",
        "More validation tasks can reinforce the wrong choice",
        "Scores average over starts and trajectories. Whiskers show 99.17% intervals. Retention is the chance of keeping the copied record in the pool.",
    )
    a = panel(f, 0.075, 0.254, "Validation margin × 1,000")
    b = panel(f, 0.399, 0.238, "Forecast selected")
    c = panel(f, 0.716, 0.236, "Return change × 1,000")
    a.axhline(0, lw=1, color=INK)
    a.axvline(9, color=NOTE, ls=":", lw=1.2)
    for g, col, marker, label in (("away", BLUE, "o", "Away"), ("home", ORANGE, "s", "Home")):

        def score(k):
            return float(one("size_scores", graph=g, scoring="integrated", rule=k)["mean"])

        p = np.linspace(0, 0.20)
        a.plot(
            100 * p,
            1000 * (score("zero") * (1 - p) + score("all") * p),
            color=col,
            lw=2.4,
            label=label,
        )
        dot(a, 9, vals(one("size_primary", graph=g, outcome="nine_score"), scale=1000), col, marker)
    a.legend(loc="upper left", fontsize=9.5)
    a.set_xticks([0, 5, 9, 15, 20])
    a.set(xlim=(0, 20), ylim=(-9, 10), xlabel="Copy retention (%)")
    a.set_yticks([-8, -4, 0, 4, 8])
    c.axhline(0, lw=1, color=INK)
    for j, (k, label, col, mark) in enumerate(
        (("zero", "0%", GREEN, "o"), ("quarter", "25%", PLUM, "s"))
    ):
        data = rows("size_rates", graph="pooled", scoring="integrated", rule=k)
        b.plot(
            range(4),
            [float(r["select_mean"]) for r in data],
            lw=2.3,
            marker=mark,
            markersize=6,
            color=col,
            label=label + " retained",
        )
        row = one("size_primary", outcome=k + "_256_minus_16")
        dot(c, j, vals(row, scale=1000), col, mark)
        c.text(
            j,
            0.32 if j == 0 else -0.40,
            f"{1000 * float(row['mean']):+.2f}",
            ha="center",
            color=col,
            size=11.2,
            weight="bold",
        )
    b.set_xticks(range(4), [4, 16, 64, 256])
    b.set(xlabel="Validation tasks", ylim=(-0.02, 1.07))
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="center right", fontsize=9.3)
    c.set_xticks([0, 1], ["0% retained", "25% retained"])
    c.set(ylim=(-2.45, 2.45), xlim=(-0.53, 1.53), xlabel="256 tasks minus 16")
    return f


def length():
    f = sheet(
        "04     WHOLE HISTORY",
        "Longer histories dilute the advantage of grading on past requests",
        "Lines use the 48-request study (95% bands). Points use fresh layouts (99.17% intervals). The matching pool retains every record.",
    )
    a = panel(f, 0.084, 0.48, "Predicted and measured validation margins × 1,000")
    b = panel(f, 0.669, 0.275, "Effect of more tasks")
    a.axhline(0, color=INK, lw=1)
    a.axvline(448, ls=":", color=NOTE, linewidth=1)
    for label, name, col, mark in (("Away", "away", BLUE, "o"), ("Home", "home", ORANGE, "s")):
        series = rows("length_predictions", graph=name)
        h = np.array([int(x["history"]) for x in series])
        values = np.array([vals(x, scale=1000) for x in series])
        a.fill_between(h, values[:, 1], values[:, 2], color=col, alpha=0.16, lw=0)
        cross = one("length_roots", graph=name)["first_nonpositive"]
        a.plot(h, values[:, 0], lw=2.2, color=col, label=label + " · crosses at " + cross)
        for n in (448, 1536):
            p = one("length_primary", history=n, graph=name)
            dot(a, n, vals(p, scale=1000), col, mark)
    a.set_xscale("log")
    a.set_xlim(185, 1720)
    a.set_ylim(-8, 11)
    a.set_xticks([192, 288, 448, 672, 1024, 1536], ["192", "288", "448", "672", "1,024", "1,536"])
    a.set_xlabel("Warm requests per task (log scale)")
    a.minorticks_off()
    a.legend(loc="upper right", fontsize=10)
    b.axhline(0, color=INK, lw=1)
    for j, (n, col) in enumerate(((48, ORANGE), (1536, GREEN))):
        y = vals(one("length_primary", history=n, graph="pooled"), scale=1000)
        dot(b, j, y, col, ("s", "o")[j])
        b.text(j + 0.17, y[0], f"{y[0]:+.2f}", color=col, fontsize=11.6, weight="bold", va="center")
    b.set(xlim=(-0.48, 1.72), xlabel="Warm requests per task")
    b.set_xticks([0, 1], ["48", "1,536"])
    b.set_ylabel("Return change × 1,000")
    b.margins(y=0.22)
    labels(
        f,
        0.107,
        [
            (0.098, "Averaged over restart, cutoff and trajectory", NOTE),
            (0.656, "256 vs 16 tasks  ·  single episodes", NOTE),
        ],
    )
    return f


def transfer():
    f = sheet(
        "05     DEMAND AND DEPLOYMENT",
        "Optimistic validation does not settle which scheduler to use",
        "Left and center use three-record logs. Right uses 520 held-out user-days with simulated rewards. Whiskers show adjusted intervals except shuffled (95%).",
    )
    a = panel(f, 0.079, 0.245, "Validation margin")
    b = panel(f, 0.406, 0.23, "Remove all overlap")
    c = panel(f, 0.715, 0.235, "Forecast minus gap")
    a.axhline(0, color=INK, lw=1)
    b.axhline(0, color=INK, lw=1)
    for j, (d, name, col, sym) in enumerate(
        (
            ("iid", "Uniform", BLUE, "o"),
            ("hot", "Popular", GREEN, "^"),
            ("mix", "Mixed", ORANGE, "s"),
        )
    ):
        series = [
            one(
                "overlap_rules", demand=d, scoring="episode", graph="pooled", rule="shared" + str(k)
            )
            for k in range(4)
        ]
        a.plot(
            range(4),
            [float(r["score_mean"]) for r in series],
            c=col,
            marker=sym,
            markersize=6,
            lw=2.1,
            label=name,
        )
        r = one("overlap_primary", demand=d, outcome="zero_minus_full_return")
        dot(b, j, vals(r, scale=1000), col, sym)
    a.set_xticks(range(4))
    a.set(xlim=(-0.22, 3.22), ylim=(-0.025, 0.18), xlabel="Records shared out of three")
    a.legend(loc="upper left", ncol=1, fontsize=8.9, handlelength=1.4, borderpad=0.2)
    b.set_xticks(range(3), ["Uniform", "Popular", "Mixed"], fontsize=9.5)
    b.set(xlim=(-0.5, 2.5), ylim=(-10, 15), xlabel="Change in return × 1,000")
    for j, (timeline, col, mark) in enumerate((("observed", BLUE, "o"), ("shuffled", PLUM, "s"))):
        p = (
            vals(one("traffic_primary", test="forecast_minus_gap"))
            if j == 0
            else vals(
                one("traffic_rules", order=timeline, graph="pooled", rule="chronological"),
                "advantage_",
            )
        )
        dot(c, j, p, col, mark)
        c.text(j, p[1] - 0.009, f"{p[0]:+.3f}", ha="center", va="top", color=col, weight="bold")
    c.set_xticks([0, 1], ["Observed", "Shuffled"])
    c.set(xlim=(-0.58, 1.58), ylim=(0, 0.12), xlabel="Held-out trace order")
    labels(
        f,
        0.108,
        [
            (0.09, "Uniform and popular requests are both independent.", NOTE),
            (0.677, "Both deletion rules always selected forecast.", NOTE),
        ],
    )
    return f


def interrupt():
    f = sheet(
        "06     INTERRUPTION",
        "The 80-backup advantage reverses under random interruption",
        "Separate planning experiment. Curves show mean differences from the grouped middle pass on 2,048 layouts. Shading gives pointwise 95% intervals.",
    )
    for j, (fee, label, original, early) in enumerate(
        (
            ("free", "No fees", "before", "early_before"),
            ("rank", "Rank fees", "after_home", "early_home"),
        )
    ):
        a = panel(f, 0.096 + j * 0.46, 0.382, label)
        a.axhline(0, color=INK, lw=1)
        a.axvline(48, color=NOTE, ls=":", lw=1.2)
        a.axvspan(64, 80, color="#EDF5F2", lw=0, zorder=-2)
        for name, col, style, key in (
            (original, ORANGE, "-", "Original"),
            (early, GREEN, "--", "Earlier writes"),
        ):
            data = rows("release_curve", order=name, fees=fee)
            x = np.array([int(r["cutoff"]) for r in data])
            assert list(x) == list(range(32, 81))
            y = np.array([vals(r) for r in data])
            a.fill_between(x, y[:, 1], y[:, 2], color=col, alpha=0.22, linewidth=0)
            a.plot(x, y[:, 0], color=col, ls=style, lw=2.5, label=key)
        a.set(xlim=(32, 80), ylim=(-1.2, 0.15), xlabel="Backups before interruption")
        a.set_xticks([32, 40, 48, 56, 64, 72, 80])
        if j == 0:
            a.set_ylabel("Return relative to middle")
            a.legend(loc="lower right", fontsize=10)
        a.text(72, -0.16, "Same policies\nfrom here", ha="center", color=NOTE, size=9.1)
        z = one("release_threshold", fees=fee, order=early)
        f.text(
            0.104 + j * 0.46,
            0.107,
            f"Earlier writes   ·   uniform {float(z['uniform']):+.3f}    /    full {float(z['full']):+.3f}",
            weight="bold",
            color=GREEN,
            size=10,
        )
    return f


if __name__ == "__main__":
    pin()
    options = {
        "01_design": protocol,
        "02_identity": identity,
        "03_retention": retention,
        "04_history": length,
        "05_demand": transfer,
        "06_interruption": interrupt,
    }
    mode = sys.argv[1]
    assert mode in ("preview", "all")
    dest = STAGE / ("report_figures.pdf" if mode == "all" else "preview.pdf")
    with PdfPages(
        dest, metadata={"Title": "Advance replay | Report figures", "CreationDate": None}
    ) as pdf:
        for name, render in options.items():
            if (
                mode == "preview"
                and name == "04_history"
                and not (BASE / "length_primary.csv").exists()
            ):
                continue
            figure = render()
            figure.canvas.draw()
            pdf.savefig(figure)
            figure.savefig(STAGE / (name + ".png"), dpi=160)
            figure.savefig(STAGE / ("preview_" + name + ".png"), dpi=88)
            plt.close(figure)
            print(name)
