"""Render the paper's figures and table bodies from the release CSV files."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)
INK = "#172D3D"
BLUE = "#165E9F"
TEAL = "#007B70"
RED = "#AC441B"
NEUTRAL = "#596677"
GRID = "#D6DEE3"
DEMAND = {"iid": "Uniform", "mix": "Mixture", "hot": "Skew"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 8,
        "axes.titlesize": 8.7,
        "axes.titleweight": "bold",
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "grid.linewidth": 0.55,
        "grid.color": GRID,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)


def rows(name, **filters):
    with (DATA / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def one(name, **filters):
    matches = rows(name, **filters)
    if len(matches) != 1:
        raise ValueError((name, filters, len(matches)))
    return matches[0]


def points(r, prefix="", scale=1):
    return np.array([float(r[prefix + x]) for x in ("mean", "lo", "hi")]) * scale


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def history():
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.73, 2.02))
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.215, top=0.77, wspace=0.29)
    left.set_title("A   More validation tasks", loc="left", pad=19)
    right.set_title("B   Longer request histories", loc="left", pad=19)
    for ax, note in zip((left, right), ("Forecast selected (%)", "Forecast − Gap score  (×10⁻³)")):
        ax.text(0, 1.055, note, transform=ax.transAxes, fontsize=7.6)
        ax.grid(axis="y")
    for key, label, color, marker, ls in [
        ("quarter", "25% kept", RED, "o", "-"),
        ("nine", "9% kept", NEUTRAL, "^", ":"),
        ("zero", "0% kept", TEAL, "s", "--"),
    ]:
        samples = [
            one("report/size_rates", rule=key, width=n, graph="pooled", scoring="integrated")
            for n in [4, 16, 64, 256]
        ]
        m, lo, hi = np.stack([points(r, "select_", 100) for r in samples]).T
        left.errorbar(
            range(4),
            m,
            (m - lo, hi - m),
            color=color,
            marker=marker,
            ms=3.8,
            linestyle=ls,
            lw=1.2,
            capsize=2,
            elinewidth=0.9,
        )
        left.text(3.13, m[-1], label, va="center", ha="left", fontsize=7.2, color=color)
    left.set(
        xlim=(-0.12, 4.45), ylim=(-4, 105), yticks=[0, 25, 50, 75, 100], xlabel="Tasks per panel"
    )
    left.set_xticks(range(4), ["4", "16", "64", "256"])
    right.axhline(0, color=INK, lw=0.75)
    for key, color, marker, ls in (("away", BLUE, "o", "-"), ("home", RED, "s", "--")):
        data = [r for r in rows("report/length_predictions", graph=key) if int(r["history"]) >= 240]
        x = [int(r["history"]) for r in data]
        m, lo, hi = np.stack([points(r, scale=1000) for r in data]).T
        right.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
        right.plot(x, m, color=color, linestyle=ls, lw=1.25)
        for h in (448, 1536):
            r = one("report/length_primary", history=h, graph=key, outcome="score")
            y, low, high = points(r, scale=1000)
            right.errorbar(
                h,
                y,
                [[y - low], [high - y]],
                marker=marker,
                ms=3.6,
                mew=0.7,
                mfc="white",
                capsize=2.3,
                color=color,
                lw=1,
            )
        right.text(
            980,
            -0.48 if key == "away" else -4.32,
            key.title(),
            color=color,
            weight="bold",
            va="center",
            fontsize=7.3,
        )
    right.set_xscale("log")
    right.set_xticks([240, 448, 800, 1536], ["240", "448", "800", "1,536"])
    right.xaxis.set_minor_locator(NullLocator())
    right.set(
        xlim=(230, 1715),
        ylim=(-7.4, 7.1),
        yticks=[-6, -3, 0, 3, 6],
        xlabel="Past requests per task (log scale)",
    )
    save(fig, "history")


def comparisons():
    fig, axes = plt.subplots(1, 3, figsize=(6.73, 1.72), sharey=True)
    fig.subplots_adjust(left=0.173, right=0.994, bottom=0.264, top=0.83, wspace=0.12)
    methods = ("full", "chronological", "ssr4", "ibes", "kernel")
    for ax, (key, label) in zip(axes, DEMAND.items()):
        ax.set_title(label, pad=5)
        ax.set(xlim=(-4.5, 9.3), ylim=(4.53, -0.53), xticks=[-4, 0, 4, 8])
        ax.grid(axis="x")
        ax.axvline(0, color=INK, lw=0.85)
        for j, rule in enumerate(methods):
            r = one("comparison/h_primary", demand=key, contrast="exclude_minus_" + rule)
            m, lo, hi = points(r, scale=1000)
            c = TEAL if lo > 0 else RED if hi < 0 else NEUTRAL
            ax.plot([lo, hi], [j, j], lw=1.35, color=c, solid_capstyle="round")
            ax.scatter(
                m,
                j,
                s=17,
                facecolor=c if lo > 0 or hi < 0 else "white",
                edgecolor=c,
                linewidth=0.9,
                zorder=3,
            )
    axes[0].set_yticks(
        range(5), ["Full reuse", "Chronological", "Four splits", "IBES", "Known law"]
    )
    fig.text(0.57, 0.026, "Held-out return of exclusion minus comparator  (×10⁻³)", ha="center")
    save(fig, "selectors")


def table(filename, body):
    (ASSETS / (filename + ".tex")).write_text(
        "".join(" & ".join(cells) + r" \\" + "\n" for cells in body)
    )


def predictions():
    estimates = []
    for h in (448, 1536):
        for graph in ("away", "home"):
            pred = one("report/length_predictions", history=h, graph=graph)
            obs = one("report/length_primary", history=h, graph=graph, outcome="score")
            m, lo, hi = points(obs, scale=1000)
            estimates.append(
                [
                    f"{h:,}",
                    graph.title(),
                    rf"\({1000 * float(pred['mean']):+.2f}\)",
                    rf"\({m:+.2f}\) \([{lo:+.2f},{hi:+.2f}]\)",
                ]
            )
    table("predictions", estimates)


def tables():
    identity = []
    for predictor, label in (
        ("latest", "Latest"),
        ("second", "Second latest"),
        ("random", "Random"),
    ):
        common = dict(demand="iid", predictor=predictor, graph="pooled", scoring="episode")
        selected = [
            float(one("report/record_rules", **common, rule=name)["select_mean"])
            for name in ("other", "copy")
        ]
        m, lo, hi = points(one("report/record_primary", **common, outcome="return"), scale=1000)
        identity.append(
            [label, *(f"{100 * x:.1f}" for x in selected), f"{m:.2f} [{lo:.2f}, {hi:.2f}]"]
        )
    table("identity", identity)
    selectors = []
    for rule, label in (
        ("full", "Full reuse"),
        ("exclude", "Exclude copy"),
        ("chronological", "Chronological"),
        ("ssr4", "Four splits"),
        ("ibes", "IBES"),
        ("kernel", "Known law"),
    ):
        cells = [label]
        for d in DEMAND:
            entry = one("comparison/h_rules", graph="pooled", rule=rule, width=256, demand=d)
            cells.append(f"{100 * float(entry['error_mean']):.1f}")
        selectors.append(cells)
    table("errors", selectors)
    schedules = []
    for name, label in (
        ("gap", "Gap"),
        ("forecast", "Forecast"),
        ("ps", "Sweeping"),
        ("evb_u", "EVB, uniform"),
        ("evb_f", "EVB, forecast"),
    ):
        means = [
            one("comparison/i_arms", demand=d, graph="pooled", arm=name)["mean"] for d in DEMAND
        ]
        schedules.append([label, *(f"{float(value):.4f}" for value in means)])
    table("schedules", schedules)
    changes = []
    for pair, label in (("evb", "Any state"), ("pass", "Entrances")):
        for rule, method in (("full", "Full"), ("exclude", "Exclude")):
            r = one("followup/k_primary", pair=pair, demand="iid", rule=rule)
            m, lo, hi = points(r, scale=1000)
            changes.append([label, method, rf"\({m:+.3f}\)", rf"\([{lo:+.3f}, {hi:+.3f}]\)"])
    table("evb", changes)


if __name__ == "__main__":
    history()
    comparisons()
    predictions()
    tables()
