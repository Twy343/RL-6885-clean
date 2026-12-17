"""Render the H and I supplement from unrounded, multiplicity-adjusted contrasts."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import report_figures as art
from replay_core import STAGE, pin
from report_figures import BLUE, GREEN, INK, NOTE, ORANGE, PLUM, dot, one, panel, sheet, vals

art.BASE = Path(os.environ.get("COMPARISON_ARCHIVE", "results/comparison"))
DEMAND = (("iid", "Uniform"), ("mix", "Structured mixture"), ("hot", "Popularity skew"))


def selectors():
    f = sheet(
        "H     VALIDATION RULES",
        "The effect of exclusion versus full reuse reverses under skew",
        "128 panels of 256 tasks per workload. Bars show 99.706% paired bootstrap intervals adjusted for 17 tests. The kernel uses privileged information.",
    )
    f.text(
        0.045,
        0.794,
        "Each point compares held-out return after exclusion with return after selection by the named rule.",
        size=11,
        color=NOTE,
    )
    labels = ("Full pool", "Chronological", "Four splits", "IBES", "True kernel")
    for j, (key, title) in enumerate(DEMAND):
        left = 0.163 + j * 0.279
        a = panel(f, left, 0.235, title, 0.273, 0.679, "x")
        a.axvline(0, color=INK, lw=1.15)
        for t, rule in enumerate(("full", "chronological", "ssr4", "ibes", "kernel")):
            row = one("h_primary", demand=key, contrast="exclude_minus_" + rule)
            z = vals(row, scale=1e3)
            color = GREEN if z[1] > 0 else ORANGE if z[2] < 0 else NOTE
            dot(a, 4 - t, z, color, horizontal=True)
        a.set(xlim=(-4, 9.3), ylim=(-0.6, 4.6), xticks=(-3, 0, 3, 6, 9))
        a.set_yticks(range(4, -1, -1), labels if not j else [""] * 5)
        a.spines["left"].set_visible(False)
    f.text(
        0.558,
        0.165,
        "Exclusion minus comparator   ·   return per 16 requests × 1,000",
        ha="center",
        weight="bold",
    )
    f.text(0.18, 0.107, "Comparator leads", color=ORANGE, weight="bold")
    f.text(0.49, 0.107, "Interval includes zero", color=NOTE, weight="bold")
    f.text(0.811, 0.107, "Exclusion leads", color=GREEN, weight="bold")
    return f


def schedulers():
    f = sheet(
        "I     REPLAY SCHEDULES",
        "EVB improves on gap. Gains from exclusion remain uncertain.",
        "Matched committed writes, different CPU costs. Bars show 99.583% paired bootstrap intervals adjusted for 12 tests. Axes use different scales.",
    )
    f.text(
        0.045,
        0.794,
        "Left compares fixed schedulers. Right compares validation and deployment when choosing between two EVB start beliefs.",
        size=10.8,
        color=NOTE,
    )
    for j, (left, title) in enumerate(
        ((0.173, "A   Fixed schedules versus gap"), (0.605, "B   Selecting the EVB start belief"))
    ):
        a = panel(f, left, 0.342, title, 0.283, 0.677, "x")
        if j:
            a.axvline(0.0, color=INK, lw=1.2)
            lines = (
                ("full_minus_chronological_score", PLUM, "s"),
                ("exclude_minus_full_return", GREEN, "o"),
            )
            a.set(
                xlim=(-0.27, 1.49),
                xticks=(0, 0.4, 0.8, 1.2),
                xlabel="Difference per 16 requests × 1,000",
            )
            legend = ("Full minus chronological score margin", "Exclusion minus full return")
        else:
            lines = (("ps_minus_gap", BLUE, "s"), ("evb_f_minus_gap", ORANGE, "o"))
            a.set(
                xlim=(0.65, 0.95),
                xticks=(0.65, 0.75, 0.85, 0.95),
                xlabel="Return gain per 16 requests",
            )
            legend = ("Prioritized sweeping", "Forecast EVB")
        for t, (key, _) in enumerate(DEMAND):
            for k, (contrast, color, marker) in enumerate(lines):
                row = one("i_primary", demand=key, contrast=contrast)
                dot(
                    a,
                    2 - t + 0.145 - 0.29 * k,
                    vals(row, scale=1000 if j else 1),
                    color,
                    marker,
                    True,
                )
        for k, text in enumerate(legend):
            f.text(
                left,
                0.142 - 0.038 * k,
                ("■   " if not k else "●   ") + text,
                color=lines[k][1],
                size=9.7,
                weight="bold",
            )
        a.set_yticks((2, 1, 0), [x[1] for x in DEMAND] if not j else [""] * 3)
        a.set_ylim(-0.49, 2.49)
        a.spines["left"].set_visible(False)
    return f


if __name__ == "__main__":
    pin()
    meta = {"Title": "Advance replay | Published comparisons", "CreationDate": None}
    with PdfPages(STAGE / "report_comparisons.pdf", metadata=meta) as pdf:
        for name, fn in (("h_selectors", selectors), ("i_schedules", schedulers)):
            fig = fn()
            fig.canvas.draw()
            pdf.savefig(fig)
            fig.savefig(STAGE / (name + ".png"), dpi=160)
            fig.savefig(STAGE / ("preview_" + name + ".png"), dpi=88)
            plt.close(fig)
            print(name)
