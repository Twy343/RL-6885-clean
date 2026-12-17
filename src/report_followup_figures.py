"""Render the adjusted paired comparisons from the two closing checks."""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import report_figures as art
from replay_core import STAGE, pin
from report_figures import BLUE, GREEN, INK, NOTE, ORANGE, dot, one, panel, sheet, vals

art.BASE = Path(os.environ.get("FOLLOWUP_ARCHIVE", "results/followup"))
DEMAND = (("iid", "Uniform"), ("mix", "Structured mixture"), ("hot", "Popularity skew"))


def axes(f, j, heading):
    ax = panel(f, 0.181 + 0.421 * j, 0.345, heading, 0.265, 0.677, "x")
    ax.axvline(0, lw=1.15, color=INK)
    ax.set_yticks([2, 1, 0], [label for _, label in DEMAND] if not j else [""] * 3)
    ax.set_ylim(-0.5, 2.5)
    ax.spines["left"].set_visible(False)
    return ax


def matched():
    f = sheet(
        "J     MATCHED ROLLOUT COUNTS",
        "Four draws per method give no clear overall winner",
        "Exploratory reanalysis of H. Bars show 99.17% paired bootstrap intervals adjusted for six comparisons. Zero width reflects identical observed choices.",
    )
    f.text(
        0.045,
        0.794,
        "Both panels favor exclusion to the right of zero. Each choice used 256 validation tasks and four paired draws per request.",
        size=10.8,
        color=NOTE,
    )
    for j, name in enumerate(("error", "return")):
        ax = axes(f, j, ("A   Reduction in selection error", "B   Change in deployment return")[j])
        if not j:
            ax.set(
                xlim=(-13, 16),
                xticks=(-10, -5, 0, 5, 10, 15),
                xlabel="Split minus exclusion (percentage points)",
            )
        else:
            ax.set(
                xlim=(-1.08, 1.08),
                xticks=(-1, -0.5, 0, 0.5, 1),
                xlabel="Exclusion minus split (return × 1,000)",
            )
        for r, (d, _) in enumerate(DEMAND):
            row = one("j_primary", demand=d, metric=name)
            y = vals(row, scale=1000) if j else -100 * vals(row)[[0, 2, 1]]
            dot(ax, 2 - r, y, GREEN if j else BLUE, horizontal=True)
    counts = [one("j_pairs", demand=d, width=256, draws=4)["changed"] for d, _ in DEMAND]
    f.text(
        0.55,
        0.11,
        "Different choices out of 256     ·     Uniform  {}     /     Mixture  {}     /     Skew  {}".format(
            *counts
        ),
        weight="bold",
        color=NOTE,
        size=10,
        ha="center",
    )
    return f


def evb():
    f = sheet(
        "K     VALIDATION SAMPLE SIZE",
        "What changes when validation grows from 16 to 256 tasks?",
        "Direct scores, 128 paired blocks and 1,024 independent test layouts. Bars show 99.58% paired intervals adjusted for 12 comparisons. Axis scales differ.",
    )
    f.text(
        0.045,
        0.794,
        "Each panel compares uniform and forecast start beliefs within one EVB schedule. Negative values mean that more validation hurt deployment.",
        size=10.6,
        color=NOTE,
    )
    for j, pair in enumerate(("evb", "pass")):
        ax = axes(f, j, ("A   Unrestricted EVB", "B   EVB on the entrance pass")[j])
        for t, (d, _) in enumerate(DEMAND):
            for m, (rule, color, marker) in enumerate(
                (("full", ORANGE, "s"), ("exclude", GREEN, "o"))
            ):
                row = one("k_primary", demand=d, pair=pair, rule=rule)
                y = vals(row, scale=1000)
                dot(ax, 2 - t + 0.135 - 0.27 * m, y, color, marker, True)
                if j and t == 0:
                    text = f"{y[0]:+.3f}  [{y[1]:+.3f}, {y[2]:+.3f}]".replace("-", "−")
                    ax.text(
                        1.13,
                        2 + 0.135 - 0.27 * m,
                        text,
                        va="center",
                        color=color,
                        size=9,
                        weight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1),
                    )
        ax.set(
            xlim=(-0.8, 3.85) if j else (-0.165, 0.44),
            xticks=(0, 1, 2, 3) if j else (-0.1, 0, 0.1, 0.2, 0.3, 0.4),
            xlabel="Change in return per 16 requests × 1,000",
        )
    f.text(0.32, 0.11, "■    Full history reuse", color=ORANGE, weight="bold")
    f.text(0.565, 0.11, "●    Exclude the copied record", color=GREEN, weight="bold")
    return f


if __name__ == "__main__":
    pin()
    mode = sys.argv[1]
    assert mode in ("all", "j")
    jobs = [("j_matched", matched)]
    if mode == "all":
        jobs.append(("k_width", evb))
    title = {
        "Title": "Advance replay | Matched rollouts and EVB validation size",
        "CreationDate": None,
    }
    with PdfPages(
        STAGE / ("followup.pdf" if mode == "all" else "preview.pdf"), metadata=title
    ) as pdf:
        for name, render in jobs:
            fig = render()
            fig.canvas.draw()
            pdf.savefig(fig)
            fig.savefig(STAGE / (name + ".png"), dpi=160)
            fig.savefig(STAGE / ("preview_" + name + ".png"), dpi=88)
            plt.close(fig)
            print(name)
