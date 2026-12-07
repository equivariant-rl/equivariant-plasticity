"""
Width figure: probe plasticity loss against network width, standard vs. equivariant.

Each point is one arm's primary probe outcome over tasks 10-19 (IQM over seeds, 95%
bootstrap CI), read from blocks_summary.csv (analyze_blocks). Each width is measured
against fresh networks of the same width and kind.

    width 64:  the main grid (10 seeds)
    width 91:  the matched-compute block (standard only, 5 seeds)
    widths 32, 128, 256: the width sweep (5 seeds each)

Exploratory (docs/pqn/analysis_plan.md, Width sweep). The x-axis is logarithmic, so
doubling the width is the same step everywhere.

Run from the repo root, after scripts.analyze_blocks:
    python -m scripts.plot_width

Writes <blocks root>/fig_width.pdf and fig_width.png.
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot_main import STYLE, INK, MUTED, style_axes

# (condition, [(width, arm in blocks_summary.csv), ...])
SERIES = [("standard", [(32, "width32_standard"), (64, "standard"), (91, "matched_compute"),
                        (128, "width128_standard"), (256, "width256_standard")]),
          ("equivariant", [(32, "width32_equivariant"), (64, "equivariant"),
                           (128, "width128_equivariant"), (256, "width256_equivariant")])]
OFFSET = 1.03   # nudge the two series apart horizontally (log axis) so the CIs don't overlap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="pqn",
               choices=["pqn", "sac_discrete", "ppo"])
    p.add_argument("--blocks-root", default="results/pqn_blocks")
    a = p.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    b = pd.read_csv(os.path.join(a.blocks_root, "blocks_summary.csv")).set_index("estimate")

    fig, ax = plt.subplots(figsize=(3.3, 2.3), constrained_layout=True)
    ax.axhline(0, color=MUTED, lw=0.8)

    for i, (cond, points) in enumerate(SERIES):
        s = STYLE[cond]
        widths = [w * OFFSET ** (2 * i - 1) for w, _ in points]
        rows = b.loc[[arm for _, arm in points]]
        ax.errorbar(widths, rows.iqm, yerr=[rows.iqm - rows.ci_low, rows.ci_high - rows.iqm],
                    color=s["color"], ls=s["ls"], marker=s["marker"], ms=4, lw=1.5, capsize=0,
                    label=s["short"])

    ax.set_xscale("log", base=2)
    ticks = sorted({w for _, points in SERIES for w, _ in points})
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Hidden width")
    ax.set_ylabel("Probe plasticity loss\n(tasks 10-19, vs. fresh network)")
    ax.legend(frameon=False, loc="lower center", ncol=2)
    style_axes(ax)

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.blocks_root, f"fig_width.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.blocks_root, 'fig_width.pdf')}")


if __name__ == "__main__":
    main()