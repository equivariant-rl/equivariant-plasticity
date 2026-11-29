"""
Cross-algorithm figure: probe plasticity loss for PQN, discrete SAC, and PPO.

One panel per algorithm, each drawn exactly like panel (b) of the headline figure
(plot_headline): per seed, log probe loss of the continual network minus the mean
log probe loss of fresh networks, averaged over blocks of 5 tasks; IQM over seeds
with a 95% bootstrap band (continual and reference seeds resampled separately).
The shaded region is the primary analysis window (tasks 10-19).

The panels share a y-axis, so the probe must be the same measurement in every
algorithm (same probe settings, a comparable network).

An algorithm whose results folder has no finished runs yet gets an empty panel
with a note, so the figure can be built before every grid has run.

Run from the repo root, after scripts.trainability_probe on every root:
    python -m scripts.plot_algorithms

Writes <out>/fig_algorithms.pdf and <out>/fig_algorithms.png (default results/).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import scripts.analyze_main as am
import scripts.plot_headline as ph
from scripts.plot_main import STYLE, INK, MUTED, GRID, style_axes
from src.analysis.load import find_runs

# (panel title, command-line flag, default results folder)
ALGORITHMS = [("(a) PQN", "pqn_root", "results/pqn_main"),
              ("(b) Discrete SAC", "sac_root", "results/sac_main"),
              ("(c) PPO", "ppo_root", "results/ppo_main")]


def has_runs(root: str) -> bool:
    """
    True if root exists and holds at least one finished run.

    Args:
        root (str): an algorithm's results folder.

    Returns:
        bool
    """
    return os.path.isdir(root) and len(find_runs(root)[0]) > 0


def main():
    p = argparse.ArgumentParser()
    for _, flag, default in ALGORITHMS:
        p.add_argument("--" + flag.replace("_", "-"), dest=flag, default=default)
    p.add_argument("--out", default="results")
    a = p.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    rng = np.random.default_rng(am.BOOT_SEED)

    # Three panels side by side, full page width, shared y-axis
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4), sharey=True, constrained_layout=True)

    for ax, (title, flag, _) in zip(axes, ALGORITHMS):
        root = getattr(a, flag)

        # Shade the primary analysis window (tasks 10-19) and mark the no-loss line
        ax.axvspan(am.LATE_TASKS[0] - 0.5, am.LATE_TASKS[-1] + 0.5, color=GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)

        if has_runs(root):
            df = am.load_tables(root)
            for cond in [c for c in STYLE if c in set(df.condition)]:
                s = STYLE[cond]
                C = ph.task_table(df, cond, "none", "probe_loss")
                R = ph.task_table(df, cond, am.REFERENCE, "probe_loss")
                t, mid, lo, hi = ph.block_curve(C, R, am.probe_outcome, rng)
                ax.fill_between(t, lo, hi, color=s["color"], alpha=0.15, lw=0)
                ax.plot(t, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"],
                        ms=4, label=s["short"])
        else:
            print(f"no finished runs in {root}; panel left empty")
            ax.text(0.5, 0.5, f"no runs yet\n({root})", transform=ax.transAxes,
                    ha="center", va="center", color=MUTED, fontsize=7)

        # Label the blocks rather than single tasks, as in the headline figure
        starts = range(0, 20, ph.BLOCK)
        ax.set_xticks([np.mean(range(s, s + ph.BLOCK)) for s in starts],
                      [f"{s}-{s + ph.BLOCK - 1}" for s in starts])
        ax.set_xlim(-0.5, 19.5)
        ax.set_xlabel(f"Tasks (blocks of {ph.BLOCK})")
        ax.set_title(title, loc="left", color=INK, fontsize=8)
        style_axes(ax)

    axes[0].set_ylabel("Probe plasticity loss\n(log loss ratio vs. fresh network)")

    # One legend for all panels, taken from the first panel that has data
    handles, labels = next((h for h in (ax.get_legend_handles_labels() for ax in axes) if h[0]), ([], []))
    fig.legend(handles, labels, loc="outside upper center", ncol=max(1, len(labels)), frameon=False)

    os.makedirs(a.out, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.out, f"fig_algorithms.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.out, 'fig_algorithms.pdf')}")


if __name__ == "__main__":
    main()