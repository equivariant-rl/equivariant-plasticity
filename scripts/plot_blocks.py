"""
Ablation figure: probe plasticity loss over tasks for every arm of the extra PQN blocks.

Same outcome and smoothing as the headline figure (plot_headline): per seed,
log probe loss continual - mean log probe loss of fresh networks, averaged 
over blocks of 5 tasks; IQM over seeds with a 95% bootstrap band (continual 
and reference seeds resampled separately). The shaded region is the primary
analysis window (tasks 10-19); the numbers for it are in blocks_summary.csv.

(a) ReDo, on standard and equivariant networks. 
(b) Matched compute (standard, hidden 91) and the agent reference, against
    standard.
(c) LayerNorm off, standard and equivariant; measured against LayerNorm-off 
    fresh networks, so compare within the panel only.

Exploratory: 5 seeds per block (10 for the main-grid arms).

Run from the repo root, after scripts.trainability_probe on both roots: 
    python -m scripts.plot_blocks

Writes results/pqn_blocks/fig_blocks.pdf and fig_blocks.png.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import scripts.analyze_blocks as ab
import scripts.analyze_main as am
import scripts.plot_headline as ph
from scripts.plot_main import STYLE, INK, MUTED, GRID, style_axes

BLUE, GREEN = STYLE["standard"]["color"], STYLE["equivariant"]["color"]

# (panel title, [(arm in analyze_blocks.ARMS, legend label, color, line style, marker), ...])
PANELS = [
    ("(a) ReDo", [("standard", "Standard", BLUE, "-", "o"),
                  ("equivariant", "Equivariant", GREEN, "-", "^"),
                  ("redo", "Standard + ReDo", BLUE, ":", "o"),
                  ("equiv_redo", "Equivariant + ReDo", GREEN, ":", "^")]),
    ("(b) Compute and reference", [("standard", "Standard", BLUE, "-", "o"),
                                   ("matched_compute", "Matched compute", MUTED, "--", "s"),
                                   ("standard_agent_ref", "Agent reference", MUTED, ":", "D")]),
    ("(c) No LayerNorm", [("ln_off_standard", "Standard", BLUE, "-", "o"),
                          ("ln_off_equivariant", "Equivariant", GREEN, "-", "^")]),
]

def arm_tables(df, arm: str): 
    """
    Seeds x tasks probe-loss tables (all 20 tasks) for one arm's continual runs
    and its reference.

    Args: 
        df (pd.DataFrame): table from analyze_blocks.load_all.
        arm (str): a key of analyze_blocks.ARMS.

    Returns: 
        tuple: (C, R) as DataFrames, indexed by seed, one column per task_id.
    """
    (cb, cc, cr), (rb, rc, rr) = ab.ARMS[arm]
    C = ph.task_table(df[df.block == cb], cc, cr, "probe_loss")
    R = ph.task_table(df[df.block == rb], rc, rr, "probe_loss")
    return C, R

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main-root", default="results/pqn_main")
    p.add_argument("--blocks-root", default="results/pqn_blocks")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})

    df = ab.load_all(a.main_root, a.blocks_root, algo=a.algo) 
    rng = np.random.default_rng(am.BOOT_SEED) 

    # Three panels side by side, full page width, shared y-axis
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4), sharey=True, constrained_layout=True) 

    for ax, (title, arms) in zip(axes, PANELS):
        # Shade the primary analysis window (tasks 10-19) and mark the no-loss line
        ax.axvspan(am.LATE_TASKS[0] - 0.5, am.LATE_TASKS[-1] + 0.5, color=GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)

        for arm, label, color, ls, marker in arms:
            C, R = arm_tables(df, arm)
            t, mid, lo, hi = ph.block_curve(C, R, am.probe_outcome, rng)
            ax.fill_between(t, lo, hi, color=color, alpha=0.12, lw=0)
            ax.plot(t, mid, color=color, ls=ls, lw=1.5, marker=marker, ms=4, label=label)

        # Label the blocks rather than single tasks, as in the headline figure
        starts = range(0, 20, ph.BLOCK)
        ax.set_xticks([np.mean(range(s, s + ph.BLOCK)) for s in starts],
                      [f"{s}-{s + ph.BLOCK - 1}" for s in starts])
        ax.set_xlim(-0.5, 19.5)
        ax.set_xlabel(f"Tasks (blocks of {ph.BLOCK})")
        ax.set_title(title, loc="left", color=INK, fontsize=8)
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
        style_axes(ax)

    axes[0].set_ylabel("Probe plasticity loss\n(log loss ratio vs. fresh network)")

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.blocks_root, f"fig_blocks.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.blocks_root, 'fig_blocks.pdf')}")


if __name__ == "__main__":
    main()