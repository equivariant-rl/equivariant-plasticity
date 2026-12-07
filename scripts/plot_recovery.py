"""
Recovery figure: training return against steps since a task switch.

(a) Recovery after action flips (continual agents): switches into tasks 10-19
    that flip the action labels, the case recovery_after_flips measures.
(b) Fresh-network learning (reinit runs): every switch into tasks 10-19, where
    a new network starts from scratch, the case fresh_learning_speed measures.

Per switch, training episodes (unshaped return; episodes cut at a task boundary
dropped) are averaged in bins of steps since the switch, by the step at which 
each episode ended. Each seed is averaged over its switches, then IQM over seeds
with a 95% bootstrap band (seeds resampled). The dotted line is the 475 threshold
used for recovery time; the numbers are in recovery_summary.csv. 

Recovery time is measured per switch (first 10-episode window at 475) and then
averaged on a log scale, so it doesn't need to equal where these averaged 
curves cross the line. 

Training episodes use the exploration policy, so returns sit a little below the
greedy-eval returns of the headline figure.

Run from the repo root:
    python -m scripts.plot_recovery --root results/pqn_main

Writes <root>/fig_recovery.pdf and <root>/fig_recovery.png.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import trim_mean

import scripts.analyze_main as am
from scripts.plot_main import STYLE, INK, MUTED, style_axes
from src.analysis.load import load_episodes
from src.analysis.metrics import SOLVED

N_BOOT = 2_000      # bands only; the reported CIs are in recovery_summary.csv

# (panel title, run kind, flip switches only?, x-range in steps, bin width in steps)
PANELS = [("(a) Recovery after action flips", "none", True, 40_000, 1_000),
          ("(b) Fresh network learning", am.REFERENCE, False, 100_000, 2_500)]


def seed_curves(ep: pd.DataFrame, cond: str, reinit: str, flips_only: bool,
                x_max: int, width: int) -> np.ndarray:
    """
    Mean training return per bin of steps since the switch, one row per seed
    (averaged over that seed's switches in tasks 10-19).

    Args:
        ep (pd.DataFrame): episode table from load_episodes, with "condition".
        cond (str): condition name.
        reinit (str): "none" for continual runs, or the reference's reinit mode.
        flips_only (bool): keep only switches that flip the action labels.
        x_max (int): last step since the switch to plot.
        width (int): bin width in steps.

    Returns:
        np.ndarray: shape [n_seeds, n_bins].
    """
    d = ep[(ep.condition == cond) & (ep.reinit == reinit) & ep.task_id.isin(am.LATE_TASKS) & ~ep.cut]
    if flips_only:
        d = d[d.flip]

    # Steps since the switch into this task, binned by where each episode ended
    since = d.global_step - d.task_id * d.steps_per_task
    d = d.assign(bin=(since // width).astype(int))
    d = d[d.bin < x_max // width]

    # Mean return per (seed, switch, bin); a bin with no finished episode carries
    # the previous bin's value forward, then each seed is averaged over its switches
    per_switch = d.groupby(["seed", "task_id", "bin"]).base_return.mean().unstack("bin")
    per_switch = per_switch.reindex(columns=range(x_max // width)).ffill(axis=1)
    return per_switch.groupby("seed").mean().to_numpy()


def iqm_band(V: np.ndarray, rng: np.random.Generator):
    """IQM over seeds per bin, with a 95% bootstrap band (seeds resampled)."""
    mid = trim_mean(V, 0.25, axis=0)
    idx = rng.integers(len(V), size=(N_BOOT, len(V)))
    lo, hi = np.percentile(trim_mean(V[idx], 0.25, axis=1), [2.5, 97.5], axis=0)
    return mid, lo, hi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})

    ep = load_episodes(a.root)
    ep = ep[ep["algo"] == a.algo]
    dirty = {r: am.is_dirty(r) for r in ep.run_dir.unique()}
    ep = ep[~ep.run_dir.map(dirty)]
    ep["condition"] = [am.condition_label(n, x) for n, x in zip(ep.network, ep.augment)]
    conds = [c for c in STYLE if c in set(ep.condition)]
    rng = np.random.default_rng(am.BOOT_SEED)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True, constrained_layout=True)

    for ax, (title, reinit, flips_only, x_max, width) in zip(axes, PANELS):
        ax.axhline(SOLVED, color=MUTED, lw=0.8, ls=":")
        for cond in conds:
            s = STYLE[cond]
            V = seed_curves(ep, cond, reinit, flips_only, x_max, width)
            mid, lo, hi = iqm_band(V, rng)
            x = (np.arange(V.shape[1]) + 0.5) * width / 1e3      # bin centers, thousands of steps
            ax.fill_between(x, lo, hi, color=s["color"], alpha=0.15, lw=0)
            ax.plot(x, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"],
                    ms=3, markevery=max(1, len(x) // 8), label=s["short"])

        ax.set_title(title, loc="left", color=INK, fontsize=8)
        ax.set_xlabel("Steps since task switch (thousands)")
        ax.set_xlim(0, x_max / 1e3)
        style_axes(ax)

    axes[0].set_ylabel("Training return")
    axes[0].text(0.5, SOLVED, f"{SOLVED:g}", ha="left", va="bottom", color=MUTED, fontsize=7)
    axes[0].set_ylim(0, 520)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncol=len(conds), frameon=False)

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.root, f"fig_recovery.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.root, 'fig_recovery.pdf')}")


if __name__ == "__main__":
    main()