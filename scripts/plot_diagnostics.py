"""
Diagnosticis figure (appendix): srank, dormant fraction, and weight norm at the end
of each task. 

Thick lines with 95% bootstrap bands are the continual agents; thin faded lines in
the same color are fresh networks (reinit at every switch), the reference for how
a network of that kind looks without accumulated training. 

Weight norm grows steadily in continual agents and stays flat in fresh networks.
srank and dormant fraction swing from task to task in every line, continual and
fresh alike, so they mostly reflect the task just learned rather than accumulated
training. 

The curves are left raw on purpose: the swings are shared across conditions, so 
they are task structure, not noise, and smoothing would hide them.

Values are the last diagnostic snapshot of each task (load_diagnostics), so the task
axis matches the probe figures. 

IQM over seeds per task.

Run from repo root: 
    python -m scripts.plot_diagnostics --root results/pqn_main

Writes <root>/fig_diagnostics.pdf and <root>/fig_diagnostics.png.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import trim_mean

import scripts.analyze_main as am
from scripts.plot_main import STYLE, INK, MUTED, style_axes
from src.analysis.load import load_diagnostics

PANELS = [("srank", "Effective rank (srank)"),
          ("dormant/mean", "Dormant fraction"),
          ("weight_norm", "Weight norm")]
N_BOOT = 2_000  # per-task bands only; the reported CIs are in analyze_diagnostics

def iqm_band(V: np.ndarray, rng: np.random.Generator):
    """
    IQM over seeds for each task, with a 95% bootstrap band (seeds resampled).

    Args: 
        V (np.ndarray): values, shape [n_seeds, n_tasks].
        rng (np.random.Generator): random generator for the bootstrap.

    Returns: 
        tuple: (IQM per task, lower band, upper band), each shape [n_tasks].
    """
    mid = trim_mean(V, 0.25, axis=0) 

    # One draw of seed indices per resample, applied to every task at once
    idx = rng.integers(len(V), size=(N_BOOT, len(V)))
    boot = trim_mean(V[idx], 0.25, axis=1)      # [N_BOOT, n_tasks]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return mid, lo, hi

def seeds_by_task(diag: pd.DataFrame, cond: str, reinit: str, k: str) -> pd.DataFrame:
    """
    Seeds x tasks table of one diagnostic for one condition and run kind. 

    Args: 
        diag (pd.DataFrame): table from load_diagnostics, with a "condition" column.
        cond (str): condition name.
        reinit (str): "none" for continual runs, or the reference's reinit mode.
        k (str): diagnostic column.

    Returns: 
        pd.DataFrame: indexed by seed, one column per task_id.
    """
    d = diag[(diag.condition == cond) & (diag.reinit == reinit)]
    return d.pivot_table(index="seed", columns="task_id", values=k)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})

    diag = load_diagnostics(a.root)
    diag = diag[diag["algo"] == a.algo]
    diag = diag[~diag.run_dir.map(am.is_dirty)]
    diag["condition"] = [am.condition_label(n, x) for n, x in zip(diag.network, diag.augment)]
    conds = [c for c in STYLE if c in set(diag.condition)]
    rng = np.random.default_rng(am.BOOT_SEED) 

    # Three panels side by side, full page width
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2), constrained_layout=True) 

    for ax, (k, ylabel) in zip(axes, PANELS):
        for cond in conds: 
            s = STYLE[cond]

            # Fresh networks: thin and faded, no band (the reference, not the result) 
            R = seeds_by_task(diag, cond, am.REFERENCE, k) 
            ax.plot(R.columns, trim_mean(R.to_numpy(), 0.25, axis=0),
                    color=s["color"], ls=s["ls"], lw=0.9, alpha=0.45)

            # Continual agents: thick, with a 95% bootstrap band over seeds
            C = seeds_by_task(diag, cond, "none", k)
            mid, lo, hi = iqm_band(C.to_numpy(), rng) 
            ax.fill_between(C.columns, lo, hi, color=s["color"], alpha=0.15, lw = 0) 
            ax.plot(C.columns, mid, color=s["color"], ls=s["ls"], lw=1.5,
                    marker=s["marker"], ms=3, label=s["short"])

        ax.set_title(ylabel, loc="left", color=INK, fontsize=8)
        ax.set_xlabel("Task")
        ax.set_xticks([0, 5, 10, 15, 19])
        ax.set_xlim(-0.5, 19.5) 
        style_axes(ax) 

    # Legend: colors are conditions; line weight is continual vs. fresh 
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=MUTED, lw=1.5), Line2D([], [], color=MUTED, lw=0.9, alpha=0.45)]
    labels += ["Continual", "Fresh network"]
    fig.legend(handles, labels, loc="outside upper center", ncol = len(handles), frameon=False) 

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.root, f"fig_diagnostics.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.root, 'fig_diagnostics.pdf')}")

if __name__ == "__main__":
    main()