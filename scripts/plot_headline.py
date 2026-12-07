"""
Headline figure: plasticity loss.

(a) Greedy-eval return per block of tasks (each seed's mean over the block's per-task
    eval returns) for the continual agents: it stays near the 500 ceiling throughout.
(b) Probe plasticity loss per block of tasks: log(probe loss continual) - mean over
    reinit seeds of log(probe loss reinit), averaged over the block. It rises steadily.

Tasks are averaged in blocks of five. The per-task wiggles barely correlate across
conditions, so they are noise rather than task structure, and the last two blocks
are exactly the primary analysis window (tasks 10-19). The per-task curves are in
fig_probe (scripts/plot_main.py).

Two panels on a shared task axis rather than one plot with two y-axes.
Panel (a) shows the full 0-500 return range.

Run from the repo root, after scripts.trainability_probe and scripts.analyze_main: 
    python -m scripts.plot_headline --root results/pqn_main 

Writes <root>/fig_headline.pdf and <root>/fig_headline.png.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scripts.analyze_main as am
from scripts.plot_main import STYLE, INK, MUTED, GRID, style_axes, direct_labels

CEILING = 500
BLOCK = 5   # tasks per block; the last two blocks are the primary window (tasks 10-19) 

def task_table(df: pd.DataFrame, cond: str, reinit: str, value: str) -> pd.DataFrame: 
    """
    Seeds x tasks table of one value for one condition and run kind. 

    Args: 
        df (pd.DataFrame): per-(run, task) table from analyze_main.load_tables.
        cond (str): condition name ("standard", "augment", or "equivariant").
        reinit (str): "none" for continual runs, or the reference's reinit mode.
        value (str): column to tabulate ("auc" or "probe_loss").

    Returns: 
        pd.DataFrame: indexed by seed, one column per task_id.
    """
    d = df[(df.condition == cond) & (df.reinit == reinit)]
    return d.pivot_table(index="seed", columns="task_id", values=value) 

def mean_over_block(C: np.ndarray, _R=None) -> np.ndarray: 
    """
    Per-seed mean over the block's tasks, for outcomes with no reference (returns).
    The unused second argument lets it plug into analyze_main.bootstrap_iqm.

    Args: 
        C (np.ndarray): values, shape [n_seeds, n_tasks_in_block].
    
    Returns: 
        np.ndarray: one value per seed.
    """
    return C.mean(1) 

def block_curve(C: pd.DataFrame, R, outcome, rng: np.random.Generator, block: int = BLOCK):
    """
    IQM over seeds of an outcome averaged over blocks of consecutive tasks, with a
    95% bootstrap band. Each seed is averaged over the block first, exactly as the 
    main analysis averaged over tasks 10-19, so the last two blocks match its window.

    Args: 
        C (pd.DataFrame): continual values, seeds x tasks. 
        R (pd.DataFrame or None): reinit values, seeds x tasks (None if the outcome
            has no reference).
        outcome (callable): per-seed outcome, outcome(C_block, R_block) -> one value per seed.
        rng (np.random.Generator): random generator for the bootstrap.
        block (int): tasks per block.

    Returns: 
        tuple: (block centers, IQM per block, lower band, upper band), each a 1D array.
    """
    tasks = C.columns.to_numpy()
    x, mid, lo, hi = [], [], [], []

    for start in range(0, len(tasks), block): 
        cols = list(tasks[start:start + block])
        c = C[cols].to_numpy()
        r = R[cols].to_numpy() if R is not None else np.zeros((1, 1))

        mid.append(am.iqm(outcome(c, r)))

        # Bootstrap resamples continual and reinit seeds separately, as in analyze_main
        boot = am.bootstrap_iqm(c, r, outcome, rng) 
        lo.append(np.percentile(boot, 2.5))
        hi.append(np.percentile(boot, 97.5))
        x.append(np.mean(cols))

    return np.array(x), np.array(mid), np.array(lo), np.array(hi) 

def main(): 
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})

    df = am.load_tables(a.root, algo=a.algo) 
    rng = np.random.default_rng(am.BOOT_SEED) 
    conds = [c for c in STYLE if c in set(df.condition)]

    # Two panels stacked on a shared task axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 4.0), sharex=True, constrained_layout=True) 

    # (a) Returns: continual agents stay at the ceiling
    ax1.axhline(CEILING, color=MUTED, lw=0.8, ls=":")
    ax1.text(19.5, CEILING, "ceiling", ha="right", va="bottom", color=MUTED, fontsize=7)
    for cond in conds: 
        s = STYLE[cond]
        t, mid, lo, hi = block_curve(task_table(df, cond, "none", "auc"), None, mean_over_block, rng) 
        ax1.fill_between(t, lo, hi, color=s["color"], alpha=0.15, lw=0)
        ax1.plot(t, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"], ms=4, label=s["short"])
    ax1.set_ylim(0, CEILING * 1.08)
    ax1.set_ylabel("Eval return\n(mean over task)")
    ax1.set_title("(a)", loc="left", color=INK, fontsize=8) 
    style_axes(ax1)

    # (b) Probe: plasticity loss rises with every block of tasks
    # Shade the primary analysis window (tasks 10-19) and mark the no-lossline
    ax2.axvspan(am.LATE_TASKS[0] - 0.5, am.LATE_TASKS[-1] + 0.5, color=GRID, alpha=0.6, lw=0)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ends = []
    for cond in conds: 
        s = STYLE[cond]
        C = task_table(df, cond, "none", "probe_loss")
        R = task_table(df, cond, am.REFERENCE, "probe_loss")
        t, mid, lo, hi = block_curve(C, R, am.probe_outcome, rng) 
        ax2.fill_between(t, lo, hi, color=s["color"], alpha=0.15, lw=0)
        ax2.plot(t, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"], ms=4)
        ends.append((t[-1], mid[-1], s["short"]))

    # Direct labels at the right end
    ymin, ymax = ax2.get_ylim()
    direct_labels(ax2, ends, min_gap=0.08 * (ymax - ymin))

    # Label the blocks rather than single tasks
    centers = [np.mean(range(s, s + BLOCK)) for s in range(0, 20, BLOCK)]
    ax2.set_xticks(centers, [f"{s}-{s + BLOCK - 1}" for s in range(0, 20, BLOCK)])
    ax2.set_xlim(-0.5, 19.5) 
    ax2.set_xlabel(f"Tasks (blocks of {BLOCK})")
    ax2.set_ylabel("Probe plasticity loss\n(log loss ratio vs. fresh network)")
    ax2.set_title("(b)", loc="left", color=INK, fontsize=8)
    style_axes(ax2) 

    # One legend for both panels, above the plots (one column fits the page column) 
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside upper center", ncol=len(conds), frameon=False) 

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.root, f"fig_headline.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.root, 'fig_headline.pdf')}")

if __name__ == "__main__":
    main()
