"""
Main figure for the PQN grid.

(a) Probe plasticity loss at each task: log(probe loss continual) - mean over reinit
    seeds of log(probe loss reinit), IQM over seeds with a 95% bootstrap band.
(b) Primary outcome per seed (mean over tasks 10-19), with each condition's IQM and
    95% CI read from summary.csv, so the figure and the stats table always agree.

Higher = more plasticity loss; 0 = no loss relative to a freshly initialized network 
of the same kind. 

Run from the repo root, after scripts.trainability_probe and scripts.analyze_main: 
    python -m scripts.plot_main --root results/pqn_main

Writes <root>/fig_probe.pdf and <root>/fig_probe.png.
"""

import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scripts.analyze_main as am 

# Fixed categorical order
STYLE = {
    "standard": dict(color="#2a78d6", marker="o", ls="-", short="Standard", label= "Standard"),
    "augment": dict(color="#eb6834", marker="s", ls="--", short="Augment", label= "Standard + augmentation"),
    "equivariant": dict(color="#1baf7a", marker="^", ls="-", short="Equivariant", label="Equivariant"),
}

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"

def style_axes(ax):
    """
    Makes the axes recessive so the data stands out.

    Args: 
        ax (matplotlib.axes.Axes): the axes to style.

    Returns: 
        None
    """
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False) 
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED) 
    ax.tick_params(colors=MUTED, labelcolor=INK, length=3) 
    ax.grid(axis="y", color=GRID, lw=0.6) 
    ax.set_axisbelow(True)

def per_task_matrices(df: pd.DataFrame, cond: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Builds seeds x tasks tables of probe loss (all 20 tasks) for one condition's 
    continual runs and its reinitialized reference runs. 

    Args: 
        df (pd.DataFrame): per-(run, task) table from analyze_main.load_tables.
        cond (str): condition name ("standard", "augment", or "equivariant").

    Returns: 
        tuple: (continual table, reinit table), each indexed by seed with one
            column per task_id.
    """
    out = []
    for reinit in ["none", am.REFERENCE]: 
        d = df[(df.condition == cond) & (df.reinit == reinit)]
        out.append(d.pivot_table(index="seed", columns="task_id", values="probe_loss"))
    return out[0], out[1]

def task_curve(C: pd.DataFrame, R: pd.DataFrame, rng: np.random.Generator):
    """
    IQM over seeds of the probe outcome at each task, with a 95% bootstrap band.
    Each task is treated as a one-column matrix, so this reuses the exact outcome
    and bootstrap functions of the main analysis.

    Args: 
        C (pd.DataFrame): continual probe losses, seeds x tasks. 
        R (pd.DataFrame): reinit probe losses, seeds x tasks. 
        rng (np.random.Generator): random generator for the bootstrap.

    Returns: 
        tuple: (task ids, IQM per task, lower band, upper band), each a 1D array.
    """
    mid, lo, hi = [], [], []

    for t in C.columns: 
        # One task at a time: [n_seeds, 1] matrices
        c, r = C[[t]].to_numpy(), R[[t]].to_numpy()
        mid.append(am.iqm(am.probe_outcome(c, r)))

        # Bootstrap resamples continual and reinit seeds separately, as in analyze_main 
        boot = am.bootstrap_iqm(c, r, am.probe_outcome, rng) 
        lo.append(np.percentile(boot, 2.5))
        hi.append(np.percentile(boot, 97.5))

    return C.columns.to_numpy(), np.array(mid), np.array(lo), np.array(hi) 

def direct_labels(ax, ends: list[tuple[float, float, str]], min_gap: float): 
    """
    Writes each series' name just right of its last point. 

    Args: 
        ax (matplotlib.axes.Axes): the axes holding the lines
        ends (list): one (x, y, text) tuple per series, at the line's last point.
        min_gap (float): smallest vertical distance between labels, in data units. 

    Returns: 
        None
    """
    ends = sorted(ends, key=lambda e: e[1]) 
    ys = []
    for _, y, _ in ends:
        ys.append(max(y, ys[-1] + min_gap) if ys else y) 

    for (x, _, text), y in zip(ends, ys):
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=7, annotation_clip=False) 
        
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})

    df = am.load_tables(a.root, algo=a.algo) 
    per_seed = pd.read_csv(os.path.join(a.root, "outcomes_per_seed.csv"))
    summary = pd.read_csv(os.path.join(a.root, "summary.csv"))
    rng = np.random.default_rng(am.BOOT_SEED) 
    conds = [c for c in STYLE if c in set(df.condition)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True, 
                                   gridspec_kw={"width_ratios": [2.1, 1.3]}, constrained_layout=True)

    # (a) Probe plasticity loss at each task
    # Shade the primary analysis window (tasks 10-19) and mark the no-loss line
    ax1.axvspan(am.LATE_TASKS[0] - 0.5, am.LATE_TASKS[-1] + 0.5, color=GRID, alpha=0.6, lw=0)
    ax1.axhline(0, color=MUTED, lw=0.8) 

    ends =[]
    for cond in conds: 
        s = STYLE[cond]
        t, mid, lo, hi = task_curve(*per_task_matrices(df, cond), rng) 
        ax1.fill_between(t, lo, hi, color=s["color"], alpha=0.15, lw=0) 
        ax1.plot(t, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"], ms=3.5, label=s["short"])
        ends.append((t[-1], mid[-1], s["short"]))

    # Label spacing
    ymin, ymax = ax1.get_ylim()
    direct_labels(ax1, ends, min_gap=0.07 * (ymax - ymin)) 
    ax1.text(np.mean(am.LATE_TASKS), ymax, "primary window", ha="center", va="top", color=MUTED, fontsize=7)

    ax1.set_xlim(-0.5, 19.5) 
    ax1.set_xticks(range(0, 20, 2))
    ax1.set_xlabel("Task") 
    ax1.set_ylabel("Probe plasticity loss\n(log loss ratio vs. fresh network)")
    ax1.set_title("(a)", loc="left", color=INK, fontsize=8)
    style_axes(ax1) 

    # (b) Primary outcome per seed, with IQM and 95% CI from summary.csv
    ax2.axhline(0, color=MUTED, lw=0.8) 
    for i, cond in enumerate(conds):
        s = STYLE[cond]

        # One dot per seed, spread deterministically (linspace)
        # so the figure is identical on every run 
        v = per_seed[(per_seed.outcome == "probe") & (per_seed.condition == cond)].value.to_numpy()
        ax2.scatter(i - 0.12 + np.linspace(-0.08, 0.08, len(v)), v, s=12, color=s["color"], alpha=0.5, lw=0)

        # IQM with its 95% bootstrap CI
        row = summary[(summary.outcome == "probe") & (summary.estimate == cond)].iloc[0]
        ax2.errorbar(i + 0.15, row.iqm, yerr=[[row.iqm - row.ci_low], [row.ci_high - row.iqm]],
                     fmt=s["marker"], color=s["color"], ms=5, lw=1.5, capsize=0)

    ax2.set_xticks(range(len(conds)), [STYLE[c]["short"] for c in conds], fontsize=7)
    ax2.set_xlim(-0.6, len(conds) - 0.4) 
    ax2.set_ylabel("Mean over tasks 10-19")
    ax2.yaxis.set_tick_params(labelleft=True) 
    ax2.set_title("(b)", loc="left", color=INK, fontsize=8) 
    style_axes(ax2) 

    # One legend for both panels, above the plots
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside upper center", ncol=len(conds), frameon=False) 

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.root, f"fig_probe.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.root, 'fig_probe.pdf')}")

if __name__ == "__main__":
    main()