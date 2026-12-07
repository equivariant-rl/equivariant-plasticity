"""
Cross-algorithm figures for PQN, discrete SAC, and PPO, one panel per algorithm.

    --metric probe        probe plasticity loss per block of 5 tasks, drawn exactly like
                          panel (b) of the headline figure (plot_headline): per seed, log
                          probe loss of the continual network minus the mean log probe
                          loss of fresh networks; IQM over seeds with a 95% bootstrap band.
                          Shaded: the primary analysis window (tasks 10-19).
    --metric return       greedy-eval return of the continual agents per block of 5 tasks,
                          as in panel (a) of the headline figure
    --metric weight_norm  weight norm per task, continual (bold, banded) and fresh
                          (faint), as in fig_diagnostics; each panel has its own y-axis

The probe and return panels share a y-axis, so the probe must be the same measurement
in every algorithm (same probe settings, a comparable network).

An algorithm whose results folder has no finished runs yet gets an empty panel with a
note, so the figure can be built before every grid has run.

Run from the repo root, after scripts.trainability_probe on every root:
    python -m scripts.plot_algorithms                         # probe, paper size
    python -m scripts.plot_algorithms --metric return
    python -m scripts.plot_algorithms --metric weight_norm
    python -m scripts.plot_algorithms --metric probe --poster  # larger text, for the A0 poster

Writes <out>/fig_algorithms[_return|_wnorm][_poster].pdf and .png (default results/).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import trim_mean

import scripts.analyze_main as am
import scripts.plot_diagnostics as pdg
import scripts.plot_headline as ph
from scripts.plot_main import STYLE, INK, MUTED, GRID, style_axes
from src.analysis.load import find_runs, load_diagnostics

# (panel title, command-line flag, default results folder)
ALGORITHMS = [("(a) PQN", "pqn_root", "results/pqn_main"),
              ("(b) Discrete SAC", "sac_root", "results/sac_main"),
              ("(c) PPO", "ppo_root", "results/ppo_main")]

ALGO_OF = {"pqn_root": "pqn", "sac_root": "sac_discrete", "ppo_root": "ppo"}

# metric -> (output file name, y-axis label)
METRICS = {"probe": ("fig_algorithms", "Probe plasticity loss\n(log loss ratio vs. fresh network)"),
           "return": ("fig_algorithms_return", "Eval return\n(mean over task)"),
           "weight_norm": ("fig_algorithms_wnorm", "Weight norm")}


def has_runs(root: str) -> bool:
    """
    True if root exists and holds at least one finished run.

    Args:
        root (str): an algorithm's results folder.

    Returns:
        bool
    """
    return os.path.isdir(root) and len(find_runs(root)[0]) > 0


def block_axis(ax) -> None:
    """
    Labels the x-axis by blocks of tasks rather than single tasks, as in the headline figure.

    Args:
        ax: the panel.

    Returns:
        None
    """
    starts = range(0, 20, ph.BLOCK)
    ax.set_xticks([np.mean(range(s, s + ph.BLOCK)) for s in starts],
                  [f"{s}-{s + ph.BLOCK - 1}" for s in starts])
    ax.set_xlabel(f"Tasks (blocks of {ph.BLOCK})")


def draw_probe(ax, root: str, rng: np.random.Generator, algo: str) -> None:
    """
    Probe plasticity loss per block of tasks, one curve per condition.

    Args:
        ax: the panel.
        root (str): an algorithm's results folder.
        rng (np.random.Generator): random generator for the bootstrap.

    Returns:
        None
    """
    df = am.load_tables(root, algo=algo)
    for cond in [c for c in STYLE if c in set(df.condition)]:
        s = STYLE[cond]
        C = ph.task_table(df, cond, "none", "probe_loss")
        R = ph.task_table(df, cond, am.REFERENCE, "probe_loss")
        t, mid, lo, hi = ph.block_curve(C, R, am.probe_outcome, rng)
        ax.fill_between(t, lo, hi, color=s["color"], alpha=0.15, lw=0)
        ax.plot(t, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"], ms=4, label=s["short"])


def draw_return(ax, root: str, rng: np.random.Generator, algo: str) -> None:
    """
    Greedy-eval return of the continual agents per block of tasks, one curve per condition.

    Args:
        ax: the panel.
        root (str): an algorithm's results folder.
        rng (np.random.Generator): random generator for the bootstrap.

    Returns:
        None
    """
    df = am.load_tables(root, algo=algo)
    ax.axhline(ph.CEILING, color=MUTED, lw=0.8, ls=":")
    for cond in [c for c in STYLE if c in set(df.condition)]:
        s = STYLE[cond]
        C = ph.task_table(df, cond, "none", "auc")
        t, mid, lo, hi = ph.block_curve(C, None, ph.mean_over_block, rng)
        ax.fill_between(t, lo, hi, color=s["color"], alpha=0.15, lw=0)
        ax.plot(t, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"], ms=4, label=s["short"])
    ax.set_ylim(0, ph.CEILING * 1.08)


def draw_weight_norm(ax, root: str, rng: np.random.Generator, algo: str) -> None:
    """
    Weight norm per task: continual agents bold with a band, fresh networks faint.

    Args:
        ax: the panel.
        root (str): an algorithm's results folder.
        rng (np.random.Generator): random generator for the bootstrap.

    Returns:
        None
    """
    diag = load_diagnostics(root)
    diag = diag[~diag.run_dir.map(am.is_dirty)]
    diag["condition"] = [am.condition_label(n, x) for n, x in zip(diag.network, diag.augment)]
    for cond in [c for c in STYLE if c in set(diag.condition)]:
        s = STYLE[cond]
        R = pdg.seeds_by_task(diag, cond, am.REFERENCE, "weight_norm")
        ax.plot(R.columns, trim_mean(R.to_numpy(), 0.25, axis=0),
                color=s["color"], ls=s["ls"], lw=0.9, alpha=0.45)
        C = pdg.seeds_by_task(diag, cond, "none", "weight_norm")
        mid, lo, hi = pdg.iqm_band(C.to_numpy(), rng)
        ax.fill_between(C.columns, lo, hi, color=s["color"], alpha=0.15, lw=0)
        ax.plot(C.columns, mid, color=s["color"], ls=s["ls"], lw=1.5,
                marker=s["marker"], ms=3, label=s["short"])


DRAW = {"probe": draw_probe, "return": draw_return, "weight_norm": draw_weight_norm}


def main():
    p = argparse.ArgumentParser()
    for _, flag, default in ALGORITHMS:
        p.add_argument("--" + flag.replace("_", "-"), dest=flag, default=default)
    p.add_argument("--algo", default="pqn",
               choices=["pqn", "sac_discrete", "ppo"])
    p.add_argument("--metric", default="probe", choices=list(METRICS))
    p.add_argument("--poster", action="store_true", help="larger text and a wider figure, for the A0 poster")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    name, ylabel = METRICS[a.metric]
    name += "_poster" if a.poster else ""   # never overwrite the paper version

    # Paper: 6.8 in wide at 8 pt. Poster: 9 in wide at 14 pt, about 22 pt once placed in a 14 in column
    font, size = (14, (9.0, 3.2)) if a.poster else (8, (6.8, 2.4))
    plt.rcParams.update({"font.size": font, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    rng = np.random.default_rng(am.BOOT_SEED)

    # Three panels side by side; weight norms need not share a scale across algorithms
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=a.metric != "weight_norm", constrained_layout=True)

    for ax, (title, flag, _) in zip(axes, ALGORITHMS):
        root = getattr(a, flag)

        if a.metric == "probe":
            # Shade the primary analysis window (tasks 10-19) and mark the no-loss line, on empty panels too
            ax.axvspan(am.LATE_TASKS[0] - 0.5, am.LATE_TASKS[-1] + 0.5, color=GRID, alpha=0.6, lw=0)
            ax.axhline(0, color=MUTED, lw=0.8)

        if has_runs(root):
            DRAW[a.metric](ax, root, rng, ALGO_OF[flag])
        else:
            print(f"no finished runs in {root}; panel left empty")
            ax.text(0.5, 0.5, f"no runs yet\n({root})", transform=ax.transAxes,
                    ha="center", va="center", color=MUTED, fontsize=font - 1)
            if a.metric == "weight_norm":
                ax.set_yticks([])   # no shared scale to show on an empty panel

        if a.metric == "weight_norm":
            ax.set_xticks([0, 5, 10, 15, 19])
            ax.set_xlabel("Task")
        else:
            block_axis(ax)
        ax.set_xlim(-0.5, 19.5)
        ax.set_title(title, loc="left", color=INK, fontsize=font)
        style_axes(ax)

    axes[0].set_ylabel(ylabel)

    # One legend for all panels, taken from the first panel that has data;
    # for weight norm, line weight is continual vs. fresh
    handles, labels = next((h for h in (ax.get_legend_handles_labels() for ax in axes) if h[0]), ([], []))
    if a.metric == "weight_norm":
        handles = handles + [Line2D([], [], color=MUTED, lw=1.5), Line2D([], [], color=MUTED, lw=0.9, alpha=0.45)]
        labels = labels + ["Continual", "Fresh network"]
    fig.legend(handles, labels, loc="outside upper center", ncol=max(1, len(labels)), frameon=False)

    os.makedirs(a.out, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.out, name + '.pdf')}")


if __name__ == "__main__":
    main()