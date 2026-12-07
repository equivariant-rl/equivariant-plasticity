"""
Cross-algorithm recovery figure: training return against steps since a task switch,
for PQN, discrete SAC, and PPO.

Two rows, one column per algorithm, each panel drawn exactly like fig_recovery
(plot_recovery):
    top     continual agents after switches into tasks 10-19 that flip the action labels
    bottom  fresh networks after every switch into tasks 10-19
IQM over seeds with a 95% bootstrap band; dotted line: the 475 threshold used for
recovery time. The numbers are in each algorithm's recovery_summary.csv.

An algorithm whose results folder has no finished runs yet gets empty panels with a
note, so the figure can be built before every grid has run.

Run from the repo root, after the runs finish:
    python -m scripts.plot_recovery_algorithms             # paper size
    python -m scripts.plot_recovery_algorithms --poster    # larger text, for the A0 poster

Writes <out>/fig_recovery_algorithms[_poster].pdf and .png (default results/).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import scripts.analyze_main as am
import scripts.plot_recovery as pr
from scripts.plot_algorithms import ALGORITHMS, has_runs
from scripts.plot_main import STYLE, INK, MUTED, style_axes
from src.analysis.load import load_episodes
from src.analysis.metrics import SOLVED

# Row labels, in the order of plot_recovery.PANELS
ROWS = ["After an action swap", "Fresh network"]


def main():
    p = argparse.ArgumentParser()
    for _, flag, default in ALGORITHMS:
        p.add_argument("--" + flag.replace("_", "-"), dest=flag, default=default)
    p.add_argument("--algo", default="pqn",
               choices=["pqn", "sac_discrete", "ppo"])
    p.add_argument("--poster", action="store_true", help="larger text and a wider figure, for the A0 poster")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    name = "fig_recovery_algorithms" + ("_poster" if a.poster else "")   # never overwrite the paper version

    # Same widths and text sizes as plot_algorithms, so the poster's figures match
    font, size = (14, (9.0, 5.6)) if a.poster else (8, (6.8, 4.2))
    plt.rcParams.update({"font.size": font, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    rng = np.random.default_rng(am.BOOT_SEED)

    # Rows share an x-range (40k after a swap, 100k fresh); every panel shares the return axis
    fig, axes = plt.subplots(2, 3, figsize=size, sharey=True, sharex="row", constrained_layout=True)

    for col, (title, flag, _) in enumerate(ALGORITHMS):
        root = getattr(a, flag)

        # Training episodes of the clean runs, labeled by condition (once per algorithm)
        if has_runs(root):
            ep = load_episodes(root)
            dirty = {r: am.is_dirty(r) for r in ep.run_dir.unique()}
            ep = ep[~ep.run_dir.map(dirty)]
            ep["condition"] = [am.condition_label(n, x) for n, x in zip(ep.network, ep.augment)]
            conds = [c for c in STYLE if c in set(ep.condition)]
        else:
            print(f"no finished runs in {root}; panels left empty")
            ep = None

        # Top row: continual agents after action flips; bottom row: fresh networks
        for row, (_, reinit, flips_only, x_max, width) in enumerate(pr.PANELS):
            ax = axes[row, col]
            # Dotted line at the 475 recovery threshold
            ax.axhline(SOLVED, color=MUTED, lw=0.8, ls=":")
            if ep is not None:
                for cond in conds:
                    s = STYLE[cond]
                    # Per seed: mean return per bin of steps since the switch, then IQM with a band
                    V = pr.seed_curves(ep, cond, reinit, flips_only, x_max, width)
                    mid, lo, hi = pr.iqm_band(V, rng)
                    x = (np.arange(V.shape[1]) + 0.5) * width / 1e3      # bin centers, thousands of steps
                    ax.fill_between(x, lo, hi, color=s["color"], alpha=0.15, lw=0)
                    ax.plot(x, mid, color=s["color"], ls=s["ls"], lw=1.5, marker=s["marker"],
                            ms=3, markevery=max(1, len(x) // 8), label=s["short"])
            else:
                # No runs yet: an empty panel with a note, so the figure still builds
                ax.text(0.5, 0.5, f"no runs yet\n({root})", transform=ax.transAxes,
                        ha="center", va="center", color=MUTED, fontsize=font - 1)
            ax.set_xlim(0, x_max / 1e3)
            if row == 0:
                ax.set_title(title, loc="left", color=INK, fontsize=font)
            style_axes(ax)

    # Row labels on the left column; one x-axis label for the whole figure
    for row, label in enumerate(ROWS):
        axes[row, 0].set_ylabel(f"{label}\ntraining return")
    fig.supxlabel("Steps since task switch (thousands)", fontsize=font, color=INK)
    axes[0, 0].set_ylim(0, 520)

    # One legend for all panels, taken from the first panel that has data
    handles, labels = next((h for h in (ax.get_legend_handles_labels() for ax in axes.flat) if h[0]), ([], []))
    fig.legend(handles, labels, loc="outside upper center", ncol=max(1, len(labels)), frameon=False)

    # PDF without a creation date, so reruns give byte-identical files
    os.makedirs(a.out, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.out, name + '.pdf')}")


if __name__ == "__main__":
    main()