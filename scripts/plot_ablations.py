"""
Cross-algorithm ablation figure: every block contrast in the primary outcome, one
panel per algorithm (PQN, discrete SAC, PPO).

Each row is one contrast from <algo>_blocks/blocks_summary.csv (analyze_blocks): IQM
difference in probe plasticity loss, tasks 10-19, with its 95% bootstrap CI. Below 0
means less plasticity loss. A contrast an algorithm did not run is left blank, and an
algorithm with no blocks_summary.csv yet gets an empty panel with a note.

The full curves are in fig_blocks and fig_width (paper); this summary is for the poster.

Run from the repo root, after analyze_blocks on every algorithm that has blocks:
    python -m scripts.plot_ablations             # paper size
    python -m scripts.plot_ablations --poster    # larger text, for the A0 poster

Writes <out>/fig_ablations[_poster].pdf and .png (default results/).
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot_main import INK, MUTED, GRID, style_axes

# (panel title, command-line flag, default blocks folder)
ALGORITHMS = [("(a) PQN", "pqn_blocks", "results/pqn_blocks"),
              ("(b) Discrete SAC", "sac_blocks", "results/sac_blocks"),
              ("(c) PPO", "ppo_blocks", "results/ppo_blocks")]

# (row in blocks_summary.csv, label), top to bottom
CONTRASTS = [("redo - standard", "ReDo $-$ none (standard)"),
             ("equiv_redo - equivariant", "ReDo $-$ none (equivariant)"),
             ("equivariant - matched_compute", "Equiv. $-$ matched compute"),
             ("agent ref - network ref (standard)", "Agent $-$ network reference"),
             ("ln_off: equivariant - standard", "No LayerNorm: Equiv. $-$ Std."),
             ("width 32: equivariant - standard", "Width 32: Equiv. $-$ Std."),
             ("width 128: equivariant - standard", "Width 128: Equiv. $-$ Std."),
             ("width 256: equivariant - standard", "Width 256: Equiv. $-$ Std.")]


def main():
    p = argparse.ArgumentParser()
    for _, flag, default in ALGORITHMS:
        p.add_argument("--" + flag.replace("_", "-"), dest=flag, default=default)
    p.add_argument("--poster", action="store_true", help="larger text and a wider figure, for the A0 poster")
    p.add_argument("--out", default="results")
    p.add_argument("--algo", default="pqn",
               choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()
    name = "fig_ablations_poster" if a.poster else "fig_ablations"   # never overwrite the paper version

    # Same widths and text sizes as plot_algorithms, so the poster's figures match
    font, size = (14, (9.0, 4.2)) if a.poster else (8, (6.8, 2.7))
    plt.rcParams.update({"font.size": font, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    # Shared rows and shared x-scale, so the same contrast lines up across algorithms
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True, sharex=True, constrained_layout=True)

    for ax, (title, flag, _) in zip(axes, ALGORITHMS):
        path = os.path.join(getattr(a, flag), "blocks_summary.csv")
        # Zero line: no difference
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        if os.path.exists(path):
            b = pd.read_csv(path, index_col="estimate")
            for y, (key, _) in enumerate(CONTRASTS):
                # A contrast this algorithm did not run stays blank
                if key in b.index:
                    r = b.loc[key]
                    # 95% CI as a line, IQM as a dot
                    ax.plot([r.ci_low, r.ci_high], [y, y], color=INK, lw=1.4)
                    ax.plot(r.iqm, y, "o", color=INK, ms=4 if not a.poster else 6)
        else:
            # No blocks yet: an empty panel with a note, so the figure still builds
            print(f"no {path}; panel left empty")
            ax.text(0.5, 0.5, f"no runs yet\n({getattr(a, flag)})", transform=ax.transAxes,
                    ha="center", va="center", color=MUTED, fontsize=font - 1)
        ax.set_title(title, loc="left", color=INK, fontsize=font)
        style_axes(ax)

    # Row labels on the first panel only (shared y-axis)
    axes[0].set_yticks(range(len(CONTRASTS)), [label for _, label in CONTRASTS])
    axes[0].set_ylim(len(CONTRASTS) - 0.5, -0.5)   # first contrast at the top
    # Fixed x-range: covers ReDo (about -1.2) and the widest CI on the right
    axes[0].set_xlim(-1.3, 0.5)
    fig.supxlabel("Difference in probe plasticity loss, tasks 10-19 (IQM, 95% CI); below 0: less loss",
                  fontsize=font, color=INK)

    # PDF without a creation date, so reruns give byte-identical files
    os.makedirs(a.out, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"figure: {os.path.join(a.out, name + '.pdf')}")


if __name__ == "__main__":
    main()