"""
Baseline check: are all tasks solvable, and does the standard network lose plasticity?

Run from the repo root: 
    python -m scripts.check_plasticity_loss --root results/baseline_check
"""

from __future__ import annotations
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.load import load_eval
from src.analysis.metrics import final_return, gap_slope, per_task_auc, plasticity_gap

# CartPole-v1 "solved" threshold, applied to final eval return per task
SOLVED = 475.0

def main(): 
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/baseline_check")
    p.add_argument("--algo", default="pqn",
               choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    ev = load_eval(a.root) 
    multi = ev[ev.n_tasks > 1]      # continual and reinit runs; stationary runs have one task
    stationary = ev[ev.n_tasks == 1]

    # 0) Stationary sanity check: PQN learns task 0 at all
    if len(stationary): 
        fin = final_return(stationary) 
        print(f"stationary final return per seed: {fin.sort_values('seed').final.round(1).tolist()}")

    # 1) Solvability: the reinitialized agent solves every task within steps_per_task
    fin = final_return(multi[multi.reinit == "network"])
    per_task = fin.groupby("task_id").final.mean()
    unsolved = per_task[per_task < SOLVED]
    print(f"\nsolvability: {len(per_task) - len(unsolved)}/{len(per_task)} tasks solved by the reinit reference")
    if len(unsolved): 
        print("     unsolved tasks (mean final return):", unsolved.round(1).to_dict())

    # 2) Plasticity gap and its trend over tasks
    auc = per_task_auc(multi)
    gap = plasticity_gap(auc) 
    slopes = gap_slope(gap) 
    early = gap[gap.task_id < 10].groupby("seed").gap.mean()
    late = gap[gap.task_id >= 10].groupby("seed").gap.mean()
    print(f"\nplasticity gap slope per seed (gap per task): {slopes.sort_values('seed').slope.round(4).tolist()}")
    print(f"mean gap, tasks 1-9:    {early.round(3).tolist()} (per seed)")
    print(f"mean gap, tasks 10-19:  {late.round(3).tolist()} (per seed)")

    # 3) Ceiling check: how often the continual agent is already solved right after a switch
    cont = multi[(multi.reinit == "none") & (multi.task_id > 0)].sort_values("global_step")
    first = cont.groupby(["run_dir", "task_id"]).head(1) 
    at_ceiling = (first.mean_return >= SOLVED).mean()
    print(f"\ncontinual agent already at >= {SOLVED:.0f} on the first eval after a switch: {at_ceiling:.0%} of switches")

    # Verdict (pilot rule with 3 seeds: every slope positive and late gap above early gap) 
    solvable = len(unsolved) == 0
    loss = bool((slopes.slope > 0).all() and (late > early).all())
    print(f"\nVERDICT solvable: {solvable}  |   plasticity loss: {loss}")
    if at_ceiling > 0.5: 
        print(" note: most switches start at the ceiling, so tasks may be too similar; consider harder shifts")


    # Figure: per-task AUC, continual (each seed and mean) versus reinit reference (mean) 
    fig, ax = plt.subplots(figsize=(6, 3.5)) 
    for _, g in auc[auc.reinit == "none"].groupby("seed"):
        ax.plot(g.task_id, g.auc, color="C0", alpha=0.3, lw=1)
    ax.plot(*_mean_curve(auc[auc.reinit == "none"]), color="C0", lw=2, label="continual")
    ax.plot(*_mean_curve(auc[auc.reinit == "network"]), color="C1", lw=2, ls="--", label="reinitialized reference")
    ax.set(xlabel="task index", ylabel="per-task AUC (mean eval return)", ylim=(0, 510)) 
    ax.legend(frameon=False) 
    fig.tight_layout()
    out = os.path.join(a.root, "baseline_check.pdf")
    fig.savefig(out) 
    print(f"\nfigure: {out}")

def _mean_curve(df): 
    """
    Mean AUC over seeds for each task. 

    Args: 
        df (pd.DataFrame): rows from per_task_auc. 

    Returns: 
        tuple[np.ndarray, np.darray]: task ids and mean AUC.
    """
    m = df.groupby("task_id").auc.mean()
    return m.index.to_numpy(), m.to_numpy()

if __name__ == "__main__":
    main()