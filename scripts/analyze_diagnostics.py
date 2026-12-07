"""
Diagnostics: srank, dormant fraction, and weight norm at the end of task 19, 
plus their correlation with probe loss controlling for task index. 

1) End of task 19: per seed, each diagnostic's last snapshot of task 19, for
   continual and reinit runs side by side. IQM over seeds with 95% bootstrap CIs,
   and the contrasts equivariant - standard and equivariant - augment on continual
   runs.
   Raw values: the probe already measures plasticity relative to a fresh network.
2) Diagnostics vs. probe: over all (continual run, task) pairs, the Pearson 
   correlation between each diagnostic and log probe loss after regressing both on 
   task index within each condition. Both trend with task index, so without this
   step any two would correlate. 95% CI by resampling runs within each condition.

Run from the repo root, after scripts.trainability_probe: 
    python -m scripts.analyze_diagnostics --root results/pqn_main

Writes <root>/diagnostics_summary.csv and <root>/diagnostics_vs_probe.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

import scripts.analyze_main as am
from src.analysis.load import load_diagnostics

REPORTED = ["srank", "dormant/mean", "weight_norm"] # erank goes to the appendix only
FINAL_TASK = 19
N_BOOT_CORR = 2_000

def residualize(y: np.ndarray, x: np.ndarray) -> np.ndarray: 
    """
    Residuals of y after a least-squares line on x (removes the shared trend over tasks).

    Args: 
        y (np.ndarray): values to residualize.
        x (np.ndarray): task index, same length.

    Returns: 
        np.ndarray: y minus its fitted line on x.
    """
    A = np.column_stack([np.ones_like(x, dtype=float), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None) 
    return y - A @ coef

def partial_corr(d: pd.DataFrame, diag: str) -> float: 
    """
    Correlation between a diagnostic and log probe loss after removing task index,
    with the trend removed separately within each condition. 

    Args: 
        d (pd.DataFrame): continual (run, task) rows with columns condition, task_id,
            probe_loss, and the diagnostic. 
        diag (str): diagnostic column.

    Returns: 
        float: Pearson correlation of the pooled residuals.
    """
    rx, ry = [], []
    for _, g in d.groupby("condition"):
        t = g.task_id.to_numpy(dtype=float)
        rx.append(residualize(g[diag].to_numpy(dtype=float), t))
        ry.append(residualize(np.log(g.probe_loss.to_numpy()), t))
    return float(np.corrcoef(np.concatenate(rx), np.concatenate(ry))[0, 1])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    diag = load_diagnostics(a.root)
    diag = diag[diag["algo"] == a.algo] 
    diag = diag[~diag.run_dir.map(am.is_dirty)]
    diag["condition"] = [am.condition_label(n, x) for n, x in zip(diag.network, diag.augment)]
    conds = [c for c in ["standard", "augment", "equivariant"] if c in set(diag.condition)]
    rng = np.random.default_rng(am.BOOT_SEED) 
    dummy = np.zeros((1, 1))

    # 1) End of task 19, continual and reinit side by side
    final = diag[diag.task_id == FINAL_TASK]
    rows, boots, iqms = [], {}, {}
    for k in REPORTED: 
        for reinit in ["none", am.REFERENCE]:
            for cond in conds: 
                v = final[(final.condition == cond) & (final.reinit == reinit)].sort_values("seed")[k].to_numpy()
                M = v[:, None]      # [n_seeds, 1], so analyze_main's bootstrap applied unchanged
                iqms[k, reinit, cond] = am.iqm(v) 
                boots[k, reinit, cond] = am.bootstrap_iqm(M, dummy, lambda C, R: C[:, 0], rng)
                lo, hi = np.percentile(boots[k, reinit, cond], [2.5, 97.5])
                rows.append({"diagnostic": k, "runs": reinit, "estimate": cond, "n_seeds": len(v),
                             "iqm": iqms[k, reinit, cond], "ci_low": lo, "ci_high": hi, "p": np.nan})

        # Contrasts on continual runs
        for cname, (x, y) in am.CONTRASTS.items():
            if ((k, "none", x) in boots) and ((k, "none", y) in boots):
                dlt = boots[k, "none", x] - boots[k, "none", y]
                lo, hi = np.percentile(dlt, [2.5, 97.5])
                rows.append({"diagnostic": k, "runs": "none", "estimate": cname,
                             "iqm": iqms[k, "none", x] - iqms[k, "none", y],
                             "ci_low": lo, "ci_high": hi, "p": am.bootstrap_p(dlt)})

    summary = pd.DataFrame(rows) 

    # 2) Diagnostics vs probe on continual runs, all tasks
    probe = am.load_tables(a.root, algo=a.algo)[["run_dir", "task_id", "probe_loss"]]
    cont = diag[diag.reinit == "none"].merge(probe, on=["run_dir", "task_id"], how="inner")
    runs = {c: cont[cont.condition == c].run_dir.unique() for c in conds}

    # Each run's rows, looked up once rather than filtered on every resample
    by_run = {rr: g for rr, g in cont.groupby("run_dir")}

    corr_rows = []
    for k in REPORTED: 
        r = partial_corr(cont, k)
        boot = np.empty(N_BOOT_CORR) 
        for b in range(N_BOOT_CORR):
            # Resample whole runs within each condition (the run, i.e. the seed, is the unit) 
            pick = [rr for c in conds for rr in rng.choice(runs[c], size=len(runs[c]), replace=True)]
            sample = pd.concat([by_run[rr] for rr in pick], ignore_index=True) 
            boot[b] = partial_corr(sample, k)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        corr_rows.append({"diagnostic": k, "partial_r": r, "ci_low": lo, "ci_high": hi, "n_pairs": len(cont)})
    corr = pd.DataFrame(corr_rows) 

    summary.to_csv(os.path.join(a.root, "diagnostics_summary.csv"), index=False)
    corr.to_csv(os.path.join(a.root, "diagnostics_vs_probe.csv"), index=False)

    pd.set_option("display.width", 160)
    print(f"end of task {FINAL_TASK} (IQM over seeds, 95% bootstrap CI; runs: none = continual, network = reinit):")
    print(summary.round(4).to_string(index=False))
    print("\ndiagnostic vs log probe loss, task index removed within condition (continual runs):")
    print(corr.round(3).to_string(index=False))

if __name__ == "__main__":
    main()