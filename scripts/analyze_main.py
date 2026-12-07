"""
Main grid analysis (docs/pqn/analysis_plan.md): per-condition outcomes, the two
contrasts, IQM over seeds with bootstrap 95% CIs, and Holm correction on the 
primary outcome. 

Outcomes, each one number per continual seed, averaged over tasks 10-19:
    probe (primary): log(probe loss continual) - mean over reinit seeds of log(probe loss reinit) 
    gap (secondary): 1 - AUC continual / mean over reinit seeds of AUC reinit
Higher = more plasticity loss for both, so delta < 0 means the equivariant network loses less.

The reference is averaged over reinit seeds because a reinit run reseeds at every
switch, so after task 0 it is not paired with the continual run of the same seed.
The bootstrap resamples continual and reinit runs separately within each condition, 
so the reference's uncertainty is included in the CIs. Two-sided p-values come from
the bootstrap distribution of each contrast. 

Run from the repo root: 
    python -m scripts.analyze_main --root results/pqn_main 

Writes <root>/outcomes_per_seed.csv and <root>/summary.csv.
"""

import argparse
import os

import numpy as np
import pandas as pd
import yaml
from scipy.stats import trim_mean

from src.analysis.load import find_runs, load_eval
from src.analysis.metrics import per_task_auc

LATE_TASKS = list(range(10, 20))
N_BOOT = 10_000
BOOT_SEED = 0
REFERENCE = "network"
CONTRASTS = {"delta_arch": ("equivariant", "standard"),
             "delta_aug": ("equivariant", "augment")}

def condition_label(network: str, augment: bool) -> str: 
    """
    Names a run's condition: "equivariant", "augment" (standard network with
    reflection augmentation), or "standard".
    """
    if network == "equivariant":
        return "equivariant"
    return "augment" if augment else "standard"

def iqm(x: np.ndarray) -> float: 
    """
    Interquartile mean: the mean of the middle 50% of values.
    """
    return trim_mean(x, 0.25)

def probe_outcome(C: np.ndarray, R: np.ndarray) -> np.ndarray: 
    """
    Per-seed probe plasticity loss: mean over tasks of log(probe loss continual) - mean over reinit seeds of log(probe loss reinit).

    Args: 
        C (np.ndarray): continual probe losses, shape [n_continual_seeds, n_tasks].
        R (np.ndarray): reinit probe losses, shape [n_reinit_seeds, n_tasks].

    Returns: 
        np.ndarray: one value per continual seed.
    """
    return (np.log(C) - np.log(R).mean(0)).mean(1)

def gap_outcome(C: np.ndarray, R: np.ndarray) -> np.ndarray: 
    """
    Per-seed plasticity gap: mean over tasks of 1 - AUC continual / mean AUC reinit. 

    Args: 
        C (np.ndarray): continual AUCs, shape [n_continual_seeds, n_tasks].
        R (np.ndarray): reinit AUCs, shape [n_reinit_seeds, n_tasks].

    Returns: 
        np.ndarray: one value per continual seed.
    """
    return (1.0 - C / R.mean(0)).mean(1)

OUTCOMES = {"probe": ("probe_loss", probe_outcome), "gap": ("auc", gap_outcome)}

def task_matrix(df: pd.DataFrame, value: str, cond: str, reinit: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Seeds x late-tasks matrix of one value for one condition and run kind. 

    Returns: 
        tuple: (seeds, matrix of shape [n_seeds, len(LATE_TASKS)]).
    """
    d = df[(df.condition == cond) & (df.reinit == reinit) & df.task_id.isin(LATE_TASKS)]
    m = d.pivot_table(index="seed", columns="task_id", values=value)
    if m.shape[1] != len(LATE_TASKS) or m.isna().any().any():
        raise ValueError(f"{cond}/{reinit}: missing {value} for some seeds or tasks 10-19")
    return m.index.to_numpy(), m.to_numpy()

def bootstrap_iqm(C: np.ndarray, R: np.ndarray, outcome, rng: np.random.Generator) -> np.ndarray: 
    """
    Bootstrap distribution of the IQM over continual seeds, resampling continual and reinit
    runs separately (with replacement). 

    Returns: 
        np.ndarray: N_BOOT bootstrap IQMs.
    """
    out = np.empty(N_BOOT)
    for b in range(N_BOOT): 
        Cb = C[rng.integers(len(C), size=len(C))]
        Rb = R[rng.integers(len(R), size=len(R))]
        out[b] = iqm(outcome(Cb, Rb))

    return out

def bootstrap_p(d: np.ndarray) -> float: 
    """
    Two-sided bootstrap p-value for 'the contrast is 0' (with the +1 correction).
    """
    n = len(d) 
    below = ((d <= 0).sum() + 1) / (n + 1) 
    above = ((d >= 0).sum() + 1) / (n + 1)
    return min(1.0, 2 * min(below, above))

def holm(p: np.ndarray) -> np.ndarray: 
    """
    Holm step-down adjusted p-values.
    """
    p = np.asarray(p, dtype=float) 
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running) 

    return adj

def is_dirty(run_dir: str) -> bool: 
    """
    True if the run was started from a working tree with uncommitted changes.
    """
    with open(os.path.join(run_dir, "provenance.yaml")) as f: 
        return bool(yaml.safe_load(f).get("git_dirty", True))

def load_tables(root: str, algo: str = "pqn") -> pd.DataFrame: 
    """
    Per-(run, task) table with probe_loss and auc for every finished, clean run.
    """
    finished, unfinished = find_runs(root) 
    dirty = [r for r in finished if is_dirty(r)]
    no_probe = [r for r in finished if not os.path.exists(os.path.join(r, "probe.csv"))]
    for label, runs in [("unfinished", unfinished), ("dirty", dirty), ("without probe.csv", no_probe)]: 
        if runs: 
            print(f"excluded, {label}: {len(runs)}")
            for r in runs: 
                print(f"    {r}")

    keep = set(finished) - set(dirty) - set(no_probe)
    probe = pd.concat(pd.read_csv(os.path.join(r, "probe.csv")) for r in sorted(keep))
    probe["run_dir"] = probe.run_dir.map(os.path.normpath)
    probe = probe[probe["algo"] == algo].copy()
    auc = per_task_auc(load_eval(root))
    auc = auc[auc.run_dir.isin(keep)]

    df = probe.merge(auc[["run_dir", "task_id", "auc"]], on = ["run_dir", "task_id"], how = "left")
    df["condition"] = [condition_label(n, a) for n, a in zip(df.network, df.augment)]

    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn",
                   choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    df = load_tables(a.root, algo=a.algo) 
    rng = np.random.default_rng(BOOT_SEED) 
    conditions = [c for c in ["standard", "augment", "equivariant"] if c in set(df.condition)]

    per_seed, summary, boots, iqms = [], [], {}, {}
    for name, (value, outcome) in OUTCOMES.items(): 
        for cond in conditions: 
            seeds, C = task_matrix(df, value, cond, "none")
            _, R = task_matrix(df, value, cond, REFERENCE)
            vals = outcome(C, R) 
            iqms[name, cond] = iqm(vals)
            per_seed += [{"outcome": name, "condition": cond, "seed": s, "value": v} for s, v in zip(seeds, vals)]

            boots[name, cond] = bootstrap_iqm(C, R, outcome, rng) 
            lo, hi = np.percentile(boots[name, cond], [2.5, 97.5])
            summary.append({"outcome": name, "estimate": cond, "n_continual": len(C), "n_reinit": len(R),
                            "iqm": iqms[name, cond], "ci_low": lo, "ci_high": hi, "p": np.nan, "p_holm": np.nan})

        # Contrasts (only when both conditions are present) 
        rows = []
        for cname, (x, y) in CONTRASTS.items(): 
            if (name, x) in boots and (name, y) in boots: 
                d = boots[name, x] - boots[name, y]
                est = iqms[name, x] - iqms[name, y]
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"outcome": name, "estimate": cname, "n_continual": np.nan, "n_reinit": np.nan,
                             "iqm": est, "ci_low": lo, "ci_high": hi, "p": bootstrap_p(d), "p_holm": np.nan})

        if rows and name == "probe":
            for r, adj in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = adj
        summary += rows

    per_seed, summary = pd.DataFrame(per_seed), pd.DataFrame(summary)
    per_seed.to_csv(os.path.join(a.root, "outcomes_per_seed.csv"), index=False) 
    summary.to_csv(os.path.join(a.root, "summary.csv"), index=False)

    pd.set_option("display.width", 160) 
    print("\nper-seed outcomes:")
    print(per_seed.pivot_table(index="seed", columns=["outcome", "condition"], values="value").round(3).to_string())
    print("\nsummary (IQM over seeds, 95% bootstrap CI; delta < 0 = equivariant loses less plasticity):")
    print(summary.round(4).to_string(index=False))

if __name__ == "__main__":
    main()