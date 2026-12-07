"""
Recovery-time outcomes (docs/pqn/analysis_plan.md, "Recovery time").

    recovery_after_clips (continual runs): per seed, mean over the flip 
        swtiches to tasks 10-19 of log(recovery steps).
    fresh_learning_speed (reinit runs, the confound check): per seed, mean 
        over all switches in tasks 10-19 of log(steps to reach 475).

A switch ever re-solved within the task is assigned the full task length and
counted. Each outcome is reported as IQM over seeds with a 95% boostrap CI per 
condition, plus the contrasts equivariant - standard and equivariant - augment
on the log scale (exp of a contrast is the ratio of typical step counts).

Run from the repo root: 
    python -m scripts.analyze_recovery --root results/pqn_main

Writes <root>recovery_per_seed.csv and <root>/recovery_summary.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

import scripts.analyze_main as am
from src.analysis.load import load_episodes
from src.analysis.metrics import recovery_time

# (outcome, name, which runs, flip switches only?)
OUTCOMES = [("recovery_after_flips", "none", True),
            ("fresh_learning_speed", am.REFERENCE, False)]

def mean_log(M: np.ndarray, _R=None) -> np.ndarray: 
    """
    Per-seed mean of log steps over the seleced switches. The unused 
    second argument lets this plug into analyze_main.boostrp_iqm unchanged.

    Args: 
        M (np.ndarray): steps, shape [n_seeds, n_switches].

    Returns: 
        np.ndarray: one value per seed.
    """
    return np.log(M).mean(1) 

def switch_matrix(rt: pd.DataFrame, cond: str, reinit: str, flips_only: bool):
    """
    Seeds x switches matrix of recovery steps for one condition and run kind, 
    tasks 10-19. A switch never re-solved is set to the task length.

    Args: 
        rt (pd.DataFrame): table from recovery_time, with a "condition" column.
        cond (str): condition name.
        reinit (str): "none" for continual runs, or the reference's reinit mode.
        flips_only (bool): keep only switches that flip the action labels.

    Returns: 
        tuple: (seeds, matrix [n_seeds, n_switches], number of never re-solved switches).
    """
    d = rt[(rt.condition == cond) & (rt.reinit == reinit) & rt.task_id.isin(am.LATE_TASKS)]
    if flips_only: 
        d = d[d.flip]

    # Never re-solved switches at the full task length, and count them
    d = d.assign(steps=d.recovery_steps.fillna(d.steps_per_task))
    m = d.pivot_table(index="seed", columns="task_id", values="steps")
    if m.empty or m.isna().any().any():
        raise ValueError(f"{cond}/{reinit}: missing switches for some seeds")

    return m.index.to_numpy(), m.to_numpy(), int(d.recovery_steps.isna().sum())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pqn_main")
    p.add_argument("--algo", default="pqn", choices=["pqn", "sac_discrete", "ppo"])
    a = p.parse_args()

    ep = load_episodes(a.root)
    ep = ep[ep["algo"] == a.algo] 
    dirty = {r: am.is_dirty(r) for r in ep.run_dir.unique()}
    ep = ep[~ep.run_dir.map(dirty)]

    rt = recovery_time(ep) 
    rt["condition"] = [am.condition_label(n, x) for n, x in zip(rt.network, rt.augment)]
    conds = [c for c in ["standard", "augment", "equivariant"] if c in set(rt.condition)]

    rng = np.random.default_rng(am.BOOT_SEED)
    dummy = np.zeros((1, 1))        # no reference: these outcomes are not normalized

    per_seed, summary, boots, iqms = [], [], {}, {}
    for name, reinit, flips_only in OUTCOMES:
        for cond in conds: 
            seeds, M, n_never = switch_matrix(rt, cond, reinit, flips_only)
            vals = mean_log(M) 
            per_seed += [{"outcome": name, "condition": cond, "seed": s, "mean_log_steps": v}
                         for s, v in zip(seeds, vals)]

            iqms[name, cond] = am.iqm(vals) 
            boots[name, cond] = am.bootstrap_iqm(M, dummy, mean_log, rng)
            lo, hi = np.percentile(boots[name, cond], [2.5, 97.5])
            summary.append({"outcome": name, "estimate": cond, "n_seeds": len(M), "n_switches": M.size,
                            "n_never": n_never, "fastest_steps": M.min(),
                            "iqm": iqms[name, cond], "ci_low": lo, "ci_high": hi,
                            "exp_iqm": np.exp(iqms[name, cond]), "p": np.nan})

        # Contrasts on the log scale; exp_iqm is then a ratio of typical step counts
        for cname, (x, y) in am.CONTRASTS.items():
            if (name, x) in boots and (name, y) in boots: 
                d = boots[name, x] - boots[name, y]
                lo, hi = np.percentile(d, [2.5, 97.5])
                est = iqms[name, x] - iqms[name, y]
                summary.append({"outcome": name, "estimate": cname, "iqm": est, "ci_low": lo,
                                "ci_high": hi, "exp_iqm": np.exp(est), "p": am.bootstrap_p(d)})

    per_seed, summary = pd.DataFrame(per_seed), pd.DataFrame(summary)
    per_seed.to_csv(os.path.join(a.root, "recovery_per_seed.csv"), index=False)
    summary.to_csv(os.path.join(a.root, "recovery_summary.csv"), index=False)

    pd.set_option("display.width", 160) 
    print("summary (IQM of mean log steps, 95% bootstrap CI; exp_iqm = typical steps, or a ratio for contrasts):")
    print(summary.round(4).to_string(index=False))

if __name__ == "__main__":
    main()