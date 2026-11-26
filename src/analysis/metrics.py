"""
Per-task performance and plasticity gap from greedy-eval tables (see load.py).
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# A continual run is compared with the reinitialized reference that has the same
# values for these fields. The intevention is deliberately not included: a ReDo 
# run is compared with the plain reference of its network kind. 
CONDITION = ["env_id", "algo", "network", "augment", "layer_norm", "hidden"]

def per_task_auc(ev: pd.DataFrame) -> pd.DataFrame: 
    """
    Area under the eval curve for each run and task: the mean of the task's 
    eval returns. The untrained step-0 point is dropped so every task has the
    same number of points. 

    Args: 
        ev (pd.DataFrame): eval table from load_eval. 

    Returns: 
        pd.DataFrame: onw row per (run, task) with column "auc".
    """
    ev = ev[ev.global_step > 0]
    keys = CONDITION + ["intervention", "reinit", "seed", "run_dir", "task_id"]
    return (ev.groupby(keys, dropna=False, as_index=False)["mean_return"].mean()
            .rename(columns={"mean_return": "auc"}))

def final_return(ev: pd.DataFrame, last_k: int = 3) -> pd.DataFrame: 
    """
    Final performance on each task: the mean of the task's last last_k eval points. 

    Args: 
        ev (pd.DataFrame): eval table from load_eval. 
        last_k (int): number of final eval points to average. 

    Returns: 
        pd.DataFrame: one row per (run, task) with column "final".
    """
    ev = ev.sort_values("global_step")
    keys = CONDITION + ["intervention", "reinit", "seed", "run_dir", "task_id"]
    return (ev.groupby(keys, dropna=False).tail(last_k)
            .groupby(keys, dropna=False, as_index=False)["mean_return"].mean()
            .rename(columns={"mean_return": "final"}))

def plasticity_gap(auc: pd.DataFrame, reference: str = "network") -> pd.DataFrame: 
    """
    Plasticity gap of every continual run on every task: 
    gap = 1 - AUC(continual) / mean AUC(reinitialized reference of the same condition).
    
    Positive means the continual agent learned the task worse than a reinitialized one.
    Negative means positive transfer. 

    Task 0 is dropped (both agents are identical there).

    Args: 
        auc (pd.DataFrame): table from per_task_auc. 
        reference (str): which reinit mode is the reference ("network" or "agent").

    Returns: 
        pd.DataFrame: continual rows with columns "auc", "ref_auc", "gap".
    """
    ref = (auc[auc.reinit == reference]
           .groupby(CONDITION + ["task_id"], dropna = False, as_index = False)["auc"].mean()
           .rename(columns={"auc": "ref_auc"}))
    cont = auc[auc.reinit == "none"]
    out = cont.merge(ref, on=CONDITION + ["task_id"], how="inner")
    out = out[out.task_id > 0].copy()
    out["gap"] = 1.0 - out["auc"] / out["ref_auc"]
    return out

def gap_slope(gap: pd.DataFrame) -> pd.DataFrame: 
    """
    Slope of the plasticity gap over task index, one value per continual run.
    A positive slop means the gap grows as tasks accumulate (plasticity loss). 

    Args: 
        gap (pd.DataFrame): table from plasticity_gap. 

    Returns: 
        pd.DataFrame: one row per run with column "slope" (gap per task).
    """
    rows = []
    for run_dir, g in gap.groupby("run_dir"):
        slope = np.polyfit(g.task_id, g.gap, 1)[0]
        rows.append({"run_dir": run_dir, "seed": g.seed.iloc[0], "slope": slope})

    return pd.DataFrame(rows)