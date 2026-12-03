"""
Loads run folders into pandas tables for analysis.
"""

from __future__ import annotations
import glob
import json
import os

import pandas as pd
import yaml

# Config fields copied onto every row, so runs can be grouped by condition
RUN_FIELDS = ("env_id", "algo", "network", "augment", "layer_norm", "hidden",
              "intervention", "reinit_per_task", "seed", "n_tasks", "steps_per_task")

# Files a run writes; a folder holding any of them is a run folder, even a half-copied one
RUN_MARKERS = ("config.yaml", "run_info.jsonl", "provenance.yaml", "train.jsonl",
               "episodes.jsonl", "eval.jsonl", "diagnostics.jsonl")

def _read_jsonl(path: str) -> list[dict]: 
    """
    Reads a JSON-lines file into a list of dicts. 

    Args: 
        path (str): path to a .jsonl file.

    Returns: 
        list[dict]: one dict per line.
    """
    with open(path) as f: 
        return [json.loads(line) for line in f]

def find_runs(root: str) -> tuple[list[str], list[str]]:
    """
    Finds every run folder under root, split into finished and unfinished runs.

    A folder counts as a run folder if it holds any file a run writes (RUN_MARKERS),
    so an incomplete copy that lost config.yaml is still found rather than silently
    missing from the analysis. A run is finished only when it has both config.yaml
    (written first) and run_info.jsonl (written last); everything else is unfinished.

    Args:
        root (str): folder to search recursively.

    Returns:
        tuple[list[str], list[str]]: (finished run folders, unfinished run folders).
    """
    seen = set()
    for name in RUN_MARKERS:
        seen |= {os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", name), recursive=True)}

    finished = {d for d in seen
                if all(os.path.exists(os.path.join(d, f)) for f in ("config.yaml", "run_info.jsonl"))}
    return sorted(finished), sorted(seen - finished)

def read_run_config(run_dir: str) -> dict: 
    """
    Reads a run's saved config and keeps the fields used to group runs. 

    Args: 
        run_dir (str): one run folder. 

    Returns: 
        dict: the RUN_FIELDS values, plus the run folder and a "reinit" label.
    """
    with open(os.path.join(run_dir, "config.yaml")) as f: 
        cfg = yaml.safe_load(f) 

    row = {k: cfg.get(k) for k in RUN_FIELDS}
    row["run_dir"] = run_dir

    # "none" for continual runs, otherwise the reinit mode ("network" or "agent")
    row["reinit"] = cfg.get("reinit_per_task") or "none"

    return row

def load_eval(root: str) -> pd.DataFrame: 
    """
    Loads the greedy-eval records of every finished run under root into one table, 
    one row per eval point, with the run's config fields on every row. 

    Args: 
        root (str): folder to search recursively.

    Returns: 
        pd.DataFrame: columns RUN_FIELDS + run_dir, reinit, global_step, task_id, mean_return.
    """
    finished, unfinished = find_runs(root) 

    for d in unfinished: 
        print(f"warning: unfinished run (no run_info.jsonl), skipped: {d}")

    rows = []
    for d in finished: 
        meta = read_run_config(d)

        for rec in _read_jsonl(os.path.join(d, "eval.jsonl")):
            rows.append({**meta, "global_step": rec["global_step"],
                         "task_id": rec["task_id"], "mean_return": rec["mean_return"]})

    return pd.DataFrame(rows) 

def read_task_flips(run_dir: str) -> dict[int, bool]: 
    """
    Reads which task switches flipped the action labels, from the run's tasks.yaml.
    A switch to task k is a flip when task k's swap_actions differs from task k-1's.
    Runs saved before tasks.yaml existed have no flips. 

    Args: 
        run_dir (str): one run folder. 

    Returns: 
        dict[int, bool]: task_id -> True if switching into that task flipped the actions
        (always False for task 0).
    """
    path = os.path.join(run_dir, "tasks.yaml")
    if not os.path.exists(path): 
        return {}

    with open(path) as f: 
        tasks = yaml.safe_load(f)["tasks"]

    swap = [bool(t.get("swap_actions", False)) for t in tasks]
    return {t["task_id"]: i > 0 and swap[i] != swap[i - 1] for i, t in enumerate(tasks)}

def load_episodes(root: str) -> pd.DataFrame: 
    """
    Loads the training episodes of every finished run under root into one table, 
    one row per episode, with the run's config fields and a "flip" column on every row. 

    Args: 
        root (str): folder to search recursively.

    Returns: 
        pd.DataFrame: columns RUN_FIELDS + run_dir, reinit, task_id, base_return, 
        length, cut, global_step, flip.
    """
    finished, unfinished = find_runs(root) 

    for d in unfinished: 
        print(f"warning: unfinished run (no run_info.jsonl), skipped: {d}")

    rows = []
    for d in finished: 
        meta = read_run_config(d) 
        flips = read_task_flips(d) 

        for rec in _read_jsonl(os.path.join(d, "episodes.jsonl")): 
            rows.append({**meta, **rec, "flip": flips.get(rec["task_id"], False)})

    return pd.DataFrame(rows)

# Diagnostics compared at the end of each task (when the probe checkpoint is saved)
DIAGNOSTICS = ("srank", "erank", "weight_norm", "dormant/mean")

# The network whose diagnostics are compared, by algorithm: the same network the trainability
# probe tests (PROBE_NETWORK in scripts/trainability_probe.py), so diagnostics and probe loss
# describe one network. Algorithms not listed use "q".
DIAGNOSTIC_NETWORK = {"pqn": "q", "ppo": "actor", "sac_discrete": "q1"}

def load_diagnostics(root: str) -> pd.DataFrame:
    """
    Loads the end-of-task diagnostics of every finished run under root: for each 
    run and task, the last diagnostic snapshot logged during that task, which is
    the closest to the end-of-task checkpoint the probe uses. 

    Args: 
        root (str): folder to search recursively.

    Returns: 
        pd.DataFrame: one row per (run, task), with columns RUN_FIELDS + run_dir,
        reinit, task_id, global_step, and the DIAGNOSTICS columns.
    """
    finished, unfinished = find_runs(root) 

    for d in unfinished:
        print(f"warning: unfinished run (no run_info.jsonl), skipped: {d}")

    rows =[]
    for d in finished: 
        meta = read_run_config(d) 

        # Keep the last snapshot of each task (records are in step order) 
        last = {}
        net = DIAGNOSTIC_NETWORK.get(meta["algo"], "q")
        for rec in _read_jsonl(os.path.join(d, "diagnostics.jsonl")):
            if rec.get("net", "q") == net:
                last[rec["task_id"]] = rec

        for task_id, rec in sorted(last.items()):
            rows.append({**meta, "task_id": task_id, "global_step": rec["global_step"],
                         **{k: rec[k] for k in DIAGNOSTICS}})

    return pd.DataFrame(rows)