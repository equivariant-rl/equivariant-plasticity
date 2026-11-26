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
    A run is finsihed when it wrote run_info.jsonl (the runner writes it last). 

    Args: 
        root (str): folder to search recursively. 

    Returns: 
        tuple[list[str], list[str]]: (finished run folders, unfinished run folders).
    """
    started = {os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "config.yaml"), recursive=True)}
    finished = {d for d in started if os.path.exists(os.path.join(d, "run_info.jsonl"))}
    return sorted(finished), sorted(started - finished)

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