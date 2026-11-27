"""
Tests for the analysis metrics.
"""

import numpy as np
import pandas as pd

from src.analysis.metrics import recovery_time

def _episodes(task_returns: dict, cut_first: bool = False, steps_per_task: int = 1000) -> pd.DataFrame: 
    """
    Builds a fake episode table for one run: for each task, episodes and every 
    10 global steps after the switch, with the given returns. 

    Args:
        task_returns (dict): task_id -> list of episode returns, in order. 
        cut_first (bool): if True, each task's first episode is marked cut. 
        steps_per_task (init): global steps per task.

    Returns: 
        pd.DataFrame: rows shaped like load_episodes output.
    """
    rows = []
    for task_id, returns in task_returns.items(): 
        for i, r in enumerate(returns): 
            rows.append({"env_id": "CartPole-v1", "algo": "pqn", "network": "standard", "augment": False,
                         "layer_norm": True, "hidden": 64, "intervention": None, "reinit": "none",
                         "seed": 0, "run_dir": "run", "steps_per_task": steps_per_task, 
                         "task_id": task_id, "global_step": task_id * steps_per_task + 10 * (i + 1),
                         "base_return": r, "length": 10, "cut": cut_first and i == 0, "flip": task_id == 2})

    return pd.DataFrame(rows) 

def test_recovery_is_end_of_first_solved_window():
    # Task 1: 5 bad episodes, then 10 good ones -> the window first averages >= 475
    # at the 15th episode, which ends 150 steps after the switch
    rt = recovery_time(_episodes({0: [500.0] * 12, 1: [100.0] * 5 + [500.0] * 10}), window = 10)
    assert list(rt.task_id) == [1]
    assert rt.recovery_steps.iloc[0] == 150 

def test_never_resolved_is_nan_and_flip_is_kept():
    rt = recovery_time(_episodes({1: [500.0] * 10, 2: [100.0] * 30}), window=10).set_index("task_id")
    assert rt.loc[1, "recovery_steps"] == 100
    assert np.isnan(rt.loc[2, "recovery_steps"])
    assert bool(rt.loc[2, "flip"]) and not bool(rt.loc[1, "flip"])

def test_cut_episodes_are_dropped():
    # The first episode of task 1 is cut; with it dropped, 10 good episodes end at step 110
    rt = recovery_time(_episodes({1: [500.0] * 11}, cut_first=True), window=10) 
    assert rt.recovery_steps.iloc[0] == 110